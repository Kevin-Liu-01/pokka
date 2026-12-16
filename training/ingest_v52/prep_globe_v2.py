"""Fast metadata scan, accent bucketing, and contamination/dedup filter for MushanW/GLOBE_V2.

Reads ONLY metadata columns (`speaker_id`, `transcript`, `accent`, `duration`, `age`, `gender`)
across all 164 staged `train-*.parquet` files (~5-10 seconds on CPU), reports the exact
accent distribution of GLOBE_V2 `train`, and applies strict contamination/dedup checks against:
  1. Held-out eval prompts & voice preset transcripts (`heldout_blocklist.json`)
  2. All 14.48M Pokka v5 rows (`v5_ref_index`, prioritizing val/test over train)
  3. All 217,505 newly staged v5.2 manifests (`manifests/*.jsonl`)
  4. Within-GLOBE_V2 per-speaker duplicate sentences & cross-speaker boilerplate cap (<= 3 speakers)

Outputs a candidate JSONL for GPU UTMOS22 scoring + detailed stats JSON.
"""

from __future__ import annotations

import argparse
import json
import re
import sys
import time
from collections import Counter, defaultdict
from pathlib import Path
from typing import Any

import numpy as np
import pyarrow.parquet as pq

_HERE = Path(__file__).resolve().parent
if str(_HERE) not in sys.path:
    sys.path.insert(0, str(_HERE))

from common import (  # noqa: E402
    exact_text_key,
    normalize_text,
    sha256_hex,
    sha256_u64,
)
from process_dataset import check_v5_text_overlap  # noqa: E402
from stage_globe_v2 import REVISION as GLOBE_REVISION  # noqa: E402


def load_v5_index(v5_dir: Path) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    return (
        np.load(v5_dir / "v5_norm_u64.npy", mmap_mode="r"),
        np.load(v5_dir / "v5_exact_u64.npy", mmap_mode="r"),
        np.load(v5_dir / "v5_valtest_norm_u64.npy", mmap_mode="r"),
        np.load(v5_dir / "v5_valtest_exact_u64.npy", mmap_mode="r"),
    )

DEFAULT_ROOT = Path("scratch/ingest-v52")

# Pure accent labels & clean single-region rules (rejects mixed-country / ESL / non-native strings!)
_NON_NATIVE_RE = re.compile(
    r"\b(non[- ]?native|esl|second language|foreign|german|french|polish|slavic|serbian|"
    r"japanese|norwegian|swiss|latino|indian|south asia|filipino|hong kong|malaysian|"
    r"singaporean|nigeria|african|west indies|jamaica|trinidad|bermuda|bahamas|khoja|"
    r"portuguese|spanish|chinese|korean|russian|dutch|swedish|italian|arabic|turkish|"
    r"greek|thai|vietnamese|indonesian|brazilian)\b",
    re.IGNORECASE,
)

# Priority order when enforcing cross-speaker boilerplate sentence cap (<= 3 speakers)
BUCKET_PRIORITY = {"au": 0, "nz": 1, "gb": 2, "us": 3}

# Quality & volume config matching Ben's ear-check spec
BUCKET_UTMOS_MIN = {
    "au": 3.50,
    "gb": 3.60,
    "nz": 3.60,
    "us": 3.75,
}
BUCKET_MAX_HOURS = {
    "au": None,  # Keep 100%
    "nz": None,  # Keep 100%
    "gb": 40.0,
    "us": 40.0,
}
BUCKET_MAX_CLIPS_PER_SPK = {
    "au": 150,
    "nz": 150,
    "gb": 150,
    "us": 50,
}
BUCKET_MAX_SECS_PER_SPK = 1800.0  # <= 30 min / speaker across all accents


def classify_globe_accent_bucket(accent: str) -> tuple[str | None, str | None]:
    """Map raw GLOBE_V2 `accent` string to `(bucket, dual_meta_variety)`.

    Returns:
      - `bucket`: one of `"au"`, `"gb"`, `"nz"`, `"us"`, or `None` (excluded non-target/mixed).
      - `dual_meta_variety`: `"en-AU"`, `"en-GB"`, `"en-US"`, or `None` if always generic `<|lang:en|>`
        (e.g. `New Zealand English` and `Irish English` are kept in training as generic EN, never
        assigned a variety tag).
    """
    raw = (accent or "").strip()
    if not raw:
        return None, None
    low = raw.lower()

    # Reject any non-native / ESL / foreign-mixed accent labels immediately
    if _NON_NATIVE_RE.search(low):
        return None, None

    # Exact canonical fast paths
    if raw == "Australian English":
        return "au", "en-AU"
    if raw in ("New Zealand English", "Kiwi"):
        return "nz", None
    if raw in (
        "England English",
        "Scottish English",
        "Welsh English",
        "British accent",
        "British English",
    ):
        return "gb", "en-GB"
    if raw == "Irish English":
        return "gb", None
    if raw in (
        "United States English",
        "Canadian English",
        "United States English,Canadian English",
        "Canadian English,United States English",
    ):
        return "us", "en-US"

    # Check regional sub-labels ONLY when strictly single-region (no cross-country mixing!)
    has_au = bool(re.search(r"\b(australian|sydney|melbourne|brisbane|perth|aussie)\b", low))
    has_nz = bool(re.search(r"\b(new zealand|kiwi)\b", low))
    has_uk = bool(
        re.search(
            r"\b(england|english north|east anglian|yorkshire|london|british|scottish|scotland|welsh|wales|cornish|geordie|scouse|cockney|rp|received pronunciation)\b",
            low,
        )
    )
    has_ie = bool(re.search(r"\b(irish|ireland|culchie|dublin)\b", low))
    has_ni = bool(re.search(r"\bnorthern irish\b", low))
    has_us = bool(
        re.search(
            r"\b(united states|american|canadian|canada|ontario|texas|california|midwest|midwestern|new england|new york|new orleans|pacific northwest|philadelphia|georgia|southern united states|southwestern|northeastern|rhode island|massachusetts|alberta|quebec|vancouver)\b",
            low,
        )
    )
    has_transatlantic = "transatlantic" in low or "mid-atlantic" in low

    # Reject mixed multi-region combinations (e.g., "Australian English,England English" or
    # "England English with a touch of Canadian" or "United States English,Some time spent in Scotland")
    region_flags = [has_au, has_nz, has_uk or has_ie or has_ni, has_us]
    if sum(bool(x) for x in region_flags) != 1 or has_transatlantic:
        return None, None

    if has_au:
        return "au", "en-AU"
    if has_nz:
        return "nz", None
    if has_ie and not has_uk:
        # Pure Irish / Northern Irish -> Priority #2 bucket, generic EN variety=0
        return "gb", None
    if has_uk:
        return "gb", "en-GB"
    if has_us:
        return "us", "en-US"
    return None, None


def apply_dual_agreement_accent(
    dual_meta_variety: str | None,
    wav2vec_pred_variety: str | None,
) -> str:
    """Strict dual-agreement gate (fixes Common Voice self-report errors like `en-AU-02`).

    Returns `"en-AU"`, `"en-GB"`, `"en-US"`, or `""` (generic `<|lang:en|>`, `variety=0`).
    """
    if not dual_meta_variety or not wav2vec_pred_variety:
        return ""
    if dual_meta_variety == "en-AU" and wav2vec_pred_variety == "en-AU":
        return "en-AU"
    if dual_meta_variety == "en-GB" and wav2vec_pred_variety == "en-GB":
        return "en-GB"
    if dual_meta_variety == "en-US" and wav2vec_pred_variety == "en-US":
        return "en-US"
    return ""


def _load_v52_manifest_norm_hashes(manifests_dir: Path) -> set[str]:
    """Load normalized text SHA-256 hashes from all previously staged v5.2 manifests."""
    out: set[str] = set()
    if not manifests_dir.exists():
        return out
    for p in sorted(manifests_dir.glob("*.jsonl")):
        if p.name == "en_globe_v2.jsonl":
            continue
        with p.open("r", encoding="utf-8") as fp:
            for line in fp:
                if not line.strip():
                    continue
                r = json.loads(line)
                nh = r.get("norm_sha256")
                if nh:
                    out.add(str(nh))
                elif r.get("text"):
                    nt = normalize_text(str(r["text"]), lang=str(r.get("lang", "en")))
                    if nt:
                        out.add(sha256_hex(nt))
    return out


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--root", type=Path, default=DEFAULT_ROOT)
    ap.add_argument("--min-dur", type=float, default=1.5)
    ap.add_argument("--max-dur", type=float, default=25.0)
    ap.add_argument("--max-speakers-per-sentence", type=int, default=3)
    ap.add_argument(
        "--us-precap-per-spk",
        type=int,
        default=120,
        help="Deterministic pre-UTMOS per-speaker candidate cap for en-US (final cap is 50)",
    )
    ap.add_argument(
        "--gb-precap-per-spk",
        type=int,
        default=300,
        help="Deterministic pre-UTMOS per-speaker candidate cap for en-GB (final cap is 150)",
    )
    ap.add_argument("--seed", type=int, default=470)
    args = ap.parse_args()

    t0 = time.perf_counter()
    staged_dir = args.root / "raw" / "en_globe_v2" / GLOBE_REVISION
    parquets = sorted((staged_dir / "data").glob("train-*.parquet"))
    if not parquets:
        raise FileNotFoundError(f"No train parquets under {staged_dir / 'data'}")
    print(f"[prep_globe_v2] Scanning metadata of {len(parquets)} train parquets ...", flush=True)

    # Load held-out blocklist, 14.48M v5 text index, and 217k v5.2 manifest hashes
    bl = json.loads((args.root / "blocklist" / "heldout_blocklist.json").read_text("utf-8"))
    heldout_norm: set[str] = set(bl["norm_hashes"])
    heldout_exact: set[str] = set(bl["exact_hashes"])
    v5_norm_all, v5_exact_all, v5_norm_vt, v5_exact_vt = load_v5_index(
        args.root / "v5_ref_index"
    )
    v52_norm = _load_v52_manifest_norm_hashes(args.root / "manifests")
    print(
        f"[prep_globe_v2] Loaded blocklists: heldout={len(heldout_norm):,}, "
        f"v5_all={len(v5_norm_all):,}, v5_vt={len(v5_norm_vt):,}, v52_manifests={len(v52_norm):,}",
        flush=True,
    )

    # Stats accumulators
    accent_rows: Counter = Counter()
    accent_secs: defaultdict[str, float] = defaultdict(float)
    accent_spks: defaultdict[str, set[str]] = defaultdict(set)
    bucket_raw_rows: Counter = Counter()
    bucket_raw_secs: defaultdict[str, float] = defaultdict(float)
    bucket_raw_spks: defaultdict[str, set[str]] = defaultdict(set)

    rejects: Counter = Counter()
    total_rows = 0
    total_secs = 0.0

    # Stage 1: scan all parquets & filter non-target / bad dur / heldout / v5 / v52 / per-spk text dup
    seen_spk_norm: set[tuple[str, str]] = set()
    kept_pre_cap: list[dict[str, Any]] = []

    for pq_idx, pq_path in enumerate(parquets):
        pf = pq.ParquetFile(pq_path)
        cols = ["speaker_id", "transcript", "accent", "duration", "age", "gender"]
        row_i = 0
        for rb in pf.iter_batches(batch_size=4096, columns=cols):
            spk_col = rb.column(0).to_pylist()
            txt_col = rb.column(1).to_pylist()
            acc_col = rb.column(2).to_pylist()
            dur_col = rb.column(3).to_pylist()
            age_col = rb.column(4).to_pylist()
            gen_col = rb.column(5).to_pylist()
            for spk, txt, acc, dur, age, gen in zip(
                spk_col, txt_col, acc_col, dur_col, age_col, gen_col, strict=True
            ):
                total_rows += 1
                acc_s = str(acc or "").strip()
                spk_s = str(spk or "").strip()
                dur_f = float(dur) if dur is not None else 0.0
                total_secs += max(0.0, dur_f)
                accent_rows[acc_s] += 1
                accent_secs[acc_s] += max(0.0, dur_f)
                if spk_s:
                    accent_spks[acc_s].add(spk_s)

                bucket, dual_meta = classify_globe_accent_bucket(acc_s)
                if bucket is None:
                    rejects["non_target_or_mixed_accent"] += 1
                    row_i += 1
                    continue

                bucket_raw_rows[bucket] += 1
                bucket_raw_secs[bucket] += max(0.0, dur_f)
                bucket_raw_spks[bucket].add(spk_s)

                # Metadata duration gate (keep small 0.15s buffer for decoded-vs-meta rounding;
                # exact decoded duration >= 1.5s and <= 25.0s is enforced in Stage B!)
                if not np.isfinite(dur_f) or dur_f < (args.min_dur - 0.15):
                    rejects["dur_lt_min"] += 1
                    row_i += 1
                    continue
                if dur_f > (args.max_dur + 0.15):
                    rejects["dur_gt_max"] += 1
                    row_i += 1
                    continue

                txt_s = str(txt or "").strip()
                norm_t = normalize_text(txt_s, lang="en")
                if not txt_s or not norm_t:
                    rejects["empty_text"] += 1
                    row_i += 1
                    continue

                exact_h = sha256_hex(exact_text_key(txt_s))
                norm_h = sha256_hex(norm_t)
                if norm_h in heldout_norm or exact_h in heldout_exact:
                    rejects["heldout_prompt_overlap"] += 1
                    row_i += 1
                    continue

                v5_reason = check_v5_text_overlap(
                    sha256_u64(norm_t),
                    sha256_u64(exact_text_key(txt_s)),
                    v5_norm_all,
                    v5_exact_all,
                    v5_norm_vt,
                    v5_exact_vt,
                )
                if v5_reason is not None:
                    rejects[v5_reason] += 1
                    row_i += 1
                    continue

                if norm_h in v52_norm:
                    rejects["v52_manifest_text_overlap"] += 1
                    row_i += 1
                    continue

                spk_norm_key = (spk_s, norm_h)
                if spk_norm_key in seen_spk_norm:
                    rejects["within_speaker_text_dup"] += 1
                    row_i += 1
                    continue
                seen_spk_norm.add(spk_norm_key)

                kept_pre_cap.append(
                    {
                        "clip_id": f"globe_v2_{pq_path.stem}_{row_i:06d}",
                        "source_file": pq_path.name,
                        "row_idx": row_i,
                        "speaker_id": f"globev2_{spk_s}",
                        "raw_speaker_id": spk_s,
                        "bucket": bucket,
                        "dual_meta_variety": dual_meta,
                        "accent_raw": acc_s,
                        "duration_meta": round(dur_f, 3),
                        "text": txt_s,
                        "norm_sha256": norm_h,
                        "age": str(age or ""),
                        "gender": str(gen or ""),
                    }
                )
                row_i += 1
        if (pq_idx + 1) % 40 == 0 or (pq_idx + 1) == len(parquets):
            print(
                f"  scanned {pq_idx+1}/{len(parquets)} parquets | "
                f"total={total_rows:,} | target_candidates={len(kept_pre_cap):,}",
                flush=True,
            )

    # Stage 2: Cross-speaker boilerplate sentence cap (<= max_speakers_per_sentence),
    # prioritizing rare accents first (au > nz > gb > us), deterministic tie-break via hash!
    kept_pre_cap.sort(
        key=lambda r: (
            BUCKET_PRIORITY[r["bucket"]],
            sha256_hex(f"{args.seed}:{r['clip_id']}"),
        )
    )
    sent_spk_counts: Counter = Counter()
    after_boilerplate: list[dict[str, Any]] = []
    for r in kept_pre_cap:
        nh = r["norm_sha256"]
        if sent_spk_counts[nh] >= args.max_speakers_per_sentence:
            rejects["cross_speaker_boilerplate_cap"] += 1
            continue
        sent_spk_counts[nh] += 1
        after_boilerplate.append(r)

    # Stage 3: Pre-UTMOS per-speaker candidate cap for high-volume buckets (us / gb)
    # so GPU UTMOS22 stays fast (~3-5 min) while giving every speaker ample headroom above final cap
    rng = np.random.default_rng(args.seed)
    by_spk: defaultdict[str, list[dict[str, Any]]] = defaultdict(list)
    for r in after_boilerplate:
        by_spk[r["speaker_id"]].append(r)

    candidates: list[dict[str, Any]] = []
    precap_dropped: Counter = Counter()
    for spk in sorted(by_spk.keys()):
        items = by_spk[spk]
        bucket = items[0]["bucket"]
        precap = (
            args.us_precap_per_spk
            if bucket == "us"
            else (args.gb_precap_per_spk if bucket == "gb" else None)
        )
        if precap is not None and len(items) > precap:
            # Deterministic random subsample of speaker's clips
            perm = rng.permutation(len(items))[:precap]
            kept_items = [items[int(i)] for i in perm]
            precap_dropped[bucket] += len(items) - len(kept_items)
            candidates.extend(kept_items)
        else:
            candidates.extend(items)

    # Sort candidates back by (source_file, row_idx) for single sequential parquet pass on GPU!
    candidates.sort(key=lambda r: (r["source_file"], r["row_idx"]))

    cand_by_bucket: Counter = Counter()
    cand_hrs_by_bucket: defaultdict[str, float] = defaultdict(float)
    cand_spks_by_bucket: defaultdict[str, set[str]] = defaultdict(set)
    for r in candidates:
        b = r["bucket"]
        cand_by_bucket[b] += 1
        cand_hrs_by_bucket[b] += r["duration_meta"] / 3600.0
        cand_spks_by_bucket[b].add(r["speaker_id"])

    reports_dir = args.root / "reports"
    reports_dir.mkdir(parents=True, exist_ok=True)
    cand_path = reports_dir / "en_globe_v2_candidates.jsonl"
    with cand_path.open("w", encoding="utf-8") as fp:
        for r in candidates:
            fp.write(json.dumps(r, ensure_ascii=False) + "\n")

    # Full accent distribution table (sorted by row count descending)
    accent_dist = [
        {
            "accent": acc,
            "rows": int(cnt),
            "hours": round(accent_secs[acc] / 3600.0, 3),
            "speakers": len(accent_spks[acc]),
            "bucket": classify_globe_accent_bucket(acc)[0],
            "dual_meta_variety": classify_globe_accent_bucket(acc)[1],
        }
        for acc, cnt in accent_rows.most_common()
    ]

    summary = {
        "repo_id": "MushanW/GLOBE_V2",
        "revision": GLOBE_REVISION,
        "license": "CC0-1.0",
        "split": "train",
        "num_parquets": len(parquets),
        "total_train_rows": total_rows,
        "total_train_hours": round(total_secs / 3600.0, 3),
        "unique_accents": len(accent_rows),
        "bucket_raw": {
            b: {
                "rows": int(bucket_raw_rows[b]),
                "hours": round(bucket_raw_secs[b] / 3600.0, 3),
                "speakers": len(bucket_raw_spks[b]),
            }
            for b in ("au", "nz", "gb", "us")
        },
        "rejects": dict(rejects),
        "precap_dropped": dict(precap_dropped),
        "candidates_for_utmos": {
            "total_clips": len(candidates),
            "total_hours": round(sum(cand_hrs_by_bucket.values()), 3),
            "by_bucket": {
                b: {
                    "clips": int(cand_by_bucket[b]),
                    "hours": round(cand_hrs_by_bucket[b], 3),
                    "speakers": len(cand_spks_by_bucket[b]),
                }
                for b in ("au", "nz", "gb", "us")
            },
        },
        "top_accents": accent_dist[:40],
        "all_accents_count": len(accent_dist),
        "candidates_path": str(cand_path),
        "elapsed_s": round(time.perf_counter() - t0, 2),
    }
    (reports_dir / "en_globe_v2_prep_summary.json").write_text(
        json.dumps(summary, indent=2, ensure_ascii=False), encoding="utf-8"
    )
    (reports_dir / "en_globe_v2_accent_dist.json").write_text(
        json.dumps(accent_dist, indent=2, ensure_ascii=False), encoding="utf-8"
    )

    print(
        f"[prep_globe_v2] DONE in {summary['elapsed_s']:.1f}s: "
        f"train={total_rows:,} rows ({summary['total_train_hours']:.1f}h) -> "
        f"candidates={len(candidates):,} ({summary['candidates_for_utmos']['total_hours']:.1f}h) "
        f"| by_bucket={summary['candidates_for_utmos']['by_bucket']}",
        flush=True,
    )
    print(f"[prep_globe_v2] Rejects: {dict(rejects)}", flush=True)


if __name__ == "__main__":
    main()
