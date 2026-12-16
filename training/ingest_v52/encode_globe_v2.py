"""1-GPU batched UTMOS22 quality gating, speaker-diverse selection, and FP32 Mimi encoding for GLOBE_V2.

Pass 1:
  - Streams staged `train-*.parquet` files for candidates from `prep_globe_v2.py`.
  - Decodes audio, enforces exact decoded duration (`1.5s <= dur <= 25.0s`), checks voice-preset
    audio fingerprints (`heldout_voice_fps.npz`), computes within-dataset audio fingerprints,
    and runs batched GPU `utmos22_strong` (`TORCH_HOME/.../tarepan_SpeechMOS_v1.2.0`) on the
    first 10s at 16 kHz (verifying batched-vs-single equivalence).
  - Applies per-bucket UTMOS thresholds (`au >= 3.50`, `gb >= 3.60`, `nz >= 3.60`, `us >= 3.75`),
    within-dataset audio near-dup removal, per-speaker caps (`au/gb/nz <= 150 clips & <= 30 min`,
    `us <= 50 clips & <= 30 min`), and speaker-diverse round-robin volume caps (`au/nz: 100%`,
    `gb <= 40.0h`, `us <= 40.0h`).
  - Writes verified manifest `manifests/en_globe_v2.jsonl`.

Pass 2:
  - Encodes the selected manifest with the exact pinned FP32 (TF32-disabled) v5 Mimi encoder
    (`codec_hash == 29335a056899c615a95664894c691222d4eb3b2c060009bacbaf0f676cb8ce2b`) into
    fp16 shards `mimi_shards/shard-v52-globe-{000..}.safetensors` (source=`globe-v2`).
"""

from __future__ import annotations

import argparse
import hashlib
import io
import json
import math
import os
import sys
import time
from collections import Counter, defaultdict
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
from typing import Any

import numpy as np
import pyarrow.parquet as pq
import soundfile as sf
import torch
from safetensors.numpy import save_file
from scipy.signal import resample_poly

_HERE = Path(__file__).resolve().parent
if str(_HERE) not in sys.path:
    sys.path.insert(0, str(_HERE))

from common import audio_fingerprint, frame_log_rms_envelope  # noqa: E402
from encode_mimi_v52 import (  # noqa: E402
    EXPECTED_CODEC,
    MAX_FRAMES,
    check_equivalence,
    encode_many,
    make_voice_prefix,
    resample_to_24k_mono,
)
from prep_globe_v2 import (  # noqa: E402
    BUCKET_MAX_CLIPS_PER_SPK,
    BUCKET_MAX_HOURS,
    BUCKET_MAX_SECS_PER_SPK,
    BUCKET_PRIORITY,
    BUCKET_UTMOS_MIN,
)
from process_dataset import (  # noqa: E402
    decode_audio_field,
    match_voice_preset_audio,
)
from stage_globe_v2 import REVISION as GLOBE_REVISION  # noqa: E402


def load_voice_preset_refs(path: Path, lang: str = "en") -> list[dict[str, Any]]:
    refs: list[dict[str, Any]] = []
    with np.load(path, allow_pickle=False) as z:
        names = z["names"]
        langs = z["langs"]
        durs = z["durs"]
        vecs = z["vecs"]
        for i in range(len(names)):
            if str(langs[i]) != lang:
                continue
            refs.append(
                {
                    "name": str(names[i]),
                    "lang": str(langs[i]),
                    "dur": float(durs[i]),
                    "vec": np.asarray(vecs[i], dtype=np.float32),
                    "env": np.asarray(z[f"env_{i}"], dtype=np.float32)
                    if f"env_{i}" in z.files
                    else None,
                }
            )
    return refs

DEFAULT_ROOT = Path("scratch/ingest-v52")
UTMOS_SR = 16000
UTMOS_MAX_SAMPLES = UTMOS_SR * 10  # First 10s, matching audit_v52 & globe-v2-earcheck


def resample_to_16k_10s(samples: np.ndarray, sr: int) -> np.ndarray:
    x = np.asarray(samples, dtype=np.float32)
    if x.ndim == 2:
        x = x.mean(axis=1)
    x = x[: int(sr) * 10]
    if int(sr) != UTMOS_SR:
        g = math.gcd(int(sr), UTMOS_SR)
        x16 = resample_poly(x, UTMOS_SR // g, int(sr) // g).astype(np.float32)
    else:
        x16 = np.ascontiguousarray(x, dtype=np.float32)
    return x16[:UTMOS_MAX_SAMPLES]


@torch.inference_mode()
def score_utmos_batch(
    mos,
    waves_16k: list[np.ndarray],
    *,
    bucket_samples: int = 800,  # 50 ms buckets -> negligible padding (<50ms)
    max_batch: int = 48,
) -> np.ndarray:
    """Length-bucketed GPU UTMOS22 scoring (max padding <= 50ms per batch)."""
    n = len(waves_16k)
    out = np.empty(n, dtype=np.float32)
    groups: defaultdict[int, list[int]] = defaultdict(list)
    for idx, w in enumerate(waves_16k):
        bkey = (len(w) + bucket_samples - 1) // bucket_samples
        groups[bkey].append(idx)

    for bkey in sorted(groups.keys()):
        idxs = groups[bkey]
        for start in range(0, len(idxs), max_batch):
            sub = idxs[start : start + max_batch]
            max_len = max(len(waves_16k[i]) for i in sub)
            arr = np.zeros((len(sub), max_len), dtype=np.float32)
            for j, i in enumerate(sub):
                w = waves_16k[i]
                arr[j, : len(w)] = w
            scores = (
                mos(torch.from_numpy(arr).cuda(non_blocking=True), sr=UTMOS_SR)
                .float()
                .cpu()
                .numpy()
                .reshape(-1)
            )
            for j, i in enumerate(sub):
                out[i] = float(scores[j])
    return out


def verify_utmos_batch_equiv(mos, waves_16k: list[np.ndarray], batch_scores: np.ndarray) -> float:
    """Verify 50ms-bucketed batched UTMOS22 matches unpadded single-clip scoring."""
    if not waves_16k:
        return 0.0
    picks = sorted({0, len(waves_16k) // 3, (2 * len(waves_16k)) // 3, len(waves_16k) - 1})
    max_diff = 0.0
    with torch.inference_mode():
        for i in picks:
            s_single = float(
                mos(torch.from_numpy(waves_16k[i][None].copy()).cuda(), sr=UTMOS_SR).item()
            )
            diff = abs(s_single - float(batch_scores[i]))
            max_diff = max(max_diff, diff)
    assert max_diff < 0.05, f"Batched vs single UTMOS22 diff too large: {max_diff:.4f}"
    return max_diff


def select_globe_v2_slice(
    scored_rows: list[dict[str, Any]],
    *,
    utmos_min_by_bucket: dict[str, float] = BUCKET_UTMOS_MIN,
    max_hours_by_bucket: dict[str, float | None] = BUCKET_MAX_HOURS,
    max_clips_per_spk_by_bucket: dict[str, int] = BUCKET_MAX_CLIPS_PER_SPK,
    max_secs_per_spk: float = BUCKET_MAX_SECS_PER_SPK,
) -> tuple[list[dict[str, Any]], dict[str, Any]]:
    """Apply UTMOS gates, within-dataset audio near-dup removal, per-speaker caps, and
    speaker-diverse round-robin volume caps cleanly & deterministically."""
    rejects: Counter = Counter()

    # 1. UTMOS threshold filter
    passed_utmos: list[dict[str, Any]] = []
    for r in scored_rows:
        b = r["bucket"]
        thr = utmos_min_by_bucket[b]
        u = float(r["utmos22"])
        if not np.isfinite(u) or u < thr:
            rejects[f"utmos_below_{b}"] += 1
            continue
        passed_utmos.append(r)

    # 2. Within-GLOBE audio near-dup removal (priority: rare accent, then highest UTMOS)
    passed_utmos.sort(
        key=lambda r: (BUCKET_PRIORITY[r["bucket"]], -float(r["utmos22"]), r["clip_id"])
    )
    audio_seen: dict[tuple[int, str], list[np.ndarray]] = defaultdict(list)
    deduped: list[dict[str, Any]] = []
    for r in passed_utmos:
        key = (int(r["duration_bucket_50ms"]), str(r["fp_hash"]))
        vec = np.asarray(r["env_vec"], dtype=np.float32)
        if any(float(np.dot(vec, prev)) >= 0.995 for prev in audio_seen[key]):
            rejects["within_dataset_audio_dup"] += 1
            continue
        audio_seen[key].append(vec)
        # Strip heavy env_vec before saving final manifest
        clean_r = {k: v for k, v in r.items() if k != "env_vec"}
        deduped.append(clean_r)

    # 3. Per-bucket speaker-diverse round-robin selection with per-speaker clip & duration caps
    selected: list[dict[str, Any]] = []
    bucket_stats: dict[str, Any] = {}

    for bucket in ("au", "nz", "gb", "us"):
        b_rows = [r for r in deduped if r["bucket"] == bucket]
        by_spk: defaultdict[str, list[dict[str, Any]]] = defaultdict(list)
        for r in b_rows:
            by_spk[r["speaker_id"]].append(r)

        max_clips_spk = max_clips_per_spk_by_bucket[bucket]
        max_hrs = max_hours_by_bucket[bucket]
        max_secs_budget = (max_hrs * 3600.0) if max_hrs is not None else float("inf")

        # Sort each speaker's clips by highest UTMOS first (deterministic tie-break on clip_id)
        spk_queues: dict[str, list[dict[str, Any]]] = {}
        for spk in sorted(by_spk.keys()):
            items = sorted(
                by_spk[spk],
                key=lambda x: (-float(x["utmos22"]), x["clip_id"]),
            )
            # Enforce per-speaker clip & duration cap upfront
            capped: list[dict[str, Any]] = []
            spk_sec = 0.0
            for item in items:
                if len(capped) >= max_clips_spk:
                    rejects[f"per_spk_clip_cap_{bucket}"] += 1
                    continue
                if spk_sec + float(item["duration"]) > max_secs_per_spk:
                    rejects[f"per_spk_dur_cap_{bucket}"] += 1
                    continue
                capped.append(item)
                spk_sec += float(item["duration"])
            if capped:
                spk_queues[spk] = capped

        # Round-robin across speakers (speakers ordered by mean UTMOS desc for high-precision tie-break)
        spk_order = sorted(
            spk_queues.keys(),
            key=lambda s: (-float(np.mean([x["utmos22"] for x in spk_queues[s]])), s),
        )
        b_sel: list[dict[str, Any]] = []
        b_secs = 0.0
        round_idx = 0
        while spk_order and b_secs < max_secs_budget:
            next_spks: list[str] = []
            for spk in spk_order:
                q = spk_queues[spk]
                if round_idx >= len(q):
                    continue
                cand = q[round_idx]
                d = float(cand["duration"])
                if b_secs + d > max_secs_budget:
                    rejects[f"volume_cap_{bucket}"] += 1
                    continue
                b_sel.append(cand)
                b_secs += d
                if round_idx + 1 < len(q):
                    next_spks.append(spk)
            spk_order = next_spks
            round_idx += 1

        # Count any remaining clips dropped by volume cap
        total_capped = sum(len(q) for q in spk_queues.values())
        rem_vol = total_capped - len(b_sel) - rejects[f"volume_cap_{bucket}"]
        if rem_vol > 0:
            rejects[f"volume_cap_{bucket}"] += rem_vol

        selected.extend(b_sel)
        u_vals = [float(x["utmos22"]) for x in b_sel]
        spk_cnts = Counter(x["speaker_id"] for x in b_sel)
        bucket_stats[bucket] = {
            "utmos_threshold": utmos_min_by_bucket[bucket],
            "budget_hours": max_hours_by_bucket[bucket],
            "max_clips_per_spk": max_clips_spk,
            "passed_utmos_clips": len(b_rows),
            "selected_clips": len(b_sel),
            "selected_hours": round(b_secs / 3600.0, 4),
            "selected_speakers": len(spk_cnts),
            "max_clips_single_spk": max(spk_cnts.values()) if spk_cnts else 0,
            "utmos_mean": round(float(np.mean(u_vals)), 3) if u_vals else None,
            "utmos_median": round(float(np.median(u_vals)), 3) if u_vals else None,
            "utmos_min": round(float(np.min(u_vals)), 3) if u_vals else None,
        }

    # Deterministic final ordering by (source_file, row_idx) for single-pass Mimi encoding
    selected.sort(key=lambda r: (r["source_file"], int(r["row_idx"])))
    return selected, {
        "rejects": dict(rejects),
        "by_bucket": bucket_stats,
        "selected_total_clips": len(selected),
        "selected_total_hours": round(
            sum(float(r["duration"]) for r in selected) / 3600.0, 4
        ),
        "selected_total_speakers": len({r["speaker_id"] for r in selected}),
    }


def run_pass1_score_and_select(
    root: Path,
    *,
    torch_home: Path,
    min_dur: float,
    max_dur: float,
    decode_workers: int,
) -> tuple[list[dict[str, Any]], dict[str, Any]]:
    t0 = time.perf_counter()
    cand_path = root / "reports" / "en_globe_v2_candidates.jsonl"
    manifest_path = root / "manifests" / "en_globe_v2.jsonl"
    select_summary_path = root / "reports" / "en_globe_v2_select_summary.json"

    if manifest_path.exists() and select_summary_path.exists():
        sel = [
            json.loads(line)
            for line in manifest_path.open("r", encoding="utf-8")
            if line.strip()
        ]
        ssum = json.loads(select_summary_path.read_text(encoding="utf-8"))
        print(
            f"[pass1] SKIP (existing manifest): {len(sel):,} clips ({ssum['selected_total_hours']:.2f}h)",
            flush=True,
        )
        return sel, ssum

    staged_dir = root / "raw" / "en_globe_v2" / GLOBE_REVISION / "data"
    voice_refs = load_voice_preset_refs(root / "blocklist" / "heldout_voice_fps.npz")

    # Group candidates by parquet file
    by_file: dict[str, dict[int, dict[str, Any]]] = defaultdict(dict)
    n_cands = 0
    with cand_path.open("r", encoding="utf-8") as fp:
        for line in fp:
            if not line.strip():
                continue
            r = json.loads(line)
            by_file[r["source_file"]][int(r["row_idx"])] = r
            n_cands += 1

    print(
        f"[pass1] Scoring {n_cands:,} candidates across {len(by_file)} parquets on GPU UTMOS22 ...",
        flush=True,
    )

    os.environ["TORCH_HOME"] = str(torch_home)
    mos = (
        torch.hub.load(
            str(torch_home / "hub" / "tarepan_SpeechMOS_v1.2.0"),
            "utmos22_strong",
            source="local",
            trust_repo=True,
        )
        .eval()
        .cuda()
    )

    def _decode_one(item: tuple[dict[str, Any], Any]):
        r, aval = item
        try:
            samples, sr, _ = decode_audio_field(aval)
        except Exception:
            return r, "decode_error", None
        dur_s = len(samples) / float(sr)
        if dur_s < min_dur:
            return r, "decoded_dur_lt_min", None
        if dur_s > max_dur:
            return r, "decoded_dur_gt_max", None
        if not np.isfinite(samples).all():
            return r, "non_finite_audio", None
        fp = audio_fingerprint(samples, sr)
        if fp["rms"] < 1e-4:
            return r, "near_silent", None
        matched, vname, vscore = match_voice_preset_audio(fp, None, "en", voice_refs)
        if matched:
            return r, f"voice_preset_audio:{vname}:{vscore:.3f}", None
        w16 = resample_to_16k_10s(samples, sr)
        return r, None, (dur_s, int(sr), fp, w16)

    scored_rows: list[dict[str, Any]] = []
    decode_rejects: Counter = Counter()
    equiv_checked = False
    max_utmos_equiv_diff = 0.0
    n_scored = 0

    with ThreadPoolExecutor(max_workers=decode_workers) as pool:
        for fi, sf_name in enumerate(sorted(by_file.keys())):
            pq_path = staged_dir / sf_name
            want_map = by_file[sf_name]
            pf = pq.ParquetFile(pq_path)
            row_i = 0
            pending: list[tuple[dict[str, Any], Any]] = []

            def _flush_pending(pend: list[tuple[dict[str, Any], Any]]) -> None:
                nonlocal equiv_checked, max_utmos_equiv_diff, n_scored
                res = list(pool.map(_decode_one, pend))
                ok_items = []
                waves_16k = []
                for r, err, payload in res:
                    if err is not None:
                        tag = err.split(":")[0]
                        decode_rejects[tag] += 1
                        continue
                    dur_s, sr, fp, w16 = payload
                    ok_items.append((r, dur_s, sr, fp))
                    waves_16k.append(w16)
                if not ok_items:
                    return
                scores = score_utmos_batch(mos, waves_16k)
                if not equiv_checked and len(waves_16k) >= 8:
                    max_utmos_equiv_diff = verify_utmos_batch_equiv(mos, waves_16k, scores)
                    equiv_checked = True
                    print(
                        f"  [pass1] UTMOS22 batched-vs-single max_abs_diff={max_utmos_equiv_diff:.4f} (PASS)",
                        flush=True,
                    )
                for (r, dur_s, sr, fp), u in zip(ok_items, scores, strict=True):
                    scored_rows.append(
                        {
                            **r,
                            "duration": round(float(dur_s), 4),
                            "sr": sr,
                            "utmos22": round(float(u), 4),
                            "rms": round(float(fp["rms"]), 5),
                            "duration_bucket_50ms": int(fp["duration_bucket_50ms"]),
                            "fp_hash": str(fp["fp_hash"]),
                            "env_vec": fp["env_vec"],
                        }
                    )
                n_scored += len(ok_items)

            for rb in pf.iter_batches(batch_size=128, columns=["audio"]):
                col = rb.column(0)
                for j in range(len(col)):
                    r = want_map.get(row_i)
                    if r is not None:
                        pending.append((r, col[j].as_py()))
                        if len(pending) >= 512:
                            _flush_pending(pending)
                            pending = []
                    row_i += 1
            if pending:
                _flush_pending(pending)

            if (fi + 1) % 25 == 0 or (fi + 1) == len(by_file):
                dt = time.perf_counter() - t0
                print(
                    f"  [pass1] {fi+1}/{len(by_file)} parquets | scored={n_scored:,}/{n_cands:,} "
                    f"({n_scored/max(1e-6, dt):.0f} clips/s) | rejects={dict(decode_rejects)}",
                    flush=True,
                )

    del mos
    torch.cuda.empty_cache()

    # Global UTMOS percentiles per bucket before gating (for report)
    utmos_dist_by_bucket: dict[str, Any] = {}
    for b in ("au", "nz", "gb", "us"):
        vals = np.array(
            [r["utmos22"] for r in scored_rows if r["bucket"] == b], dtype=np.float32
        )
        if len(vals):
            utmos_dist_by_bucket[b] = {
                "scored_clips": int(len(vals)),
                "mean": round(float(vals.mean()), 3),
                "p10": round(float(np.percentile(vals, 10)), 3),
                "median": round(float(np.percentile(vals, 50)), 3),
                "p90": round(float(np.percentile(vals, 90)), 3),
                "pass_rate_pct": round(
                    100.0 * float((vals >= BUCKET_UTMOS_MIN[b]).mean()), 2
                ),
            }

    selected, sel_summary = select_globe_v2_slice(scored_rows)
    sel_summary["decode_rejects"] = dict(decode_rejects)
    sel_summary["scored_total_clips"] = len(scored_rows)
    sel_summary["utmos_batch_equiv_max_diff"] = round(float(max_utmos_equiv_diff), 5)
    sel_summary["utmos_dist_before_gate"] = utmos_dist_by_bucket
    sel_summary["pass1_elapsed_s"] = round(time.perf_counter() - t0, 2)

    manifest_path.parent.mkdir(parents=True, exist_ok=True)
    with manifest_path.open("w", encoding="utf-8") as fp:
        for r in selected:
            fp.write(json.dumps(r, ensure_ascii=False) + "\n")
    select_summary_path.write_text(
        json.dumps(sel_summary, indent=2, ensure_ascii=False), encoding="utf-8"
    )
    print(
        f"[pass1] DONE in {sel_summary['pass1_elapsed_s']:.1f}s: "
        f"selected {sel_summary['selected_total_clips']:,} clips "
        f"({sel_summary['selected_total_hours']:.2f}h, {sel_summary['selected_total_speakers']:,} speakers) "
        f"| by_bucket={sel_summary['by_bucket']}",
        flush=True,
    )
    return selected, sel_summary


def run_pass2_mimi_encode(
    root: Path,
    selected: list[dict[str, Any]],
    *,
    pocket_tts_repo: Path,
    decode_workers: int,
    clips_per_shard: int = 40000,
) -> dict[str, Any]:
    t0 = time.perf_counter()
    out_dir = root / "mimi_shards"
    out_dir.mkdir(parents=True, exist_ok=True)
    receipt_path = out_dir / "receipt-en_globe_v2.json"
    if receipt_path.exists():
        rec = json.loads(receipt_path.read_text(encoding="utf-8"))
        if rec.get("codec_hash") == EXPECTED_CODEC and all(
            Path(s["shard_path"]).exists() for s in rec.get("shards", [])
        ):
            print(
                f"[pass2] SKIP (existing Mimi shards): {rec['encoded_clips']:,} clips across {len(rec['shards'])} shards",
                flush=True,
            )
            return rec

    torch.backends.cuda.matmul.allow_tf32 = False
    torch.backends.cudnn.allow_tf32 = False
    torch.set_float32_matmul_precision("highest")

    os.chdir(pocket_tts_repo)
    from training.modules.builders import load_model_config
    from training.scripts.precompute_latents import load_frozen_mimi, mimi_encode_hash

    mimi = (
        load_frozen_mimi(load_model_config("rc/assets/english-scratch.yaml", {}))
        .float()
        .eval()
        .cuda()
    )
    codec_hash = mimi_encode_hash(mimi)
    assert codec_hash == EXPECTED_CODEC, f"Codec hash mismatch: {codec_hash}"
    print(f"[pass2] Loaded pinned FP32 Mimi (codec={codec_hash[:16]}...)", flush=True)

    staged_dir = root / "raw" / "en_globe_v2" / GLOBE_REVISION / "data"

    # Split selected manifest into evenly sized shards (~40k clips each -> ~250-350 MB/shard)
    n_shards = max(1, (len(selected) + clips_per_shard - 1) // clips_per_shard)
    shard_slices = [
        selected[i * clips_per_shard : (i + 1) * clips_per_shard]
        for i in range(n_shards)
    ]

    shard_receipts: list[dict[str, Any]] = []
    max_equiv = 0.0

    def _decode_24k(item: tuple[dict[str, Any], Any]):
        r, aval = item
        samples, sr, _ = decode_audio_field(aval)
        w24 = resample_to_24k_mono(samples, sr)
        return r, w24, make_voice_prefix(w24, r["clip_id"])

    with ThreadPoolExecutor(max_workers=decode_workers) as pool:
        for si, s_rows in enumerate(shard_slices):
            ts = time.perf_counter()
            shard_path = out_dir / f"shard-v52-globe-{si:03d}.safetensors"
            meta_path = out_dir / f"meta-en_globe_v2-{si:03d}.jsonl"

            by_file: dict[str, dict[int, dict[str, Any]]] = defaultdict(dict)
            for r in s_rows:
                by_file[r["source_file"]][int(r["row_idx"])] = r

            lat_chunks: list[np.ndarray] = []
            lat_off = [0]
            v_chunks: list[np.ndarray] = []
            v_off = [0]
            sum_rows: list[np.ndarray] = []
            sumsq_rows: list[np.ndarray] = []
            meta_out: list[dict[str, Any]] = []
            local_idx = 0
            equiv_done = False

            def _encode_batch(pend: list[tuple[dict[str, Any], Any]]) -> None:
                nonlocal local_idx, equiv_done, max_equiv
                res = list(pool.map(_decode_24k, pend))
                b_rows = [x[0] for x in res]
                b_waves = [x[1] for x in res]
                b_prompts = [x[2] for x in res]
                lats = encode_many(mimi, b_waves)
                voices = encode_many(mimi, b_prompts)
                if not equiv_done:
                    err = check_equivalence(mimi, b_waves, lats)
                    max_equiv = max(max_equiv, err)
                    equiv_done = True
                for r, w24, z, vz in zip(b_rows, b_waves, lats, voices, strict=True):
                    nf = int(z.shape[0])
                    vf = int(vz.shape[0])
                    assert 1 <= nf <= MAX_FRAMES and 1 <= vf <= 75
                    assert np.isfinite(z).all() and np.isfinite(vz).all()
                    z64 = z.astype(np.float64)
                    sum_rows.append(z64.sum(axis=0))
                    sumsq_rows.append((z64 * z64).sum(axis=0))
                    lat_chunks.append(z.astype(np.float16))
                    lat_off.append(lat_off[-1] + nf)
                    v_chunks.append(vz.astype(np.float16))
                    v_off.append(v_off[-1] + vf)
                    meta_out.append(
                        {
                            "local_idx": local_idx,
                            "clip_id": r["clip_id"],
                            "lang": "en",
                            "source": "globe-v2",
                            "dataset": "en_globe_v2",
                            "speaker_id": r["speaker_id"],
                            "raw_speaker_id": r["raw_speaker_id"],
                            "bucket": r["bucket"],
                            "dual_meta_variety": r["dual_meta_variety"],
                            "accent_raw": r["accent_raw"],
                            "utmos22": r["utmos22"],
                            "target_only": False,
                            "text": r["text"],
                            "duration": round(len(w24) / 24000.0, 4),
                            "frames": nf,
                            "voice_frames": vf,
                        }
                    )
                    local_idx += 1

            for sf_name in sorted(by_file.keys()):
                want_map = by_file[sf_name]
                pf = pq.ParquetFile(staged_dir / sf_name)
                row_i = 0
                pending: list[tuple[dict[str, Any], Any]] = []
                for rb in pf.iter_batches(batch_size=128, columns=["audio"]):
                    col = rb.column(0)
                    for j in range(len(col)):
                        r = want_map.get(row_i)
                        if r is not None:
                            pending.append((r, col[j].as_py()))
                            if len(pending) >= 512:
                                _encode_batch(pending)
                                pending = []
                        row_i += 1
                if pending:
                    _encode_batch(pending)

            assert len(meta_out) == len(s_rows), (len(meta_out), len(s_rows))
            lat_all = np.concatenate(lat_chunks, axis=0)
            v_all = np.concatenate(v_chunks, axis=0)
            sum_arr = np.stack(sum_rows, axis=0).astype(np.float32)
            sumsq_arr = np.stack(sumsq_rows, axis=0).astype(np.float32)
            tmp_shard = shard_path.with_suffix(".safetensors.tmp")
            save_file(
                {
                    "latent": lat_all,
                    "latent_offsets": np.asarray(lat_off, dtype=np.int64),
                    "voice": v_all,
                    "voice_offsets": np.asarray(v_off, dtype=np.int64),
                    "sum": sum_arr,
                    "sumsq": sumsq_arr,
                },
                str(tmp_shard),
                metadata={
                    "codec_hash": codec_hash,
                    "dataset": "en_globe_v2",
                    "source": "globe-v2",
                    "lang": "en",
                    "shard_sub_idx": str(si),
                    "clips": str(len(meta_out)),
                },
            )
            os.replace(tmp_shard, shard_path)
            with meta_path.open("w", encoding="utf-8") as fp:
                for m in meta_out:
                    fp.write(json.dumps(m, ensure_ascii=False) + "\n")

            s_bytes = shard_path.stat().st_size
            s_hrs = sum(m["duration"] for m in meta_out) / 3600.0
            s_fhrs = (lat_off[-1] / 12.5) / 3600.0
            shard_receipts.append(
                {
                    "shard_sub_idx": si,
                    "shard_path": str(shard_path),
                    "meta_path": str(meta_path),
                    "shard_bytes": s_bytes,
                    "shard_mb": round(s_bytes / 1e6, 2),
                    "encoded_clips": len(meta_out),
                    "encoded_hours": round(s_hrs, 4),
                    "frame_hours": round(s_fhrs, 4),
                    "total_frames": int(lat_off[-1]),
                    "total_voice_frames": int(v_off[-1]),
                    "elapsed_s": round(time.perf_counter() - ts, 2),
                }
            )
            print(
                f"  [pass2] shard {si+1}/{n_shards}: {len(meta_out):,} clips, {s_hrs:.2f}h, "
                f"{s_bytes/1e6:.1f} MB in {shard_receipts[-1]['elapsed_s']:.1f}s",
                flush=True,
            )

    del mimi
    torch.cuda.empty_cache()

    rec = {
        "key": "en_globe_v2",
        "source": "globe-v2",
        "lang": "en",
        "codec_hash": codec_hash,
        "encoded_clips": sum(s["encoded_clips"] for s in shard_receipts),
        "encoded_hours": round(sum(s["encoded_hours"] for s in shard_receipts), 4),
        "frame_hours": round(sum(s["frame_hours"] for s in shard_receipts), 4),
        "total_shard_bytes": sum(s["shard_bytes"] for s in shard_receipts),
        "total_shard_mb": round(sum(s["shard_bytes"] for s in shard_receipts) / 1e6, 2),
        "max_equiv_rel_l2": round(float(max_equiv), 7),
        "shards": shard_receipts,
        "pass2_elapsed_s": round(time.perf_counter() - t0, 2),
    }
    receipt_path.write_text(json.dumps(rec, indent=2), encoding="utf-8")
    print(
        f"[pass2] DONE in {rec['pass2_elapsed_s']:.1f}s: {rec['encoded_clips']:,} clips, "
        f"{rec['encoded_hours']:.2f}h ({rec['frame_hours']:.2f} fh), {rec['total_shard_mb']:.1f} MB, "
        f"max_equiv_rel_l2={rec['max_equiv_rel_l2']:.2e}",
        flush=True,
    )
    return rec


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--root", type=Path, default=DEFAULT_ROOT)
    ap.add_argument(
        "--pocket-tts-repo",
        type=Path,
        default=Path("external/pocket-tts"),
    )
    ap.add_argument(
        "--torch-home",
        type=Path,
        default=Path("scratch/eval/torch_cache"),
    )
    ap.add_argument("--min-dur", type=float, default=1.5)
    ap.add_argument("--max-dur", type=float, default=25.0)
    ap.add_argument("--decode-workers", type=int, default=12)
    ap.add_argument("--clips-per-shard", type=int, default=40000)
    args = ap.parse_args()

    selected, sel_summary = run_pass1_score_and_select(
        args.root,
        torch_home=args.torch_home,
        min_dur=args.min_dur,
        max_dur=args.max_dur,
        decode_workers=args.decode_workers,
    )
    mimi_rec = run_pass2_mimi_encode(
        args.root,
        selected,
        pocket_tts_repo=args.pocket_tts_repo,
        decode_workers=args.decode_workers,
        clips_per_shard=args.clips_per_shard,
    )
    print(
        json.dumps(
            {
                "selected_clips": sel_summary["selected_total_clips"],
                "selected_hours": sel_summary["selected_total_hours"],
                "encoded_clips": mimi_rec["encoded_clips"],
                "encoded_hours": mimi_rec["encoded_hours"],
                "shards": len(mimi_rec["shards"]),
            }
        ),
        flush=True,
    )


if __name__ == "__main__":
    main()
