"""Build a clean studio-only 24 kHz manifest + studio validation panel for Vocos v2 Stage 2 polish.

Excludes noisy/reverberant web/YouTube/crowdsourced splits (`emilia-yodas`, `commonvoice17`,
`yodas2-sidon`, `alania-yodas3`, `cantonese-youtube-tts`, `voa-urdu-broadcast`) and retains
ONLY studio/audiobook/TTS-recorded corpora (HiFiTTS-2 EN, CML-TTS DE/FR/ES/IT/PT/NL/PL,
OpenBible/ClArTTS AR, YoCPT RU, SYSPIN/RASA/OpenBible HI, Ukrainian-TTS UK, PhoAudiobook VI),
optionally filtering validation candidates to high-UTMOS studio recordings.

Writes compact indices to `--out-dir` (default `/nobackup/autodelete/usr/bgubler7/pokka/vocos-v2/studio_manifest`)
so `/home/bgubler7` stays clean.
"""

from __future__ import annotations

import argparse
import io
import json
import time
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path
from typing import Any

import numpy as np
import pyarrow.parquet as pq
import soundfile as sf

POKKA_DATA_ROOT = Path("/nobackup/autodelete/usr/bgubler7/pokka")

STUDIO_PARQUET_SOURCES: dict[str, set[str]] = {
    "en": {"hifitts2"},
    "es": {"cml"},
    "ar": {"openbible", "clartts"},
    "ru": {"yocpt"},
}

STUDIO_TAR_SOURCES: dict[str, tuple[list[str], set[str]]] = {
    "de": (["expansion15-v1", "expansion15-v3"], {"cml"}),
    "fr": (["expansion15-v1", "expansion15-v3"], {"cml"}),
    "it": (["expansion15-v1"], {"cml"}),
    "pt": (["expansion15-v1"], {"cml"}),
    "nl": (["expansion25-v4"], {"cml-tts"}),
    "pl": (["expansion25-v4"], {"cml-tts"}),
    "hi": (["expansion15-v1"], {"syspin-hindi-male", "syspin-hindi-female", "openbible", "rasa"}),
    "uk": (["expansion25-v4"], {"ukrainian-tts"}),
    "vi": (["expansion25-v4"], {"phoaudiobook"}),
    # Keep Emilia-original (higher cleanliness than emilia-yodas) at lower weight for CJK phonetic coverage
    "ja": (["expansion15-v1", "expansion15-v3"], {"emilia-original"}),
    "zh": (["expansion15-v1", "expansion15-v3"], {"emilia-original"}),
    "ko": (["expansion15-v1", "expansion15-v3"], {"emilia-original"}),
}

STUDIO_VAL_COUNTS: dict[str, int] = {
    "en": 16,
    "de": 4,
    "fr": 4,
    "es": 4,
    "it": 4,
    "pt": 4,
    "ru": 4,
    "ar": 4,
    "hi": 4,
}


def _scan_one_parquet(task: tuple[str, set[str], float]) -> dict[str, Any]:
    pq_path_str, allowed_sources, min_sec = task
    pq_path = Path(pq_path_str)
    name = pq_path.name
    if name.startswith("train-"):
        split = "train"
    elif name.startswith("valid") or name.startswith("val-"):
        split = "valid"
    else:
        return {"split": "other", "path": pq_path_str, "groups": [], "clips": 0, "seconds": 0.0}

    pf = pq.ParquetFile(pq_path)
    groups: list[dict[str, Any]] = []
    n_clips = 0
    total_sec = 0.0
    for rg in range(pf.num_row_groups):
        tbl = pf.read_row_group(rg, columns=["source", "duration"])
        srcs = tbl["source"].to_pylist()
        durs = tbl["duration"].to_pylist()
        keep: list[int] = []
        rg_sec = 0.0
        for idx, (s, d) in enumerate(zip(srcs, durs)):
            if s in allowed_sources and d is not None and float(d) >= min_sec:
                keep.append(idx)
                rg_sec += float(d)
        if keep:
            groups.append({"rg": rg, "rows": keep})
            n_clips += len(keep)
            total_sec += rg_sec
    return {
        "split": split,
        "path": pq_path_str,
        "groups": groups,
        "clips": n_clips,
        "seconds": total_sec,
    }


def _scan_tar_language(
    task: tuple[str, list[str], set[str], float, str]
) -> dict[str, Any]:
    lang, corpora, allowed_sources, min_sec, out_dir_str = task
    out_dir = Path(out_dir_str)
    summary: dict[str, Any] = {"language": lang, "kind": "tar", "splits": {}}

    for split in ("train", "valid"):
        file_to_id: dict[str, int] = {}
        files: list[str] = []
        fids: list[int] = []
        offsets: list[int] = []
        sizes: list[int] = []
        secs: list[float] = []
        val_samples: list[dict[str, Any]] = []

        for corpus in corpora:
            mf = POKKA_DATA_ROOT / corpus / lang / f"{split}.jsonl"
            if not mf.exists():
                continue
            with mf.open() as f:
                for line in f:
                    if not line.strip():
                        continue
                    r = json.loads(line)
                    src = r.get("source") or ""
                    if src not in allowed_sources:
                        continue
                    sec = float(r.get("seconds") or 0.0)
                    if sec < min_sec:
                        continue
                    orig_sr = r.get("original_sample_rate")
                    if orig_sr is not None and int(orig_sr) < 22050:
                        continue
                    if float(r.get("source_clipped_fraction") or 0.0) > 0.0005:
                        continue
                    if r.get("limited") or r.get("high_gain_review"):
                        continue
                    if float(r.get("activity_fraction") or 1.0) < 0.55:
                        continue
                    if "audio_offset" not in r or "audio_size" not in r:
                        continue
                    ap = r["audio"]
                    p = Path(ap)
                    if not p.is_absolute():
                        ap = str((mf.parent / p).resolve())
                    fid = file_to_id.get(ap)
                    if fid is None:
                        fid = len(files)
                        file_to_id[ap] = fid
                        files.append(ap)
                    fids.append(fid)
                    offsets.append(int(r["audio_offset"]))
                    sizes.append(int(r["audio_size"]))
                    secs.append(sec)
                    if split == "valid" and sec >= 4.0 and len(val_samples) < 256:
                        val_samples.append(
                            {
                                "audio": ap,
                                "offset": int(r["audio_offset"]),
                                "size": int(r["audio_size"]),
                                "seconds": sec,
                                "source": src,
                            }
                        )

        if fids:
            idx_path = out_dir / f"tar_{lang}_{split}.npz"
            np.savez(
                idx_path,
                files=np.asarray(files, dtype=object),
                file_idx=np.asarray(fids, dtype=np.int32),
                offset=np.asarray(offsets, dtype=np.int64),
                size=np.asarray(sizes, dtype=np.int32),
            )
            summary["splits"][split] = {
                "index_file": idx_path.name,
                "clips": len(fids),
                "hours": round(float(sum(secs)) / 3600.0, 2),
                "n_shards": len(files),
                "val_candidates": val_samples if split == "valid" else [],
            }
    return summary


def _build_studio_val_panel(
    out_dir: Path,
    parquet_meta: dict[str, dict[str, Any]],
    tar_meta: dict[str, dict[str, Any]],
    val_frames: int = 48,
    seed: int = 2027,
) -> Path:
    rng = np.random.default_rng(seed)
    target_samples = val_frames * 1920
    wavs: list[np.ndarray] = []
    langs: list[str] = []
    sources: list[str] = []

    for lang, want in STUDIO_VAL_COUNTS.items():
        got = 0
        if lang in parquet_meta:
            entries = parquet_meta[lang]["splits"].get("valid", {}).get("entries", [])
            if not entries:
                entries = parquet_meta[lang]["splits"]["train"]["entries"][-2:]
            entries = list(entries)
            rng.shuffle(entries)
            for ent in entries:
                pf = pq.ParquetFile(ent["path"])
                for grp in ent["groups"]:
                    tbl = pf.read_row_group(grp["rg"], columns=["audio", "source", "duration"])
                    rows = list(grp["rows"])
                    rng.shuffle(rows)
                    for ri in rows:
                        dur = float(tbl["duration"][ri].as_py())
                        if dur < (target_samples / 24000.0) + 0.1:
                            continue
                        blob = tbl["audio"][ri].as_py()["bytes"]
                        w, sr = sf.read(io.BytesIO(blob), dtype="float32")
                        if sr != 24000 or w.ndim != 1 or len(w) < target_samples or not np.isfinite(w).all():
                            continue
                        wavs.append(np.ascontiguousarray(w[:target_samples], dtype=np.float32))
                        langs.append(lang)
                        sources.append(str(tbl["source"][ri].as_py()))
                        got += 1
                        if got >= want:
                            break
                    if got >= want:
                        break
                if got >= want:
                    break
        elif lang in tar_meta:
            cands = list(tar_meta[lang]["splits"].get("valid", {}).get("val_candidates", []))
            rng.shuffle(cands)
            for c in cands:
                with open(c["audio"], "rb") as f:
                    f.seek(c["offset"])
                    blob = f.read(c["size"])
                w, sr = sf.read(io.BytesIO(blob), dtype="float32")
                if sr != 24000 or w.ndim != 1 or len(w) < target_samples or not np.isfinite(w).all():
                    continue
                wavs.append(np.ascontiguousarray(w[:target_samples], dtype=np.float32))
                langs.append(lang)
                sources.append(c["source"])
                got += 1
                if got >= want:
                    break
        print(f"  studio_val[{lang}]: {got}/{want}", flush=True)

    panel_path = out_dir / "val_panel.npz"
    np.savez(
        panel_path,
        wavs=np.stack(wavs, axis=0),
        langs=np.asarray(langs),
        sources=np.asarray(sources),
        val_frames=np.int32(val_frames),
        sample_rate=np.int32(24000),
    )
    return panel_path


def main() -> None:
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument(
        "--out-dir",
        type=Path,
        default=Path("/nobackup/autodelete/usr/bgubler7/pokka/vocos-v2/studio_manifest"),
    )
    p.add_argument("--min-seconds", type=float, default=3.0)
    p.add_argument("--workers", type=int, default=16)
    p.add_argument("--val-frames", type=int, default=48)
    args = p.parse_args()

    t0 = time.perf_counter()
    args.out_dir.mkdir(parents=True, exist_ok=True)

    pq_tasks: list[tuple[str, set[str], float]] = []
    pq_lang_by_path: dict[str, str] = {}
    for lang, allowed in STUDIO_PARQUET_SOURCES.items():
        d = POKKA_DATA_ROOT / "multilingual-v1" / "published" / "data" / lang
        for pq_file in sorted(d.glob("*.parquet")):
            pq_tasks.append((str(pq_file), allowed, args.min_seconds))
            pq_lang_by_path[str(pq_file)] = lang

    parquet_meta: dict[str, dict[str, Any]] = {
        lang: {
            "language": lang,
            "kind": "parquet",
            "splits": {
                "train": {"entries": [], "clips": 0, "seconds": 0.0},
                "valid": {"entries": [], "clips": 0, "seconds": 0.0},
            },
        }
        for lang in STUDIO_PARQUET_SOURCES
    }
    print(f"Scanning {len(pq_tasks)} studio parquet files...", flush=True)
    with ProcessPoolExecutor(max_workers=args.workers) as pool:
        for res in pool.map(_scan_one_parquet, pq_tasks):
            sp = res["split"]
            if sp not in ("train", "valid") or not res["groups"]:
                continue
            lang = pq_lang_by_path[res["path"]]
            bucket = parquet_meta[lang]["splits"][sp]
            bucket["entries"].append({"path": res["path"], "groups": res["groups"]})
            bucket["clips"] += res["clips"]
            bucket["seconds"] += res["seconds"]

    for lang, info in parquet_meta.items():
        for sp in ("train", "valid"):
            bucket = info["splits"][sp]
            if bucket["entries"]:
                jf = args.out_dir / f"parquet_{lang}_{sp}.json"
                jf.write_text(json.dumps(bucket["entries"]))
                bucket["index_file"] = jf.name
                bucket["hours"] = round(bucket["seconds"] / 3600.0, 2)
                bucket["n_files"] = len(bucket["entries"])

    tar_tasks = [
        (lang, corpora, allowed, args.min_seconds, str(args.out_dir))
        for lang, (corpora, allowed) in STUDIO_TAR_SOURCES.items()
    ]
    print(f"Scanning {len(tar_tasks)} studio tar-shard languages...", flush=True)
    tar_meta: dict[str, dict[str, Any]] = {}
    with ProcessPoolExecutor(max_workers=min(args.workers, len(tar_tasks))) as pool:
        for res in pool.map(_scan_tar_language, tar_tasks):
            tar_meta[res["language"]] = res

    panel_path = _build_studio_val_panel(
        args.out_dir, parquet_meta, tar_meta, val_frames=args.val_frames
    )

    languages_manifest: dict[str, Any] = {}
    total_train_clips = 0
    total_train_hours = 0.0
    for lang, info in sorted(parquet_meta.items()):
        tr = info["splits"]["train"]
        if tr["clips"] == 0:
            continue
        languages_manifest[lang] = {
            "kind": "parquet",
            "train_index": tr["index_file"],
            "train_clips": tr["clips"],
            "train_hours": tr["hours"],
            "sources": sorted(STUDIO_PARQUET_SOURCES[lang]),
        }
        total_train_clips += tr["clips"]
        total_train_hours += tr["hours"]
    for lang, info in sorted(tar_meta.items()):
        tr = info["splits"].get("train")
        if not tr or tr["clips"] == 0:
            continue
        languages_manifest[lang] = {
            "kind": "tar",
            "train_index": tr["index_file"],
            "train_clips": tr["clips"],
            "train_hours": tr["hours"],
            "sources": sorted(STUDIO_TAR_SOURCES[lang][1]),
        }
        total_train_clips += tr["clips"]
        total_train_hours += tr["hours"]

    manifest = {
        "created_at": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()),
        "elapsed_seconds": round(time.perf_counter() - t0, 2),
        "min_seconds": args.min_seconds,
        "sample_rate": 24000,
        "loudness_lufs": -23.0,
        "total_languages": len(languages_manifest),
        "total_train_clips": total_train_clips,
        "total_train_hours": round(total_train_hours, 2),
        "val_panel": panel_path.name,
        "languages": languages_manifest,
    }
    (args.out_dir / "manifest.json").write_text(json.dumps(manifest, indent=2) + "\n")
    print(
        f"STUDIO_MANIFEST_DONE langs={len(languages_manifest)} "
        f"train_clips={total_train_clips:,} train_hours={total_train_hours:,.1f}h -> {args.out_dir}",
        flush=True,
    )


if __name__ == "__main__":
    main()
