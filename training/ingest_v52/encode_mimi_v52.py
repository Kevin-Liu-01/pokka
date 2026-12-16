"""1-GPU FP32 (TF32-disabled) Mimi encoder for Pokka v5.2 staged manifests.

Reads all 10 verified manifests from `scratch/ingest-v52/manifests/`,
enforces v5 duration parity (`>= 1.5s`, `<= 30.0s`), decodes each dataset with its verified decoder
(PyAV for Ukrainian Ogg Opus, PyArrow zero-copy numpy for Mana-TTS, streaming tar.gz for FLEURS-R,
soundfile for WAV/FLAC), resamples to 24 kHz mono float32, and encodes full waveforms (`latent`)
plus independent 2.0-4.96s prefixes (`voice`) with the exact pinned v5 Mimi encoder
(`codec_hash == 29335a056899c615a95664894c691222d4eb3b2c060009bacbaf0f676cb8ce2b`).

Outputs fp16 consolidated-format shards (`latent`, `latent_offsets`, `voice`, `voice_offsets`,
`sum`, `sumsq`) under `scratch/ingest-v52/mimi_shards/`.
"""

from __future__ import annotations

import argparse
import hashlib
import io
import json
import math
import os
import sys
import tarfile
import time
from collections import defaultdict
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
from typing import Any

import numpy as np
import pyarrow.parquet as pq
import soundfile as sf
import torch
from safetensors.numpy import load_file, save_file
from scipy.signal import resample_poly

_HERE = Path(__file__).resolve().parent
if str(_HERE) not in sys.path:
    sys.path.insert(0, str(_HERE))

from common import DATASETS, DatasetSpec  # noqa: E402
from process_dataset import decode_audio_field  # noqa: E402

EXPECTED_CODEC = "29335a056899c615a95664894c691222d4eb3b2c060009bacbaf0f676cb8ce2b"
DEFAULT_ROOT = Path("scratch/ingest-v52")
TARGET_SR = 24000
FRAME_SAMPLES = 1920  # 80 ms at 24 kHz -> 12.5 Hz
MAX_FRAMES = 575  # FRAME_BUCKETS[-1]

DATASET_ORDER = list(DATASETS.keys())

SOURCE_NAME_MAP = {
    "pl_mc_speech": "mc-speech-pl",
    "fa_mana_tts": "mana-tts",
    "uk_opentts_oleksa": "opentts-oleksa",
    "uk_opentts_tetiana": "opentts-tetiana",
    "th_fleurs_r": "fleurs-r",
    "ko_fleurs_r": "fleurs-r",
    "yue_fleurs_r": "fleurs-r",
    "ja_fleurs_r": "fleurs-r",
    "en_vctk": "vctk",
    "en_libritts_r": "libritts-r",
}


def resample_to_24k_mono(samples: np.ndarray, sr: int) -> np.ndarray:
    x = np.asarray(samples, dtype=np.float32)
    if x.ndim == 2:
        x = x.mean(axis=1)
    if sr != TARGET_SR:
        g = math.gcd(int(sr), TARGET_SR)
        x = resample_poly(x, TARGET_SR // g, int(sr) // g).astype(np.float32)
    else:
        x = np.ascontiguousarray(x, dtype=np.float32)
    if not np.isfinite(x).all():
        raise ValueError("Non-finite audio after resampling")
    return x


def make_voice_prefix(wave_24k: np.ndarray, clip_id: str) -> np.ndarray:
    """Independent 2.00-4.96s (25-62 frame) voice prefix, matching rc/multilingual/encode.py."""
    seconds = 2.0 + (int(hashlib.sha256(clip_id.encode()).hexdigest()[:8], 16) % 38) * 0.08
    n = min(len(wave_24k), round(seconds * TARGET_SR))
    return wave_24k[:n].copy()


@torch.inference_mode()
def encode_many(mimi, waves: list[np.ndarray]) -> list[np.ndarray]:
    """Length-sorted batched FP32 Mimi encoding matching rc/multilingual/encode.py."""
    order = sorted(range(len(waves)), key=lambda i: len(waves[i]))
    out: list[np.ndarray | None] = [None] * len(waves)
    pos = 0
    while pos < len(order):
        first = order[pos]
        first_frames = max(1, math.ceil(len(waves[first]) / FRAME_SAMPLES))
        max_n = min(64, max(1, 8192 // first_frames))
        ids = order[pos : pos + max_n]
        pos += len(ids)
        length = max(len(waves[i]) for i in ids)
        pad = math.ceil(length / FRAME_SAMPLES) * FRAME_SAMPLES
        array = np.zeros((len(ids), 1, pad), dtype=np.float32)
        for j, i in enumerate(ids):
            array[j, 0, : len(waves[i])] = waves[i]
        z = mimi.encode_to_latent(torch.from_numpy(array).cuda()).float().cpu().numpy()
        for j, i in enumerate(ids):
            nf = math.ceil(len(waves[i]) / FRAME_SAMPLES)
            out[i] = z[j, :nf].copy()
    return [x for x in out if x is not None]


def check_equivalence(mimi, waves: list[np.ndarray], lat: list[np.ndarray]) -> float:
    """Verify batched encode_many matches single-clip Mimi within rel_l2 < 2e-3."""
    if not waves:
        return 0.0
    picks = sorted(
        {
            0,
            len(waves) // 2,
            len(waves) - 1,
            min(range(len(waves)), key=lambda i: len(waves[i])),
            max(range(len(waves)), key=lambda i: len(waves[i])),
        }
    )
    max_err = 0.0
    with torch.inference_mode():
        for i in picks:
            actual = (
                mimi.encode_to_latent(torch.from_numpy(waves[i][None, None]).cuda())
                .float()
                .cpu()
                .numpy()[0]
            )
            assert actual.shape == lat[i].shape, (actual.shape, lat[i].shape)
            err = float(
                np.linalg.norm(actual - lat[i]) / (np.linalg.norm(actual) + 1e-9)
            )
            assert err < 2e-3, f"Batched/single Mimi mismatch: {err}"
            max_err = max(max_err, err)
    return max_err


def _iter_dataset_audio_batches(
    spec: DatasetSpec,
    kept_rows: list[dict[str, Any]],
    root: Path,
    *,
    batch_size: int = 512,
    decode_workers: int = 8,
):
    """Yield `(batch_rows, batch_waves_24k, batch_prompts_24k)` cleanly per source file."""
    staged_dir = root / "raw" / spec.key / spec.revision

    if spec.kind == "fleurs_r":
        by_fname = {Path(r["audio_path"]).name: r for r in kept_rows}
        train_tar = staged_dir / "data" / spec.locale / "audio" / "train.tar.gz"
        buf_rows, buf_waves, buf_prompts = [], [], []
        with tarfile.open(train_tar, mode="r:gz") as tf:
            for member in tf:
                if not member.isfile():
                    continue
                fname = Path(member.name).name
                r = by_fname.get(fname)
                if r is None:
                    continue
                raw_bytes = tf.extractfile(member).read()
                samples, sr = sf.read(io.BytesIO(raw_bytes), dtype="float32")
                w24 = resample_to_24k_mono(samples, sr)
                buf_rows.append(r)
                buf_waves.append(w24)
                buf_prompts.append(make_voice_prefix(w24, r["clip_id"]))
                if len(buf_rows) >= batch_size:
                    yield buf_rows, buf_waves, buf_prompts
                    buf_rows, buf_waves, buf_prompts = [], [], []
        if buf_rows:
            yield buf_rows, buf_waves, buf_prompts
        return

    # Parquet datasets: group manifest rows by source_file for single sequential read per parquet!
    by_file: dict[str, dict[int, dict[str, Any]]] = defaultdict(dict)
    for r in kept_rows:
        by_file[r["source_file"]][int(r["row_idx"])] = r

    # Resolve source_file to actual path under staged_dir
    file_lookup: dict[str, Path] = {}
    for p in staged_dir.rglob("*.parquet"):
        file_lookup[p.name] = p
        file_lookup[f"{p.parent.name}/{p.name}"] = p

    def _decode_one(item: tuple[dict[str, Any], Any, int | None]):
        r, audio_val, sr_hint = item
        samples, sr, _ = decode_audio_field(audio_val, sample_rate_hint=sr_hint)
        w24 = resample_to_24k_mono(samples, sr)
        return r, w24, make_voice_prefix(w24, r["clip_id"])

    with ThreadPoolExecutor(max_workers=decode_workers) as pool:
        for sf_key in sorted(by_file.keys()):
            pq_path = file_lookup[sf_key]
            want_map = by_file[sf_key]
            pf = pq.ParquetFile(pq_path)
            avail = set(pf.schema_arrow.names)
            sr_col = (
                "samplerate"
                if "samplerate" in avail
                else ("sample_rate" if "sample_rate" in avail else None)
            )
            read_cols = ["audio"] + ([sr_col] if sr_col else [])

            row_i = 0
            pending: list[tuple[dict[str, Any], Any, int | None]] = []
            for rb in pf.iter_batches(batch_size=128, columns=read_cols):
                audio_col = rb.column(0)
                sr_arr = rb.column(1) if sr_col else None
                for j in range(len(audio_col)):
                    r = want_map.get(row_i)
                    if r is not None:
                        cell = audio_col[j]
                        if spec.kind == "mana_fa" and hasattr(cell, "values") and cell.values is not None:
                            aval: Any = cell.values.to_numpy(zero_copy_only=False)
                        else:
                            aval = cell.as_py()
                        sr_hint = (
                            int(round(float(sr_arr[j].as_py())))
                            if sr_arr is not None and sr_arr[j].as_py()
                            else int(r["sr"])
                        )
                        pending.append((r, aval, sr_hint))
                        if len(pending) >= batch_size:
                            res = list(pool.map(_decode_one, pending))
                            yield (
                                [x[0] for x in res],
                                [x[1] for x in res],
                                [x[2] for x in res],
                            )
                            pending = []
                    row_i += 1
            if pending:
                res = list(pool.map(_decode_one, pending))
                yield (
                    [x[0] for x in res],
                    [x[1] for x in res],
                    [x[2] for x in res],
                )


def encode_one_dataset(
    mimi,
    spec: DatasetSpec,
    shard_idx: int,
    root: Path,
    out_dir: Path,
    *,
    min_dur_s: float = 1.5,
    max_dur_s: float = 30.0,
    decode_workers: int = 8,
) -> dict[str, Any]:
    t0 = time.perf_counter()
    shard_path = out_dir / f"shard-v52-{shard_idx:03d}.safetensors"
    meta_path = out_dir / f"meta-{spec.key}.jsonl"
    receipt_path = out_dir / f"receipt-{spec.key}.json"

    manifest_path = root / "manifests" / f"{spec.key}.jsonl"
    all_rows = [
        json.loads(line)
        for line in manifest_path.open("r", encoding="utf-8")
        if line.strip()
    ]
    kept_rows = [
        r for r in all_rows if min_dur_s <= float(r["duration_s"]) <= max_dur_s
    ]
    dropped_short = sum(1 for r in all_rows if float(r["duration_s"]) < min_dur_s)
    dropped_long = sum(1 for r in all_rows if float(r["duration_s"]) > max_dur_s)

    if receipt_path.exists() and shard_path.exists() and meta_path.exists():
        rec = json.loads(receipt_path.read_text(encoding="utf-8"))
        if (
            rec.get("codec_hash") == EXPECTED_CODEC
            and rec.get("encoded_clips") == len(kept_rows)
            and rec.get("min_dur_s") == min_dur_s
        ):
            print(
                f"[mimi] RESUMED {spec.key}: {rec['encoded_clips']:,} clips ({rec['encoded_hours']:.2f} h)",
                flush=True,
            )
            return rec

    print(
        f"[mimi] START {spec.key} (shard {shard_idx:03d}): manifest={len(all_rows):,} "
        f"kept(>={min_dur_s}s)={len(kept_rows):,} dropped_short={dropped_short:,}",
        flush=True,
    )

    lat_f16_chunks: list[np.ndarray] = []
    voi_f16_chunks: list[np.ndarray] = []
    lat_lens: list[int] = []
    voi_lens: list[int] = []
    sum_rows: list[np.ndarray] = []
    sumsq_rows: list[np.ndarray] = []
    ordered_meta: list[dict[str, Any]] = []
    max_equiv_err = 0.0
    checked_equiv = False

    encoded_n = 0
    for b_rows, b_waves, b_prompts in _iter_dataset_audio_batches(
        spec, kept_rows, root, batch_size=512, decode_workers=decode_workers
    ):
        lat_list = encode_many(mimi, b_waves)
        voi_list = encode_many(mimi, b_prompts)
        if not checked_equiv:
            e1 = check_equivalence(mimi, b_waves, lat_list)
            e2 = check_equivalence(mimi, b_prompts, voi_list)
            max_equiv_err = max(e1, e2)
            checked_equiv = True
            print(
                f"[mimi]   {spec.key} equivalence OK (max rel_l2={max_equiv_err:.2e})",
                flush=True,
            )

        for r, z, v, w24 in zip(b_rows, lat_list, voi_list, b_waves, strict=True):
            zf = int(z.shape[0])
            vf = int(v.shape[0])
            assert 0 < zf <= MAX_FRAMES, f"{r['clip_id']} frames={zf} > {MAX_FRAMES}"
            assert 0 < vf <= 63, f"{r['clip_id']} voice_frames={vf}"

            z_sum = z.sum(axis=0, dtype=np.float64).astype(np.float32)
            z_sumsq = (z.astype(np.float64) ** 2).sum(axis=0).astype(np.float32)
            z16 = z.astype(np.float16)
            v16 = v.astype(np.float16)
            if not (
                np.isfinite(z16).all()
                and np.isfinite(v16).all()
                and np.isfinite(z_sum).all()
                and np.isfinite(z_sumsq).all()
            ):
                raise ValueError(f"Non-finite Mimi output for {r['clip_id']}")

            lat_f16_chunks.append(z16)
            voi_f16_chunks.append(v16)
            lat_lens.append(zf)
            voi_lens.append(vf)
            sum_rows.append(z_sum)
            sumsq_rows.append(z_sumsq)

            dur_24k = float(len(w24)) / float(TARGET_SR)
            ordered_meta.append(
                {
                    "clip_id": r["clip_id"],
                    "dataset": spec.key,
                    "source": SOURCE_NAME_MAP[spec.key],
                    "lang": spec.lang,
                    "speaker_id": None if spec.target_only else r.get("speaker_id"),
                    "target_only": bool(spec.target_only),
                    "text": r["text"],
                    "duration": round(dur_24k, 5),
                    "frames": zf,
                    "voice_frames": vf,
                    "local_idx": encoded_n,
                    "vctk_speaker": r.get("vctk_speaker"),
                    "libri_speaker": r.get("libri_speaker"),
                }
            )
            encoded_n += 1

        if encoded_n % 10000 < 512:
            print(
                f"[mimi]   {spec.key}: {encoded_n:,}/{len(kept_rows):,} ({time.perf_counter()-t0:.1f}s)",
                flush=True,
            )

    assert encoded_n == len(kept_rows), (
        f"{spec.key}: encoded {encoded_n} != expected {len(kept_rows)}"
    )

    lat_cat = np.concatenate(lat_f16_chunks, axis=0)
    voi_cat = np.concatenate(voi_f16_chunks, axis=0)
    lat_off = np.concatenate(([0], np.cumsum(lat_lens, dtype=np.int64)))
    voi_off = np.concatenate(([0], np.cumsum(voi_lens, dtype=np.int64)))
    sum_arr = np.stack(sum_rows, axis=0).astype(np.float32)
    sumsq_arr = np.stack(sumsq_rows, axis=0).astype(np.float32)

    arrays = {
        "latent": lat_cat,
        "latent_offsets": lat_off,
        "voice": voi_cat,
        "voice_offsets": voi_off,
        "sum": sum_arr,
        "sumsq": sumsq_arr,
    }

    tmp = shard_path.with_suffix(".partial")
    save_file(
        arrays,
        str(tmp),
        metadata={
            "codec_hash": EXPECTED_CODEC,
            "dataset": spec.key,
            "source": SOURCE_NAME_MAP[spec.key],
            "lang": spec.lang,
            "precision": "FP32_noTF32_stored_fp16",
        },
    )
    # Readback sanity check
    rb = load_file(str(tmp))
    assert rb["latent"].shape == lat_cat.shape and rb["latent"].dtype == np.float16
    assert rb["voice"].shape == voi_cat.shape and rb["voice"].dtype == np.float16
    assert len(rb["latent_offsets"]) == encoded_n + 1
    assert np.isfinite(rb["latent"]).all() and np.isfinite(rb["voice"]).all()
    tmp.replace(shard_path)

    tmp_meta = meta_path.with_suffix(".partial")
    with tmp_meta.open("w", encoding="utf-8") as fp:
        for m in ordered_meta:
            fp.write(json.dumps(m, ensure_ascii=False) + "\n")
    tmp_meta.replace(meta_path)

    total_frames = int(lat_off[-1])
    total_vframes = int(voi_off[-1])
    total_hours = sum(m["duration"] for m in ordered_meta) / 3600.0
    frame_hours = total_frames / 45000.0
    shard_bytes = shard_path.stat().st_size

    receipt = {
        "key": spec.key,
        "source": SOURCE_NAME_MAP[spec.key],
        "lang": spec.lang,
        "target_only": spec.target_only,
        "shard_idx": shard_idx,
        "shard_path": str(shard_path),
        "meta_path": str(meta_path),
        "shard_bytes": shard_bytes,
        "shard_mb": round(shard_bytes / 1e6, 2),
        "codec_hash": EXPECTED_CODEC,
        "min_dur_s": min_dur_s,
        "manifest_rows": len(all_rows),
        "dropped_lt_min_dur": dropped_short,
        "dropped_gt_max_dur": dropped_long,
        "encoded_clips": encoded_n,
        "encoded_hours": round(total_hours, 4),
        "frame_hours": round(frame_hours, 4),
        "total_frames": total_frames,
        "total_voice_frames": total_vframes,
        "max_equiv_rel_l2": round(max_equiv_err, 6),
        "elapsed_s": round(time.perf_counter() - t0, 2),
    }
    receipt_path.write_text(json.dumps(receipt, indent=2), encoding="utf-8")
    print(
        f"[mimi] DONE {spec.key}: {encoded_n:,} clips, {total_hours:.2f} h ({frame_hours:.2f} frame-h), "
        f"{shard_bytes/1e6:.1f} MB in {receipt['elapsed_s']:.1f}s",
        flush=True,
    )
    return receipt


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--root", type=Path, default=DEFAULT_ROOT)
    ap.add_argument("--out-dir", type=Path, default=None)
    ap.add_argument("--min-dur", type=float, default=1.5)
    ap.add_argument("--max-dur", type=float, default=30.0)
    ap.add_argument("--decode-workers", type=int, default=8)
    ap.add_argument(
        "--pocket-tts-repo",
        type=Path,
        default=Path("external/pocket-tts"),
    )
    args = ap.parse_args()

    out_dir = args.out_dir or (args.root / "mimi_shards")
    out_dir.mkdir(parents=True, exist_ok=True)

    # Ensure pocket-tts repo is on sys.path and cwd resolves rc/assets/mimi.safetensors
    repo = args.pocket_tts_repo.resolve()
    if str(repo) not in sys.path:
        sys.path.append(str(repo))
    os.chdir(repo)

    from training.modules.builders import load_model_config
    from training.scripts.precompute_latents import load_frozen_mimi, mimi_encode_hash

    torch.set_num_threads(4)
    torch.backends.cuda.matmul.allow_tf32 = False
    torch.backends.cudnn.allow_tf32 = False

    mimi = load_frozen_mimi(load_model_config("rc/assets/english-scratch.yaml", {})).cuda()
    codec_hash = mimi_encode_hash(mimi)
    assert codec_hash == EXPECTED_CODEC, f"Mimi codec hash mismatch: {codec_hash} != {EXPECTED_CODEC}"
    print(f"[mimi] Loaded frozen Mimi on {torch.cuda.get_device_name(0)}, codec_hash={codec_hash}", flush=True)

    t_all = time.perf_counter()
    receipts = []
    for idx, key in enumerate(DATASET_ORDER):
        receipts.append(
            encode_one_dataset(
                mimi,
                DATASETS[key],
                idx,
                args.root,
                out_dir,
                min_dur_s=args.min_dur,
                max_dur_s=args.max_dur,
                decode_workers=args.decode_workers,
            )
        )

    summary = {
        "codec_hash": EXPECTED_CODEC,
        "min_dur_s": args.min_dur,
        "total_manifest_rows": sum(r["manifest_rows"] for r in receipts),
        "total_dropped_lt_min_dur": sum(r["dropped_lt_min_dur"] for r in receipts),
        "total_encoded_clips": sum(r["encoded_clips"] for r in receipts),
        "total_encoded_hours": round(sum(r["encoded_hours"] for r in receipts), 4),
        "total_frame_hours": round(sum(r["frame_hours"] for r in receipts), 4),
        "total_shard_bytes": sum(r["shard_bytes"] for r in receipts),
        "total_shard_gb": round(sum(r["shard_bytes"] for r in receipts) / 1e9, 3),
        "total_elapsed_s": round(time.perf_counter() - t_all, 2),
        "job_id": os.getenv("SLURM_JOB_ID", ""),
        "gpu": torch.cuda.get_device_name(0),
        "datasets": receipts,
    }
    (out_dir / "encode_summary.json").write_text(
        json.dumps(summary, indent=2), encoding="utf-8"
    )
    print(
        f"[mimi] ALL DONE: {summary['total_encoded_clips']:,} clips, "
        f"{summary['total_encoded_hours']:.2f} h, {summary['total_shard_gb']:.3f} GB "
        f"in {summary['total_elapsed_s']:.1f}s",
        flush=True,
    )


if __name__ == "__main__":
    main()
