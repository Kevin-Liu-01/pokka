"""Read-only consolidation of V5_ROOT + 27,900 scattered fp32 Mimi shards into ~100 fp16 shards.

Produces a single self-contained, directly trainable dataset directory (e.g. ~/pokka-dataset-v5):
  - `audio_shards/shard-000.safetensors` .. `shard-099.safetensors` (~1.1 GB each, fp16 latents/voice,
    fp32 sum/sumsq, dead legacy v1-v3 tokens dropped -> ~112 GB total vs ~235 GB original)
  - Full V5 text overlay copied verbatim (4.22 GB)
  - Updated `index.npz` + `catalog.json` (with both absolute `path` and portable `rel_path`)
  - `relocate.py` helper to rewrite paths if moved to another cluster/directory
  - Exhaustive clip-count/frame-length audit + random-clip numerical parity check + `Cache`/`Sampler` smoke test
"""

from __future__ import annotations

import argparse
import json
import os
import shutil
import time
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import numpy as np
from safetensors.numpy import load_file, save_file

from pokka.constants import V5_ROOT
from pokka.data.shards import atomic_json

OVERLAY_FILES_TO_COPY = (
    "v5_tokens.safetensors",
    "v5_en_raw_tokens.safetensors",
    "v5_fr_raw_tokens.safetensors",
    "v5_ru_unstressed_tokens.safetensors",
    "ar_stripped_tokens.safetensors",
    "ar_vocalized.jsonl",
    "ar_msa_catt.json",
    "en-accent-preds.json",
    "en-accent-report.json",
    "en-voice-raw-scores.json",
)

RELOCATE_SCRIPT = '''#!/usr/bin/env python3
"""Rewrite absolute shard paths in catalog.json to match this directory's current location."""
import json
from pathlib import Path

root = Path(__file__).resolve().parent
cat_path = root / "catalog.json"
cat = json.loads(cat_path.read_text())
for s in cat["shards"]:
    rel = s.get("rel_path") or f"audio_shards/{Path(s['path']).name}"
    s["rel_path"] = rel
    s["path"] = str(root / rel)
cat_path.write_text(json.dumps(cat, indent=2))
print(f"Updated {len(cat['shards'])} shard paths in {cat_path} -> {root}")
'''


def _read_old_shard_subset(
    shard_path: str,
    clip_ids: np.ndarray,
    local_indices: np.ndarray,
    exp_frames: np.ndarray,
    exp_vframes: np.ndarray,
) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    """Read only the indexed clips from one old fp32 shard and cast to fp16 latents + fp32 moments."""
    d = load_file(shard_path)
    lat = d["latent"]
    lat_off = d["latent_offsets"]
    voi = d["voice"]
    voi_off = d["voice_offsets"]
    s_sum = d["sum"]
    s_sumsq = d["sumsq"]

    n = len(local_indices)
    lat_parts = []
    voi_parts = []
    lat_lens = np.empty(n, dtype=np.int64)
    voi_lens = np.empty(n, dtype=np.int64)

    for k in range(n):
        j = int(local_indices[k])
        l0, l1 = int(lat_off[j]), int(lat_off[j + 1])
        v0, v1 = int(voi_off[j]), int(voi_off[j + 1])
        ll = l1 - l0
        vl = v1 - v0
        if ll != int(exp_frames[k]) or vl != int(exp_vframes[k]):
            raise ValueError(
                f"Length mismatch in {shard_path} clip={int(clip_ids[k])} local={j}: "
                f"lat={ll} vs {int(exp_frames[k])}, voi={vl} vs {int(exp_vframes[k])}"
            )
        lat_parts.append(lat[l0:l1])
        voi_parts.append(voi[v0:v1])
        lat_lens[k] = ll
        voi_lens[k] = vl

    lat_cat = np.concatenate(lat_parts, axis=0) if lat_parts else np.empty((0, 32), dtype=np.float32)
    voi_cat = np.concatenate(voi_parts, axis=0) if voi_parts else np.empty((0, 32), dtype=np.float32)

    lat_f16 = lat_cat.astype(np.float16)
    voi_f16 = voi_cat.astype(np.float16)
    if not np.isfinite(lat_f16).all() or not np.isfinite(voi_f16).all():
        raise ValueError(f"Non-finite fp16 conversion in {shard_path}")

    sum_sub = s_sum[local_indices].astype(np.float32)
    sumsq_sub = s_sumsq[local_indices].astype(np.float32)
    if not np.isfinite(sum_sub).all() or not np.isfinite(sumsq_sub).all():
        raise ValueError(f"Non-finite sum/sumsq conversion in {shard_path}")

    return lat_f16, lat_lens, voi_f16, voi_lens, sum_sub, sumsq_sub


def consolidate_dataset(
    src_root: Path,
    out_root: Path,
    *,
    num_shards: int = 100,
    workers: int = 8,
    verify_samples: int = 200,
    run_cache_smoke: bool = True,
) -> dict:
    t0 = time.perf_counter()
    src_root = Path(src_root)
    out_root = Path(out_root)
    audio_dir = out_root / "audio_shards"
    audio_dir.mkdir(parents=True, exist_ok=True)

    meta = json.loads((src_root / "catalog.json").read_text())
    old_shards = meta["shards"]
    idx_data = dict(np.load(src_root / "index.npz"))

    n_clips = len(idx_data["frames"])
    old_shard_col = idx_data["shard"].astype(np.int64)
    old_local_col = idx_data["local_idx"].astype(np.int64)
    frames_col = idx_data["frames"].astype(np.int64)
    vframes_col = idx_data["voice_frames"].astype(np.int64)

    # Group all indexed clips by old shard index (preserving deterministic order)
    order = np.argsort(old_shard_col, kind="stable")
    sorted_shards = old_shard_col[order]
    uniq_shards, starts = np.unique(sorted_shards, return_index=True)
    shard_clip_groups = np.split(order, starts[1:])

    # Compute payload weight per old shard so the `num_shards` output buckets are evenly balanced (~1.1 GB each)
    shard_payload = np.array(
        [int(frames_col[g].sum() + vframes_col[g].sum()) for g in shard_clip_groups],
        dtype=np.int64,
    )
    cum_payload = np.cumsum(shard_payload)
    total_payload = int(cum_payload[-1])
    actual_num_shards = min(num_shards, len(uniq_shards))
    targets = np.linspace(0, total_payload, actual_num_shards + 1)[1:-1]
    split_pts = np.unique(np.searchsorted(cum_payload, targets, side="right"))
    split_pts = split_pts[(split_pts > 0) & (split_pts < len(uniq_shards))]
    buckets = np.split(np.arange(len(uniq_shards)), split_pts)
    actual_num_shards = len(buckets)

    print(
        f"CONSOLIDATE_PLAN clips={n_clips:,} active_old_shards={len(uniq_shards):,}/{len(old_shards):,} "
        f"-> new_shards={actual_num_shards} workers={workers} out={out_root}",
        flush=True,
    )

    new_shard_col = np.empty(n_clips, dtype=np.int32)
    new_local_col = np.empty(n_clips, dtype=np.int32)
    new_shards_meta: list[dict] = []
    total_audio_bytes = 0

    with ThreadPoolExecutor(max_workers=workers) as pool:
        for s_out, bucket_pos in enumerate(buckets):
            rel_path = f"audio_shards/shard-{s_out:03d}.safetensors"
            out_path = out_root / rel_path

            bucket_clip_ids = np.concatenate([shard_clip_groups[p] for p in bucket_pos])
            exp_n = len(bucket_clip_ids)
            exp_f = int(frames_col[bucket_clip_ids].sum())
            exp_vf = int(vframes_col[bucket_clip_ids].sum())

            new_shard_col[bucket_clip_ids] = s_out
            new_local_col[bucket_clip_ids] = np.arange(exp_n, dtype=np.int32)

            # Resumability: skip rewriting if shard already exists with exact expected shape
            skip = False
            if out_path.exists():
                try:
                    import safetensors

                    with safetensors.safe_open(str(out_path), framework="numpy") as f:
                        ls = f.get_slice("latent").get_shape()
                        vs = f.get_slice("voice").get_shape()
                        os_ = f.get_slice("latent_offsets").get_shape()
                    if ls == [exp_f, 32] and vs == [exp_vf, 32] and os_ == [exp_n + 1]:
                        skip = True
                except Exception:
                    skip = False

            if not skip:
                t_s = time.perf_counter()
                futures = []
                for p in bucket_pos:
                    old_si = int(uniq_shards[p])
                    cids = shard_clip_groups[p]
                    futures.append(
                        pool.submit(
                            _read_old_shard_subset,
                            old_shards[old_si]["path"],
                            cids,
                            old_local_col[cids],
                            frames_col[cids],
                            vframes_col[cids],
                        )
                    )

                lat_list, lat_lens_list = [], []
                voi_list, voi_lens_list = [], []
                sum_list, sumsq_list = [], []
                for fut in futures:
                    lf, ll, vf, vl, sm, sm2 = fut.result()
                    lat_list.append(lf)
                    lat_lens_list.append(ll)
                    voi_list.append(vf)
                    voi_lens_list.append(vl)
                    sum_list.append(sm)
                    sumsq_list.append(sm2)

                lat_all = np.concatenate(lat_list, axis=0)
                voi_all = np.concatenate(voi_list, axis=0)
                lat_lens_all = np.concatenate(lat_lens_list, axis=0)
                voi_lens_all = np.concatenate(voi_lens_list, axis=0)
                lat_off = np.empty(exp_n + 1, dtype=np.int64)
                lat_off[0] = 0
                np.cumsum(lat_lens_all, out=lat_off[1:])
                voi_off = np.empty(exp_n + 1, dtype=np.int64)
                voi_off[0] = 0
                np.cumsum(voi_lens_all, out=voi_off[1:])
                sum_all = np.concatenate(sum_list, axis=0)
                sumsq_all = np.concatenate(sumsq_list, axis=0)

                assert lat_all.shape == (exp_f, 32) and lat_off[-1] == exp_f
                assert voi_all.shape == (exp_vf, 32) and voi_off[-1] == exp_vf
                assert sum_all.shape == (exp_n, 32) and sumsq_all.shape == (exp_n, 32)

                tmp_path = out_path.with_suffix(".partial")
                save_file(
                    {
                        "latent": np.ascontiguousarray(lat_all),
                        "latent_offsets": lat_off,
                        "voice": np.ascontiguousarray(voi_all),
                        "voice_offsets": voi_off,
                        "sum": np.ascontiguousarray(sum_all),
                        "sumsq": np.ascontiguousarray(sumsq_all),
                    },
                    str(tmp_path),
                )
                os.replace(tmp_path, out_path)
                dt_s = time.perf_counter() - t_s
            else:
                dt_s = 0.0

            sz = out_path.stat().st_size
            total_audio_bytes += sz
            new_shards_meta.append(
                {
                    "path": str(out_path.resolve()),
                    "rel_path": rel_path,
                    "clips": exp_n,
                    "frames": exp_f,
                    "voice_frames": exp_vf,
                    "bytes": sz,
                }
            )
            if (s_out + 1) % 5 == 0 or s_out == 0 or s_out == actual_num_shards - 1:
                elapsed = time.perf_counter() - t0
                print(
                    f"SHARD {s_out+1:3d}/{actual_num_shards} "
                    f"clips={exp_n:,} size={sz/(1024**3):.2f}GiB "
                    f"({'skipped' if skip else f'{dt_s:.1f}s'}) "
                    f"total={total_audio_bytes/(1024**3):.2f}GiB elapsed={elapsed:.0f}s",
                    flush=True,
                )

    # Copy V5 overlay files verbatim
    overlay_bytes = 0
    for fname in OVERLAY_FILES_TO_COPY:
        src_f = src_root / fname
        if src_f.exists():
            dst_f = out_root / fname
            if not dst_f.exists() or dst_f.stat().st_size != src_f.stat().st_size:
                tmp_f = dst_f.with_suffix(dst_f.suffix + ".partial")
                shutil.copy2(src_f, tmp_f)
                os.replace(tmp_f, dst_f)
            overlay_bytes += dst_f.stat().st_size

    # Write updated index.npz (exact same arrays except shard & local_idx remapped to the 100 new shards)
    idx_out = dict(idx_data)
    idx_out["shard"] = new_shard_col
    idx_out["local_idx"] = new_local_col
    idx_tmp = out_root / "index.partial.npz"
    np.savez(idx_tmp, **idx_out)
    os.replace(idx_tmp, out_root / "index.npz")
    overlay_bytes += (out_root / "index.npz").stat().st_size

    # Write updated catalog.json
    new_meta = dict(meta)
    new_meta["shards"] = new_shards_meta
    new_meta["consolidated_fp16"] = True
    new_meta["consolidated_from"] = str(src_root)
    atomic_json(out_root / "catalog.json", new_meta)
    overlay_bytes += (out_root / "catalog.json").stat().st_size

    # Write relocate.py helper
    relocate_path = out_root / "relocate.py"
    relocate_path.write_text(RELOCATE_SCRIPT)
    os.chmod(relocate_path, 0o755)

    # Verification: random-clip numerical parity against source shards!
    rng = np.random.default_rng(42)
    sample_ids = rng.choice(n_clips, size=min(verify_samples, n_clips), replace=False)
    max_lat_err = 0.0
    max_voi_err = 0.0
    from pokka.data.shards import MmapShard

    new_mm = {}
    old_mm = {}
    try:
        for cid in sample_ids:
            ci = int(cid)
            osi = int(old_shard_col[ci])
            oli = int(old_local_col[ci])
            nsi = int(new_shard_col[ci])
            nli = int(new_local_col[ci])
            if osi not in old_mm:
                old_mm[osi] = MmapShard(old_shards[osi]["path"])
            if nsi not in new_mm:
                new_mm[nsi] = MmapShard(new_shards_meta[nsi]["path"])
            om = old_mm[osi]
            nm = new_mm[nsi]
            ol = np.array(om["latent"][om["latent_offsets"][oli] : om["latent_offsets"][oli + 1]])
            nl = np.array(
                nm["latent"][nm["latent_offsets"][nli] : nm["latent_offsets"][nli + 1]],
                dtype=np.float32,
            )
            ov = np.array(om["voice"][om["voice_offsets"][oli] : om["voice_offsets"][oli + 1]])
            nv = np.array(
                nm["voice"][nm["voice_offsets"][nli] : nm["voice_offsets"][nli + 1]],
                dtype=np.float32,
            )
            assert ol.shape == nl.shape and ov.shape == nv.shape
            max_lat_err = max(max_lat_err, float(np.abs(ol - nl).max()))
            if ov.size:
                max_voi_err = max(max_voi_err, float(np.abs(ov - nv).max()))
    finally:
        for m in old_mm.values():
            m.close()
        for m in new_mm.values():
            m.close()

    assert max_lat_err < 2e-2 and max_voi_err < 2e-2, (max_lat_err, max_voi_err)
    print(
        f"PARITY_VERIFIED samples={len(sample_ids)} max_lat_err={max_lat_err:.5f} max_voi_err={max_voi_err:.5f}",
        flush=True,
    )

    moments_max_err = None
    if run_cache_smoke:
        from pokka.data.cache import Cache, Sampler

        cache = Cache(out_root, load_workers=min(4, workers), use_mmap=True, prewarm_page_cache=False)
        mean, std = cache.moments()
        assert np.isfinite(mean).all() and np.isfinite(std).all()
        # Compare against existing moments file from src_root if present
        old_mom_files = sorted(src_root.glob("moments-*.npz"))
        if old_mom_files:
            with np.load(old_mom_files[0]) as om:
                moments_max_err = float(
                    max(np.abs(mean - om["mean"]).max(), np.abs(std - om["std"]).max())
                )
        sampler = Sampler(cache, seed=470, split=0)
        for _ in range(4):
            plan = sampler.prepare(16, 32768, pin=False)
            for z, mask, texts, voice, counts in plan["batches"]:
                assert z.dtype.is_floating_point and np.isfinite(z.numpy()).all()
                assert voice.dtype.is_floating_point and np.isfinite(voice.numpy()).all()
                assert mask.any() and len(texts) == len(counts)
        print(
            f"CACHE_SMOKE_OK shards={len(cache.shards)} moments_max_err={moments_max_err}",
            flush=True,
        )

    summary = {
        "src_root": str(src_root),
        "out_root": str(out_root),
        "clips": n_clips,
        "old_shards": len(old_shards),
        "new_shards": actual_num_shards,
        "audio_gib": round(total_audio_bytes / (1024**3), 2),
        "overlay_gib": round(overlay_bytes / (1024**3), 2),
        "total_gib": round((total_audio_bytes + overlay_bytes) / (1024**3), 2),
        "max_lat_fp16_err": round(max_lat_err, 6),
        "max_voi_fp16_err": round(max_voi_err, 6),
        "moments_max_err": round(moments_max_err, 6) if moments_max_err is not None else None,
        "elapsed_seconds": round(time.perf_counter() - t0, 1),
    }
    atomic_json(out_root / "consolidation-summary.json", summary)
    (out_root / "CATALOG_COMPLETE").write_text(json.dumps(summary) + "\n")
    print("CONSOLIDATE_COMPLETE", json.dumps(summary), flush=True)
    return summary


def main():
    p = argparse.ArgumentParser(description="Consolidate V5_ROOT + 27.9k fp32 shards -> 100 fp16 shards")
    p.add_argument("--src-root", default=str(V5_ROOT))
    p.add_argument("--out-root", default=os.environ.get("POKKA_DATASET_ROOT", "data/pokka-dataset-v5"))
    p.add_argument("--num-shards", type=int, default=100)
    p.add_argument("--workers", type=int, default=8)
    p.add_argument("--verify-samples", type=int, default=200)
    p.add_argument("--no-cache-smoke", action="store_true")
    args = p.parse_args()

    consolidate_dataset(
        Path(args.src_root),
        Path(args.out_root),
        num_shards=args.num_shards,
        workers=args.workers,
        verify_samples=args.verify_samples,
        run_cache_smoke=not args.no_cache_smoke,
    )


if __name__ == "__main__":
    main()
