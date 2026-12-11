"""Unit test for read-only V5 fp16 dataset consolidation & drop-in Cache/Sampler compatibility."""

from __future__ import annotations

import json
import subprocess
import sys
from pathlib import Path

import numpy as np
from safetensors.numpy import save_file

from pokka.constants import LANGUAGES, VARIETIES
from pokka.data.consolidate import consolidate_dataset


def _make_synthetic_v5_root(root: Path, n_old_shards: int = 8) -> None:
    root.mkdir(parents=True, exist_ok=True)
    shard_dir = root / "old_shards"
    shard_dir.mkdir(parents=True, exist_ok=True)

    rng = np.random.default_rng(123)
    n_langs = len(LANGUAGES)
    # 2 clips per language (1 train, 1 val) -> 50 clips across 8 old shards
    n_clips = n_langs * 2

    shards_meta = []
    shard_col = np.zeros(n_clips, dtype=np.int32)
    local_col = np.zeros(n_clips, dtype=np.int32)
    frames_col = np.zeros(n_clips, dtype=np.int32)
    vframes_col = np.zeros(n_clips, dtype=np.int32)
    lang_col = np.repeat(np.arange(n_langs, dtype=np.int32), 2)
    split_col = np.tile(np.array([0, 1], dtype=np.int8), n_langs)

    # Distribute clips across old shards (plus add an extra unindexed clip per shard to test pruning!)
    buckets = np.array_split(np.arange(n_clips), n_old_shards)
    for si, cids in enumerate(buckets):
        lats, vois, sums, sumsqs = [], [], [], []
        l_off = [0]
        v_off = [0]
        for li, ci in enumerate(cids):
            f_len = int(rng.integers(20, 45))
            v_len = int(rng.integers(15, 35))
            lat = (rng.standard_normal((f_len, 32)) * 1.2).astype(np.float32)
            voi = (rng.standard_normal((v_len, 32)) * 1.1).astype(np.float32)
            lats.append(lat)
            vois.append(voi)
            l_off.append(l_off[-1] + f_len)
            v_off.append(v_off[-1] + v_len)
            sums.append(lat.astype(np.float64).sum(axis=0))
            sumsqs.append((lat.astype(np.float64) ** 2).sum(axis=0))
            shard_col[ci] = si
            local_col[ci] = li
            frames_col[ci] = f_len
            vframes_col[ci] = v_len
        # Extra unindexed junk clip at the end of every old shard
        junk = rng.standard_normal((12, 32)).astype(np.float32)
        lats.append(junk)
        vois.append(junk[:8])
        l_off.append(l_off[-1] + 12)
        v_off.append(v_off[-1] + 8)
        sums.append(junk.astype(np.float64).sum(axis=0))
        sumsqs.append((junk.astype(np.float64) ** 2).sum(axis=0))

        sp = shard_dir / f"old-{si:03d}.safetensors"
        save_file(
            {
                "latent": np.concatenate(lats, axis=0),
                "latent_offsets": np.array(l_off, dtype=np.int64),
                "voice": np.concatenate(vois, axis=0),
                "voice_offsets": np.array(v_off, dtype=np.int64),
                "sum": np.stack(sums, axis=0),
                "sumsq": np.stack(sumsqs, axis=0),
                "tokens": np.arange(50, dtype=np.int32),  # legacy dead tensor
                "token_offsets": np.arange(len(l_off), dtype=np.int64),
            },
            str(sp),
        )
        shards_meta.append({"path": str(sp)})

    # Minimal v5_tokens.safetensors
    tok_parts = [rng.integers(10, 500, size=6, dtype=np.int32) for _ in range(n_clips)]
    tok_off = np.zeros(n_clips + 1, dtype=np.int64)
    tok_off[1:] = np.cumsum([len(t) for t in tok_parts])
    save_file(
        {"tokens": np.concatenate(tok_parts), "offsets": tok_off},
        str(root / "v5_tokens.safetensors"),
    )

    np.savez(
        root / "index.npz",
        shard=shard_col,
        local_idx=local_col,
        frames=frames_col,
        voice_frames=vframes_col,
        language=lang_col,
        split=split_col,
        source=np.zeros(n_clips, dtype=np.int32),
        voice_key=np.arange(1, n_clips + 1, dtype=np.int64),
        origin=np.arange(n_clips, dtype=np.int64),
        start=np.zeros(n_clips, dtype=np.int32),
        token_idx=np.arange(n_clips, dtype=np.int32),
        token_length=np.full(n_clips, 6, dtype=np.int32),
        variety=np.zeros(n_clips, dtype=np.int32),
        ar_vocalized_idx=np.full(n_clips, -1, dtype=np.int32),
        en_span_idx=np.full(n_clips, -1, dtype=np.int32),
        fr_span_idx=np.full(n_clips, -1, dtype=np.int32),
        ru_span_idx=np.full(n_clips, -1, dtype=np.int32),
    )

    catalog = {
        "languages": LANGUAGES,
        "sources": ["synthetic"],
        "shards": shards_meta,
        "frontend": {
            "lang_token_ids": {l: 11900 + i for i, l in enumerate(LANGUAGES)},
            "variety_token_ids": {v: 11950 + i for i, v in enumerate(VARIETIES)},
            "tokenizer_path": "pokka/frontend/tokenizer-v5.json",
        },
    }
    (root / "catalog.json").write_text(json.dumps(catalog, indent=2))


def test_consolidate_dataset_end_to_end_and_relocate(tmp_path: Path):
    src = tmp_path / "src_v5"
    out = tmp_path / "out_v5"
    _make_synthetic_v5_root(src, n_old_shards=8)

    summary = consolidate_dataset(
        src, out, num_shards=3, workers=2, verify_samples=50, run_cache_smoke=True
    )
    assert summary["clips"] == len(LANGUAGES) * 2
    assert summary["new_shards"] == 3
    assert summary["max_lat_fp16_err"] < 5e-3
    assert (out / "CATALOG_COMPLETE").exists()
    assert (out / "relocate.py").exists()

    # Check dead legacy `tokens` dropped and latent/voice are fp16
    import safetensors

    with safetensors.safe_open(str(out / "audio_shards/shard-000.safetensors"), framework="numpy") as f:
        keys = set(f.keys())
        assert "tokens" not in keys and "token_offsets" not in keys
        assert f.get_tensor("latent").dtype == np.float16
        assert f.get_tensor("voice").dtype == np.float16
        assert f.get_tensor("sum").dtype == np.float32

    # Move directory and test relocate.py!
    moved = tmp_path / "moved_v5"
    out.rename(moved)
    subprocess.run([sys.executable, str(moved / "relocate.py")], check=True)
    cat = json.loads((moved / "catalog.json").read_text())
    assert all(s["path"].startswith(str(moved)) for s in cat["shards"])

    from pokka.data.cache import Cache

    c_moved = Cache(moved, load_workers=1, use_mmap=True, prewarm_page_cache=False)
    assert len(c_moved.shards) == 3
