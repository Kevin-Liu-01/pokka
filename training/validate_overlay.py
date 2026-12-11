"""End-to-end validation for Pokka v5 V5_ROOT token overlay + Cache + Sampler + Dropout."""

from __future__ import annotations

import argparse
import json
import time
from pathlib import Path

import numpy as np

from pokka.constants import LANGUAGES, V5_ROOT, V5_VOCAB_SIZE, VARIETIES, VARIETY_TO_IDX
from pokka.data.cache import Cache, Sampler


def main() -> None:
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--v5-root", type=Path, default=V5_ROOT)
    p.add_argument("--load-workers", type=int, default=16)
    p.add_argument("--compute-moments", action="store_true")
    args = p.parse_args()

    root = args.v5_root.resolve()
    assert (root / "CATALOG_COMPLETE").is_file(), "Missing CATALOG_COMPLETE"
    cat = json.loads((root / "catalog.json").read_text())
    assert cat["frontend"]["vocab_size"] == V5_VOCAB_SIZE
    assert cat["languages"] == LANGUAGES
    assert cat["varieties"] == VARIETIES
    print(
        f"CATALOG_OK: clips={cat['total_clips']:,} shards={len(cat['shards']):,} "
        f"vocab={cat['frontend']['vocab_size']} zh_backend={cat['frontend']['zh_training_backend']}",
        flush=True,
    )

    t0 = time.perf_counter()
    c = Cache(
        root,
        load_workers=args.load_workers,
        rank=0,
        use_mmap=True,
        prewarm_page_cache=False,
        temp_alpha=0.6,
    )
    print(
        f"CACHE_LOADED_OK in {time.perf_counter() - t0:.1f}s (mmap={c.use_mmap}, shards={len(c.shards):,})",
        flush=True,
    )

    # Verify token ID bounds across all tables (must be in [0, 12160)).
    max_tok = int(c.tokens["tokens"][:].max())
    min_tok = int(c.tokens["tokens"][:].min())
    assert 0 <= min_tok and max_tok < V5_VOCAB_SIZE, f"Token out of range: [{min_tok}, {max_tok}]"
    print(f"TOKEN_BOUNDS_OK: min={min_tok} max={max_tok} (< {V5_VOCAB_SIZE})", flush=True)

    # Verify Sampler batch preparation + audio latent loading from V4_ROOT shards.
    s = Sampler(c, seed=470, split=0, rank=0, text_dropout=0.20, voice_dropout=0.10)
    batch = s.prepare(n=32, frame_budget=65536, pin=False)
    print(
        f"SAMPLER_OK: examples={batch['examples']} frames={batch['frames']} "
        f"text_tokens={batch['text_tokens']} sub_batches={len(batch['batches'])}",
        flush=True,
    )
    # Verify finite audio latents & voice prompts
    for z, mask, texts, v, vlens in batch["batches"]:
        assert np.isfinite(z.numpy()).all()
        assert np.isfinite(v.numpy()).all()
        for t in texts:
            if len(t):
                assert int(t.min()) >= 0 and int(t.max()) < V5_VOCAB_SIZE

    # Verify EN, FR, RU word+sentence dropout and AR-MSA vocalized/stripped dropout
    rng = np.random.default_rng(123)
    for lang_name in ("en", "fr", "ru"):
        li = LANGUAGES.index(lang_name)
        idxs = np.flatnonzero((c.a["language"] == li) & (c.a["split"] == 0))[:20]
        diffs = 0
        for idx in idxs:
            base = c.text(int(idx), rng=None)
            for _ in range(5):
                drop = c.text(int(idx), rng=rng)
                if not np.array_equal(base, drop):
                    diffs += 1
        print(f"DROPOUT_CHECK {lang_name}: {diffs}/100 draws differed from base", flush=True)
        assert diffs >= 15, f"Expected dropout variation for {lang_name}, got {diffs}"

    # Verify AR-MSA vocalized vs stripped dropout (80/20)
    ar_li = LANGUAGES.index("ar")
    msa_var = VARIETY_TO_IDX["ar-MSA"]
    msa_idxs = np.flatnonzero(
        (c.a["language"] == ar_li)
        & (c.a["variety"] == msa_var)
        & (c.a["split"] == 0)
        & (c.a["ar_vocalized_idx"] >= 0)
    )
    assert len(msa_idxs) > 30000, f"Expected >30k vocalized ar-MSA train clips, got {len(msa_idxs)}"
    ar_diffs = 0
    for idx in msa_idxs[:100]:
        base = c.text(int(idx), rng=None)
        drop = c.text(int(idx), rng=rng)
        if not np.array_equal(base, drop):
            ar_diffs += 1
    print(
        f"AR_MSA_CHECK: vocalized_train={len(msa_idxs):,} stripped_or_var_dropped={ar_diffs}/100",
        flush=True,
    )
    assert ar_diffs >= 10

    # Verify all 10 varieties present with expected counts
    for v in VARIETIES:
        cnt = int((c.a["variety"] == VARIETY_TO_IDX[v]).sum())
        print(f"VARIETY_COUNT {v:6s}: {cnt:,}", flush=True)
        assert cnt > 0, f"Missing clips for variety {v}"

    if args.compute_moments:
        m0 = time.perf_counter()
        mean, std = c.moments()
        print(
            f"MOMENTS_OK: mean[0]={mean[0]:.4f} std[0]={std[0]:.4f} in {time.perf_counter() - m0:.1f}s",
            flush=True,
        )

    print("V5_OVERLAY_VALIDATION_PASSED", flush=True)


if __name__ == "__main__":
    main()
