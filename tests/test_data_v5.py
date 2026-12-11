"""Unit tests for v5 data word-span dropout mixer and EN accent speaker aggregation."""

from __future__ import annotations

import numpy as np
import torch

from pokka import constants as C
from pokka.data.accent_classifier import aggregate_en_voice_predictions
from pokka.data.cache import _mix_word_spans
from pokka.data.overlay import _SpanBuilder
from pokka.frontend import PokkaV5Frontend


def test_mix_word_spans_en_fr_ru():
    fe = PokkaV5Frontend(
        tokenizer_path=C.V5_TOKENIZER_PATH,
        pin_path=C.V5_FRONTEND_PIN_PATH,
        assets_dir=C.V5_ASSETS_DIR,
        verify_pin=True,
    )
    for lang, text, var in [
        ("en", "Dr. Smith ate Worcestershire quinoa and hors d'oeuvres in 2026!", "en-US"),
        ("fr", "Bonjour monsieur, les arcades sous l'averse!", None),
        ("ru", "Привет, Москва! Молоко и замок и вода.", None),
    ]:
        phon, raw, spans = fe.encode_with_word_spans(lang, text, variety=var)
        builder = _SpanBuilder()
        row = builder.append(raw, spans)
        table = {
            "tokens": np.asarray(builder.raw_tokens, dtype=np.int32),
            "offsets": np.asarray(builder.raw_offsets, dtype=np.int64),
            "phon_lens": np.asarray(builder.phon_lens, dtype=np.uint16),
            "raw_lens": np.asarray(builder.raw_lens, dtype=np.uint16),
            "droppable": np.asarray(builder.droppable, dtype=np.uint8),
            "span_offsets": np.asarray(builder.span_offsets, dtype=np.int64),
        }
        phon_arr = np.asarray(phon, dtype=np.int32)
        raw_arr = np.asarray(raw, dtype=np.int32)
        rng = np.random.default_rng(7)

        # 0% dropout -> exact phonetic tokens
        assert np.array_equal(_mix_word_spans(phon_arr, table, row, 0.0, 0.0, rng), phon_arr)
        # 100% sentence dropout -> exact raw tokens
        assert np.array_equal(_mix_word_spans(phon_arr, table, row, 0.0, 1.0, rng), raw_arr)
        # 100% word dropout -> every droppable word replaced with raw tokens -> exact raw tokens
        assert np.array_equal(_mix_word_spans(phon_arr, table, row, 1.0, 0.0, rng), raw_arr)
        # 50% word dropout over 20 draws produces partial mixes
        saw_mixed = False
        for _ in range(20):
            mixed = _mix_word_spans(phon_arr, table, row, 0.5, 0.0, rng)
            if not np.array_equal(mixed, phon_arr) and not np.array_equal(mixed, raw_arr):
                saw_mixed = True
                break
        assert saw_mixed, f"Expected partial word dropout mix for {lang}"


def test_aggregate_en_voice_predictions():
    id2label = {0: "us", 1: "england", 2: "indian", 3: "australia", 4: "canada"}
    voice_probs = {
        "vk_us": [np.array([0.50, 0.02, 0.01, 0.01, 0.46]) for _ in range(5)],
        "vk_gb": [np.array([0.04, 0.90, 0.02, 0.03, 0.01]) for _ in range(4)],
        "vk_au": [np.array([0.03, 0.05, 0.01, 0.89, 0.02]) for _ in range(3)],
        "vk_in": [np.array([0.02, 0.03, 0.91, 0.02, 0.02]) for _ in range(5)],
        "vk_amb": [
            np.array([0.55, 0.40, 0.01, 0.02, 0.02]),
            np.array([0.45, 0.50, 0.01, 0.02, 0.02]),
        ],
    }
    voice_meta = {
        k: {"source": "hifitts2", "speaker": k, "total_seconds": 3600.0, "total_clips": 100}
        for k in voice_probs
    }
    preds, report = aggregate_en_voice_predictions(voice_probs, voice_meta, id2label)
    assert preds["vk_us"]["variety"] == "en-US"
    assert preds["vk_gb"]["variety"] == "en-GB"
    assert preds["vk_au"]["variety"] == "en-AU"
    assert "vk_in" not in preds
    assert "vk_amb" not in preds
    assert report["total_predicted_voices"] == 3


def _build_synthetic_v5_root(tmp_path):
    """Create a tiny valid V5_ROOT with all 25 languages, multi-clip speakers, train & eval splits."""
    import json
    from safetensors.numpy import save_file
    from tokenizers import Tokenizer
    from pokka.data.shards import FRAME_BUCKETS

    tok = Tokenizer.from_file(str(C.V5_TOKENIZER_PATH))
    lang_token_ids = {l: tok.token_to_id(f"<|lang:{l}|>") for l in C.LANGUAGES}
    var_token_ids = {v: tok.token_to_id(f"<|var:{v}|>") for v in C.VARIETIES}

    latents, lat_off = [], [0]
    voices, voice_off = [], [0]
    sums, sumsqs = [], []
    tok_buf, tok_off = [], [0]

    rows = []
    rng = np.random.default_rng(1234)
    # 4 clips per language in train (same speaker vk=100+lang_i, distinct origins) + 2 in val
    for li, lang in enumerate(C.LANGUAGES):
        variety = C.VARIETY_TO_IDX["en-US"] if lang == "en" else 0
        for split in (0, 1):
            n_clips = 4 if split == 0 else 2
            for ci in range(n_clips):
                # Make clip 3 of en train very long (400 frames) to test FRAME_BUCKETS[-1] skip
                f_len = 400 if (lang == "en" and split == 0 and ci == 3) else 40 + 5 * ci
                v_len = 60  # > 25 so voice cropping is exercised
                lat = rng.standard_normal((f_len, 32)).astype(np.float32) + (li * 0.1 + ci * 10.0)
                voi = rng.standard_normal((v_len, 32)).astype(np.float32) + (ci * 5.0)
                body = np.array([100 + li, 200 + ci, 300 + ci], dtype=np.int32)
                latents.append(lat)
                lat_off.append(lat_off[-1] + f_len)
                voices.append(voi)
                voice_off.append(voice_off[-1] + v_len)
                sums.append(lat.sum(0).astype(np.float64))
                sumsqs.append((lat**2).sum(0).astype(np.float64))
                tok_buf.append(body)
                tok_off.append(tok_off[-1] + len(body))
                rows.append(
                    {
                        "language": li,
                        "variety": variety,
                        "split": split,
                        "voice_key": 100 + li,
                        "frames": f_len,
                        "voice_frames": v_len,
                        "token_length": len(body) + (2 if variety else 1),
                        "duration": f_len / 12.5,
                        "origin": li * 100 + split * 10 + ci,
                        "start": 0.0,
                    }
                )

    shard_path = tmp_path / "shard_000.safetensors"
    save_file(
        {
            "latent": np.concatenate(latents, axis=0),
            "latent_offsets": np.asarray(lat_off, dtype=np.int64),
            "voice": np.concatenate(voices, axis=0),
            "voice_offsets": np.asarray(voice_off, dtype=np.int64),
            "sum": np.asarray(sums, dtype=np.float64),
            "sumsq": np.asarray(sumsqs, dtype=np.float64),
        },
        str(shard_path),
    )
    save_file(
        {
            "tokens": np.concatenate(tok_buf, axis=0),
            "offsets": np.asarray(tok_off, dtype=np.int64),
        },
        str(tmp_path / "v5_tokens.safetensors"),
    )

    n = len(rows)
    np.savez(
        tmp_path / "index.npz",
        db_id=np.arange(n, dtype=np.int64),
        origin=np.array([r["origin"] for r in rows], dtype=np.int64),
        start=np.array([r["start"] for r in rows], dtype=np.float32),
        dialect=np.zeros(n, dtype=np.int32),
        language=np.array([r["language"] for r in rows], dtype=np.int32),
        source=np.zeros(n, dtype=np.int32),
        split=np.array([r["split"] for r in rows], dtype=np.int8),
        voice_key=np.array([r["voice_key"] for r in rows], dtype=np.int64),
        shard=np.zeros(n, dtype=np.int32),
        local_idx=np.arange(n, dtype=np.int32),
        frames=np.array([r["frames"] for r in rows], dtype=np.int32),
        voice_frames=np.array([r["voice_frames"] for r in rows], dtype=np.int32),
        token_length=np.array([r["token_length"] for r in rows], dtype=np.int32),
        duration=np.array([r["duration"] for r in rows], dtype=np.float32),
        variety=np.array([r["variety"] for r in rows], dtype=np.int32),
        ar_vocalized_idx=np.full(n, -1, dtype=np.int32),
        token_idx=np.arange(n, dtype=np.int32),
        en_span_idx=np.full(n, -1, dtype=np.int32),
        fr_span_idx=np.full(n, -1, dtype=np.int32),
        ru_span_idx=np.full(n, -1, dtype=np.int32),
    )
    catalog = {
        "languages": C.LANGUAGES,
        "varieties": C.VARIETIES,
        "sources": ["synthetic"],
        "shards": [{"path": str(shard_path)}],
        "frontend": {
            "vocab_size": C.V5_VOCAB_SIZE,
            "lang_token_ids": lang_token_ids,
            "variety_token_ids": var_token_ids,
            "tokenizer_path": str(C.V5_TOKENIZER_PATH),
        },
    }
    (tmp_path / "catalog.json").write_text(json.dumps(catalog))
    assert int(FRAME_BUCKETS[-1]) == 575
    return tmp_path


def test_voice_cropping_stitching_and_deterministic_eval(tmp_path):
    from pokka.data.shards import FRAME_BUCKETS
    from pokka.data.cache import Cache, Sampler, collate

    root = _build_synthetic_v5_root(tmp_path)
    cache = Cache(root, load_workers=1, use_mmap=False, prewarm_page_cache=False)
    assert cache.space_token_id is not None

    # 1) Voice cropping in Sampler (train split) & direct collate()
    sampler = Sampler(
        cache,
        seed=42,
        split=0,
        text_dropout=0.0,
        voice_dropout=0.0,
        voice_crop_min_frames=25,
        voice_crop_max_frames=75,
        stitch_prob=1.0,  # force stitching whenever a valid partner exists
    )
    plan = sampler.prepare(n=32, frame_budget=65536, pin=False)
    assert plan["stitched_fraction"] > 0.5
    seen_voice_lens = set()
    stitched_checked = 0
    for batch in plan["batches"]:
        z, mask, texts, v, v_lens = batch
        for vl in v_lens.tolist():
            if vl > 0:
                assert 25 <= vl <= 60, f"Voice crop out of bounds: {vl}"
                seen_voice_lens.add(vl)
        # EOS mask invariant: every row has at least 1 False slot after valid frames
        assert (~mask).any(1).all()
    assert len(seen_voice_lens) > 1, "Expected varied random voice crop lengths"

    # Check zero reference leakage & exact concatenation on every stitched clip
    ids = plan["ids"]
    stitch_ids = plan["stitch_ids"]
    refs = plan["refs"]
    clip_frames = plan["clip_frames"]
    for k in range(len(ids)):
        i, j, r = int(ids[k]), int(stitch_ids[k]), int(refs[k])
        if j >= 0:
            stitched_checked += 1
            assert j != i
            assert j != r
            assert cache.a["voice_key"][j] == cache.a["voice_key"][i]
            assert cache.a["language"][j] == cache.a["language"][i]
            assert cache.a["variety"][j] == cache.a["variety"][i]
            assert clip_frames[k] == cache.a["frames"][i] + cache.a["frames"][j]
            assert clip_frames[k] <= int(FRAME_BUCKETS[-1])
    assert stitched_checked > 0

    # 2) Verify exact audio/text/EOS structure for non-CJK vs CJK stitched pair
    en_lang = C.LANGUAGES.index("en")
    zh_lang = C.LANGUAGES.index("zh")
    en_sampler = Sampler(cache, seed=9, split=0, language=en_lang, stitch_prob=1.0)
    en_plan = en_sampler.prepare(n=16, frame_budget=65536, pin=False)
    # Locate a stitched EN example and check space token inserted & no duplicate lang/var tags
    en_lang_id = cache.lang_ids[en_lang]
    en_us_var_id = cache.var_ids[C.VARIETY_TO_IDX["en-US"]]
    found_en_stitched = False
    offset = 0
    for z, mask, texts, v, v_lens in en_plan["batches"]:
        bs = len(texts)
        for row_i in range(bs):
            k = offset + row_i
            i, j = int(en_plan["ids"][k]), int(en_plan["stitch_ids"][k])
            if j >= 0:
                found_en_stitched = True
                t_arr = texts[row_i].numpy()
                assert int(np.sum(t_arr == en_lang_id)) == 1
                assert int(np.sum(t_arr == en_us_var_id)) <= 1
                assert cache.space_token_id in t_arr.tolist()
                lat1 = cache.audio(i, "latent")
                lat2 = cache.audio(j, "latent")
                expected_len = len(lat1) + len(lat2)
                assert int(mask[row_i].sum()) == expected_len
                assert bool(mask[row_i, expected_len - 1]) is True
                assert bool(mask[row_i, expected_len]) is False
                assert np.allclose(z[row_i, : len(lat1)].numpy(), lat1)
                assert np.allclose(z[row_i, len(lat1) : expected_len].numpy(), lat2)
        offset += bs
    assert found_en_stitched

    # Verify CJK stitched pair does NOT insert space token
    zh_sampler = Sampler(cache, seed=11, split=0, language=zh_lang, stitch_prob=1.0)
    zh_plan = zh_sampler.prepare(n=8, frame_budget=65536, pin=False)
    zh_lang_id = cache.lang_ids[zh_lang]
    found_zh_stitched = False
    offset = 0
    for z, mask, texts, v, v_lens in zh_plan["batches"]:
        bs = len(texts)
        for row_i in range(bs):
            k = offset + row_i
            if int(zh_plan["stitch_ids"][k]) >= 0:
                found_zh_stitched = True
                t_arr = texts[row_i].numpy()
                assert int(np.sum(t_arr == zh_lang_id)) == 1
                assert cache.space_token_id not in t_arr.tolist()
        offset += bs
    assert found_zh_stitched

    # Verify direct collate() with crop_voice=True crops train voice prompts within [25, 60]
    rng = np.random.default_rng(77)
    train_ids = np.flatnonzero(cache.a["split"] == 0)[:4]
    _, _, _, v_crop, v_lens_crop = collate(
        cache, train_ids, train_ids, pin=False, crop_voice=True, rng=rng
    )
    assert all(25 <= int(vl) <= 60 for vl in v_lens_crop)

    # 3) Eval split (split == 1) MUST be 100% deterministic, zero stitching, full uncropped voice
    eval_s1 = Sampler(
        cache, seed=9000, split=1, voice_crop_min_frames=25, voice_crop_max_frames=75, stitch_prob=0.9
    )
    eval_s2 = Sampler(
        cache, seed=9000, split=1, voice_crop_min_frames=25, voice_crop_max_frames=75, stitch_prob=0.9
    )
    p1 = eval_s1.prepare(n=8, frame_budget=65536, pin=False)
    p2 = eval_s2.prepare(n=8, frame_budget=65536, pin=False)
    assert p1["stitched_fraction"] == 0.0
    assert np.array_equal(p1["ids"], p2["ids"])
    assert np.array_equal(p1["refs"], p2["refs"])
    for b1, b2 in zip(p1["batches"], p2["batches"]):
        assert torch.equal(b1[0], b2[0])
        assert torch.equal(b1[1], b2[1])
        assert torch.equal(b1[3], b2[3])
        assert torch.equal(b1[4], b2[4])
        # Uncropped voice length = 60 for every valid reference
        for vl in b1[4].tolist():
            assert vl in (0, 60)

    # 4) DDP-synchronized batch-level stitching: two ranks share exact stitch-batch schedule
    r0 = Sampler(cache, seed=123, split=0, rank=0, stitch_prob=0.25)
    r1 = Sampler(cache, seed=123, split=0, rank=1, stitch_prob=0.25)
    n_stitched_batches = 0
    for _ in range(20):
        pr0 = r0.prepare(n=8, frame_budget=65536, pin=False)
        pr1 = r1.prepare(n=8, frame_budget=65536, pin=False)
        assert (pr0["stitched_fraction"] > 0) == (pr1["stitched_fraction"] > 0)
        if pr0["stitched_fraction"] > 0:
            n_stitched_batches += 1
    assert 1 <= n_stitched_batches <= 12


