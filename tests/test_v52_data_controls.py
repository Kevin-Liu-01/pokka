"""Comprehensive unit tests for Pokka 1.1 (v5.2) data-quality, weighting, trimming, and reference-safety controls."""

from __future__ import annotations

import csv
import json
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import pytest
import torch
from safetensors.torch import save_file

from pokka.constants import LANGUAGES, VARIETY_TO_IDX
from pokka.data.cache import Cache, Sampler, collate
from pokka.data.data_controls_v52 import (
    V52Sampler,
    apply_clip_quality_weights,
    apply_lang_source_weights_and_caps,
    apply_multi_exclusions,
    apply_target_trims,
    apply_v52_cache_controls,
    build_v52_train_sampler,
    compute_source_shares_by_lang,
    format_source_share_report,
    load_reference_blocklist,
    load_reference_masks,
    normalize_exclude_paths,
)
from pokka.train_lib import anneal, pretrain

REPO_ROOT = Path(__file__).parents[1]


def _build_synthetic_disk_cache(
    root: Path,
    *,
    sources: list[str],
    extra_specs: list[tuple[str, str, int, int, int, int, int]] | None = None,
) -> Cache:
    """Create a real on-disk synthetic Cache covering all 25 languages with realistic metadata & db_ids.

    Each tuple in `extra_specs` is `(lang, source, split, frames, voice_frames, voice_key, db_id)`.
    """
    root.mkdir(parents=True, exist_ok=True)
    src_to_idx = {s: i for i, s in enumerate(sources)}

    latents_list = []
    latent_offsets = [0]
    voices_list = []
    voice_offsets = [0]
    sums_list = []
    sumsqs_list = []
    tokens_list = []
    token_offsets = [0]

    frames_arr = []
    vframes_arr = []
    tlen_arr = []
    lang_arr = []
    var_arr = []
    split_arr = []
    src_arr = []
    shard_arr = []
    local_idx_arr = []
    token_idx_arr = []
    vkey_arr = []
    origin_arr = []
    db_id_arr = []
    dur_arr = []

    specs: list[tuple[str, str, int, int, int, int, int]] = []
    next_db = 10000
    for li, lang in enumerate(LANGUAGES):
        # At least 2 train + 1 val rows per language so Cache.__init__ succeeds.
        for j in range(2):
            specs.append((lang, sources[0], 0, 40, 50, 1000 + li, next_db))
            next_db += 1
        specs.append((lang, sources[0], 1, 40, 50, 2000 + li, next_db))
        next_db += 1
    if extra_specs:
        specs.extend(extra_specs)

    rng = np.random.default_rng(5200)
    for row_i, (lang, src_name, split, nf, nvf, vk, db_id) in enumerate(specs):
        li = LANGUAGES.index(lang)
        si = src_to_idx[src_name]
        # Distinct per-frame latent values so target trimming can be verified element-by-element.
        lat = np.repeat(
            (np.arange(nf, dtype=np.float32) + 1000.0 * row_i)[:, None], 32, axis=1
        )
        voice = np.repeat(
            (np.arange(nvf, dtype=np.float32) + 5000.0 * row_i)[:, None], 32, axis=1
        )
        latents_list.append(lat)
        latent_offsets.append(latent_offsets[-1] + nf)
        voices_list.append(voice)
        voice_offsets.append(voice_offsets[-1] + nvf)
        sums_list.append(lat.sum(axis=0))
        sumsqs_list.append((lat**2).sum(axis=0))

        toks = np.array([10 + li, 100 + (row_i % 50), 200], dtype=np.int32)
        tokens_list.append(toks)
        token_offsets.append(token_offsets[-1] + len(toks))

        frames_arr.append(nf)
        vframes_arr.append(nvf)
        tlen_arr.append(len(toks))
        lang_arr.append(li)
        var_arr.append(0)
        split_arr.append(split)
        src_arr.append(si)
        shard_arr.append(0)
        local_idx_arr.append(row_i)
        token_idx_arr.append(row_i)
        vkey_arr.append(vk)
        origin_arr.append(row_i)
        db_id_arr.append(db_id)
        dur_arr.append(nf / 12.5)

    n = len(specs)
    shard_path = root / "shard_000.safetensors"
    save_file(
        {
            "latent": torch.from_numpy(np.concatenate(latents_list, axis=0)),
            "latent_offsets": torch.tensor(latent_offsets, dtype=torch.int64),
            "voice": torch.from_numpy(np.concatenate(voices_list, axis=0)),
            "voice_offsets": torch.tensor(voice_offsets, dtype=torch.int64),
            "sum": torch.from_numpy(np.stack(sums_list, axis=0).astype(np.float64)),
            "sumsq": torch.from_numpy(np.stack(sumsqs_list, axis=0).astype(np.float64)),
        },
        str(shard_path),
    )
    save_file(
        {
            "tokens": torch.from_numpy(np.concatenate(tokens_list, axis=0)),
            "offsets": torch.tensor(token_offsets, dtype=torch.int64),
        },
        str(root / "v5_tokens.safetensors"),
    )
    np.savez(
        root / "index.npz",
        frames=np.array(frames_arr, dtype=np.int32),
        voice_frames=np.array(vframes_arr, dtype=np.int32),
        token_length=np.array(tlen_arr, dtype=np.int32),
        language=np.array(lang_arr, dtype=np.int32),
        variety=np.array(var_arr, dtype=np.int32),
        split=np.array(split_arr, dtype=np.int8),
        source=np.array(src_arr, dtype=np.int32),
        shard=np.array(shard_arr, dtype=np.int32),
        local_idx=np.array(local_idx_arr, dtype=np.int32),
        token_idx=np.array(token_idx_arr, dtype=np.int32),
        voice_key=np.array(vkey_arr, dtype=np.int64),
        origin=np.array(origin_arr, dtype=np.int64),
        db_id=np.array(db_id_arr, dtype=np.int64),
        duration=np.array(dur_arr, dtype=np.float32),
        ar_vocalized_idx=np.full(n, -1, dtype=np.int32),
        en_span_idx=np.full(n, -1, dtype=np.int32),
        fr_span_idx=np.full(n, -1, dtype=np.int32),
        ru_span_idx=np.full(n, -1, dtype=np.int32),
    )
    catalog = {
        "languages": list(LANGUAGES),
        "sources": sources,
        "shards": [{"path": str(shard_path)}],
        "frontend": {
            "lang_token_ids": {lang: 10 + i for i, lang in enumerate(LANGUAGES)},
            "variety_token_ids": {k: 100 + v for k, v in VARIETY_TO_IDX.items()},
        },
    }
    (root / "catalog.json").write_text(json.dumps(catalog))
    return Cache(
        root,
        load_workers=1,
        use_mmap=False,
        prewarm_page_cache=False,
        temp_alpha=0.6,
    )


def test_v52_configs_and_pokka10_backwards_compatibility():
    # Pokka 1.0 pretrain.yaml & anneal.yaml must keep all v5.2 controls off.
    p_pre = pretrain.build_arg_parser()
    opts_10 = p_pre.parse_args(["--run", "/tmp/p10", "--config", "training/configs/pretrain.yaml"])
    args_10 = pretrain.resolve_train_args(opts_10, world_size=4)
    assert args_10.eos_pos_weight == 1.0
    assert args_10.exclude_ids is None
    assert args_10.reference_blocklist is None
    assert args_10.reference_masks is None
    assert args_10.target_trim_path is None
    assert args_10.lang_source_weights == {}
    assert args_10.lang_source_max_share == {}
    assert args_10.clip_quality_path is None
    assert args_10.clip_quality_strength == 0.0

    p_ann = anneal.build_arg_parser()
    aopts_10 = p_ann.parse_args(
        ["--run", "/tmp/a10", "--init-from", "/tmp/x.pt", "--config", "training/configs/anneal.yaml"]
    )
    aargs_10 = anneal.resolve_anneal_args(aopts_10, world_size=4)
    assert aargs_10.reference_blocklist is None
    assert aargs_10.target_trim_path is None
    assert aargs_10.lang_source_weights == {}
    assert aargs_10.lang_source_max_share == {}
    assert aargs_10.clip_quality_strength == 0.0

    # Flagship v5.2 pretrain config loads all 5 controls cleanly.
    opts_52 = p_pre.parse_args(
        ["--run", "/tmp/p52", "--config", "training/configs/pretrain_421m_v52.yaml"]
    )
    args_52 = pretrain.resolve_train_args(opts_52, world_size=4)
    assert args_52.model_config == "training/configs/model_421m_v51.yaml"
    assert args_52.max_steps == 700000
    assert args_52.eos_pos_weight == pytest.approx(8.0)
    assert args_52.voice_lead_prob == pytest.approx(0.15)
    assert normalize_exclude_paths(args_52.exclude_ids) == [
        "outputs/data-audit-v52/exclusions-tier1.jsonl",
        "outputs/data-audit-v52/exclusions-wrong-script.jsonl",
    ]
    assert args_52.reference_blocklist == "outputs/data-audit-v52/reference-blocklist.csv"
    assert args_52.reference_masks == "outputs/data-audit-v52/reference-masks.json"
    assert args_52.target_trim_path == "scratch/data-audit-v52/target_trim_v52.npz"
    assert args_52.lang_source_weights["pl"]["yodas3"] == pytest.approx(0.25)
    assert args_52.lang_source_weights["pl"]["mc-speech-pl"] == pytest.approx(3.0)
    assert args_52.lang_source_weights["en"]["vctk"] == pytest.approx(2.5)
    assert args_52.lang_source_weights["en"]["libritts-r"] == pytest.approx(1.25)
    assert args_52.lang_source_weights["ur"]["worldspeech"] == pytest.approx(0.0)
    assert args_52.lang_source_max_share["pl"]["mc-speech-pl"] == pytest.approx(0.25)
    assert args_52.lang_source_max_share["fa"]["mana-tts"] == pytest.approx(0.25)
    assert args_52.lang_source_max_share["uk"]["opentts-oleksa"] == pytest.approx(0.15)
    assert args_52.lang_source_max_share["uk"]["opentts-tetiana"] == pytest.approx(0.15)

    # Flagship v5.2 anneal config loads cleanly including clip quality, long-edge exclusions & Urdu quarantine.
    aopts_52 = p_ann.parse_args(
        [
            "--run",
            "/tmp/a52",
            "--init-from",
            "/tmp/x.pt",
            "--config",
            "training/configs/anneal_421m_v52.yaml",
        ]
    )
    aargs_52 = anneal.resolve_anneal_args(aopts_52, world_size=4)
    assert aargs_52.max_steps == 40000
    assert aargs_52.stitch_prob == 0.0
    assert normalize_exclude_paths(aargs_52.exclude_ids) == [
        "outputs/data-audit-v52/exclusions-anneal.jsonl",
        "outputs/data-audit-v52/exclusions-wrong-script.jsonl",
        "outputs/data-audit-v52/target-long-edge-exclusions.jsonl",
    ]
    assert aargs_52.lang_source_weights["ur"]["worldspeech"] == pytest.approx(0.0)
    assert aargs_52.lang_source_weights["en"]["vctk"] == pytest.approx(2.5)
    assert aargs_52.lang_source_weights["th"]["fleurs-r"] == pytest.approx(2.0)
    assert aargs_52.clip_quality_path == "scratch/data-audit-v52/clip_quality_v52.npz"
    assert aargs_52.clip_quality_strength == pytest.approx(1.0)
    assert (aargs_52.clip_quality_min_mult, aargs_52.clip_quality_max_mult) == (0.25, 2.0)

    # CLI JSON + comma-separated overrides work too.
    opts_cli = p_pre.parse_args(
        [
            "--run",
            "/tmp/pcli",
            "--config",
            "training/configs/pretrain.yaml",
            "--exclude-ids",
            "a.jsonl, b.jsonl",
            "--lang-source-weights",
            '{"ur": {"worldspeech": 0.0}}',
            "--lang-source-max-share",
            '{"fa": {"fa_mana_tts": 0.25}}',
        ]
    )
    args_cli = pretrain.resolve_train_args(opts_cli, world_size=4)
    assert normalize_exclude_paths(args_cli.exclude_ids) == ["a.jsonl", "b.jsonl"]
    assert args_cli.lang_source_weights == {"ur": {"worldspeech": 0.0}}
    assert args_cli.lang_source_max_share == {"fa": {"fa_mana_tts": 0.25}}


def test_control1_quiet_reference_blocklist_and_masks_with_appended_v52_rows(tmp_path: Path):
    # Speaker 100 has 3 rows: row 0 (target), row 1 (blocked quiet ref), row 2 (clean partner).
    # Speaker 200 has 2 rows: row 3 (target), row 4 (blocked quiet ref, NO other unblocked partner -> fallback -1).
    # Row 5 is a newly appended v5.2 row beyond the v5 index range; row 2 has a partial-silence crop mask.
    a = {
        "split": np.array([0, 0, 0, 0, 0, 0, 1], dtype=np.int8),
        "frames": np.full(7, 30, dtype=np.int32),
        "voice_frames": np.array([50, 50, 50, 50, 50, 50, 50], dtype=np.int32),
        "origin": np.arange(7, dtype=np.int64),
        "voice_key": np.array([100, 100, 100, 200, 200, 300, 100], dtype=np.int64),
        "language": np.zeros(7, dtype=np.int32),
        "variety": np.zeros(7, dtype=np.int32),
        "db_id": np.array([1000, 1001, 1002, 2000, 2001, 9000001, 3000], dtype=np.int64),
    }

    def audio(i, field):
        n = 30 if field == "latent" else 50
        return np.repeat((np.arange(n, dtype=np.float32) + 100 * i)[:, None], 32, axis=1)

    c = SimpleNamespace(
        a=a,
        weights=np.array([1.0, 0.0, 0.0, 1.0, 0.0, 0.0, 1.0], dtype=np.float64),
        bucket=np.zeros(7, dtype=np.int32),
        bucket_stride=1,
        voices={
            (0, 100): np.array([0, 1, 2], dtype=np.int64),
            (0, 200): np.array([3, 4], dtype=np.int64),
            (0, 300): np.array([5], dtype=np.int64),
            (1, 100): np.array([6], dtype=np.int64),
        },
        root=tmp_path,
        meta={"languages": list(LANGUAGES)},
        audio=audio,
        text=lambda i, rng=None: np.array([1, i + 2], dtype=np.int64),
        text_body=lambda i, rng=None: np.array([i + 2], dtype=np.int64),
        var_id_set=set(),
        space_token_id=None,
        cjk_lang_ids=set(),
    )

    # Blocklist CSV tests both direct row_idx match (row 1, db_id=1001) and db_id fallback (stale row_idx=99 -> db_id=2001 -> row 4).
    bl_path = tmp_path / "reference-blocklist.csv"
    with bl_path.open("w", newline="") as f:
        w = csv.writer(f)
        w.writerow(["i", "db_id", "lang", "voice_frames", "reason"])
        w.writerow([1, 1001, LANGUAGES[0], 50, "full"])
        w.writerow([99, 2001, LANGUAGES[0], 50, "full"])

    masks_path = tmp_path / "reference-masks.json"
    masks_path.write_text(
        json.dumps(
            {
                "version": "v51-rms-50-40",
                "voices": [{"i": 2, "db_id": 1002, "mask": "0" * 45 + "2" * 5}],
            }
        )
    )

    blocked = load_reference_blocklist(bl_path, c.a, c.meta["languages"])
    assert blocked == frozenset({1, 4})
    masks = load_reference_masks(masks_path, c.a)
    assert masks == {2: "0" * 45 + "2" * 5}

    base = Sampler(c, seed=470, split=0, voice_crop_min_frames=25, voice_crop_max_frames=25, stitch_prob=0.0)
    safe = V52Sampler(
        c,
        seed=470,
        split=0,
        blocked_refs=blocked,
        voice_masks=masks,
        voice_crop_min_frames=25,
        voice_crop_max_frames=25,
        stitch_prob=0.0,
    )

    # Draw 64 plans: blocked refs (1, 4) NEVER appear; speaker 100 replaces 1->2, speaker 200 falls back 4->-1.
    # Base sampler RNG state stays identical!
    for _ in range(8):
        b_ids, b_refs, _ = base.plan(16)
        s_ids, s_refs, _ = safe.plan(16)
        np.testing.assert_array_equal(b_ids, s_ids)
        assert not (set(s_refs.tolist()) & blocked)
        for i_val, b_r, s_r in zip(s_ids.tolist(), b_refs.tolist(), s_refs.tolist()):
            if i_val == 0 and b_r == 1:
                assert s_r == 2
            elif i_val == 3 and b_r == 4:
                assert s_r == -1
            else:
                assert s_r == b_r
        assert base.state_dict() == safe.state_dict()

    # Crop retry relocates wholly-quiet crops on row 2 onto active frames (>= index 21 for length 25).
    crops = safe._pick_voice_crops(np.array([2] * 30 + [-1]))
    assert all(length == 25 and start >= 21 for start, length in crops[:-1])
    assert crops[-1] == (0, 0)

    # Validation split ignores blocklist/masks completely.
    val_s = V52Sampler(c, seed=470, split=1, blocked_refs=blocked, voice_masks=masks)
    assert val_s.blocked_refs == frozenset()
    assert val_s.masks == {}

    # Sanity-check real audit files on disk if present.
    real_bl = REPO_ROOT / "outputs/data-audit-v52/reference-blocklist.csv"
    if real_bl.is_file():
        with real_bl.open() as f:
            rows = list(csv.DictReader(f))
        assert len(rows) == 439
        assert {"i", "db_id", "lang", "voice_frames"} <= set(rows[0].keys())


def test_control2_lang_scoped_weights_and_cascading_single_speaker_caps(tmp_path: Path):
    sources = [
        "hifitts2",
        "yodas3",
        "gigaspeech2",
        "worldspeech",
        "sada22-msa",
        "emilia-yodas",
        "cantonese-youtube-tts",
        "en_vctk",
        "pl_mc_speech",
        "fa_mana_tts",
        "uk_opentts_oleksa",
        "uk_opentts_tetiana",
        "cml",
    ]
    extra = [
        # Polish: heavy pl_mc_speech (to test 0.25 cap) + yodas3 (0.25 weight) + cml
        ("pl", "pl_mc_speech", 0, 100, 50, 3001, 50001),
        ("pl", "pl_mc_speech", 0, 100, 50, 3001, 50002),
        ("pl", "yodas3", 0, 100, 50, 3002, 50003),
        ("pl", "cml", 0, 100, 50, 3003, 50004),
        # Urdu: worldspeech (must be quarantined to 0.0!) + cml
        ("ur", "worldspeech", 0, 100, 50, 3004, 50005),
        ("ur", "cml", 0, 100, 50, 3005, 50006),
        # Turkish: worldspeech (must STAY active & keep CLEAN_SOURCE_WEIGHTS=1.5 in anneal!)
        ("tr", "worldspeech", 0, 100, 50, 3006, 50007),
        # Arabic: sada22-msa (0.0) + cml
        ("ar", "sada22-msa", 0, 100, 50, 3007, 50008),
        # English: en_vctk (2.5x)
        ("en", "en_vctk", 0, 100, 50, 3008, 50009),
        # Ukrainian: oleksa & tetiana both > 0.15 -> both capped to 0.15!
        ("uk", "uk_opentts_oleksa", 0, 100, 50, 3009, 50010),
        ("uk", "uk_opentts_tetiana", 0, 100, 50, 3010, 50011),
        # Persian: fa_mana_tts > 0.25 -> capped to 0.25!
        ("fa", "fa_mana_tts", 0, 100, 50, 3011, 50012),
        # Thai: gigaspeech2 (0.50x)
        ("th", "gigaspeech2", 0, 100, 50, 3012, 50013),
        # Korean & Cantonese
        ("ko", "emilia-yodas", 0, 100, 50, 3013, 50014),
        ("yue", "cantonese-youtube-tts", 0, 100, 50, 3014, 50015),
    ]
    cache = _build_synthetic_disk_cache(tmp_path / "c2", sources=sources, extra_specs=extra)
    orig_shares = cache.shares.copy()

    lsw = {
        "pl": {"yodas3": 0.25},
        "th": {"gigaspeech2": 0.50},
        "ur": {"worldspeech": 0.0},
        "ar": {"sada22-msa": 0.0},
        "ko": {"emilia-yodas": 0.50},
        "yue": {"cantonese-youtube-tts": 0.10},
        "en": {"en_vctk": 2.5},
    }
    lsc = {
        "pl": {"pl_mc_speech": 0.25},
        "fa": {"fa_mana_tts": 0.25},
        "uk": {"uk_opentts_oleksa": 0.15, "uk_opentts_tetiana": 0.15},
        # Unseen source should be skipped cleanly without error.
        "sv": {"nonexistent_source": 0.20},
    }

    # Test Anneal mode (with flat CLEAN_SOURCE_WEIGHTS where worldspeech=1.5 globally!).
    rep = apply_lang_source_weights_and_caps(
        cache,
        lang_source_weights=lsw,
        lang_source_max_share=lsc,
        flat_source_weights=anneal.CLEAN_SOURCE_WEIGHTS,
        min_vf_frames=40,
        min_vf_penalty=0.25,
    )
    after = rep["after_shares"]

    # Urdu worldspeech quarantined to 0.0 despite flat CLEAN_SOURCE_WEIGHTS["worldspeech"] == 1.5!
    assert after["ur"].get("worldspeech", 0.0) == 0.0
    # Turkish worldspeech STILL gets upweighted (1.5 vs hifitts2 1.0 -> share = 150 / (80 + 150) = 0.6522).
    assert after["tr"]["worldspeech"] == pytest.approx(150.0 / 230.0, rel=1e-6)
    # Arabic sada22-msa quarantined to 0.0.
    assert after["ar"].get("sada22-msa", 0.0) == 0.0
    # English en_vctk upweighted 2.5x vs hifitts2 1.0 (250 / (80 + 250)).
    assert after["en"]["en_vctk"] == pytest.approx(250.0 / 330.0, rel=1e-6)
    # Single-speaker caps strictly enforced!
    assert after["pl"]["pl_mc_speech"] == pytest.approx(0.25, abs=1e-9)
    assert after["fa"]["fa_mana_tts"] == pytest.approx(0.25, abs=1e-9)
    assert after["uk"]["uk_opentts_oleksa"] == pytest.approx(0.15, abs=1e-9)
    assert after["uk"]["uk_opentts_tetiana"] == pytest.approx(0.15, abs=1e-9)
    assert after["uk"]["hifitts2"] == pytest.approx(0.70, abs=1e-9)
    assert ("sv", "nonexistent_source") in rep["missing_sources"]

    # Exact language-share conservation across ALL 25 languages!
    train = cache.a["split"] == 0
    for li, lang in enumerate(LANGUAGES):
        m_tr = (cache.a["language"] == li) & train
        delivered = float(np.sum(cache.weights[m_tr] * cache.a["frames"][m_tr]))
        assert delivered == pytest.approx(orig_shares[li], rel=1e-11), lang

    # Summary table formats cleanly.
    table = format_source_share_report(rep)
    assert "SOURCE_WEIGHT_SUMMARY" in table
    assert "CAPPED:" in table
    assert "pl/pl_mc_speech" in table

    # Cascading cap test: s1 (60%, cap 0.25) -> pushes s2 (30% -> 56.25%, cap 0.40) -> s3 gets 0.35.
    from pokka.data.data_controls_v52 import _cap_source_shares

    p_out = _cap_source_shares(np.array([60.0, 30.0, 10.0]), np.array([0.25, 0.40, 1.0]))
    np.testing.assert_allclose(p_out, [0.25, 0.40, 0.35], atol=1e-12)


def test_control3_multi_file_exclusions_with_appended_v52_rows(tmp_path: Path):
    extra = [
        # Extra clean Polish + English train rows + newly appended v5.2 row at the end.
        ("pl", "cml", 0, 50, 50, 1000 + LANGUAGES.index("pl"), 70001),
        ("pl", "cml", 0, 55, 50, 1000 + LANGUAGES.index("pl"), 70002),
        ("en", "cml", 0, 60, 50, 1000 + LANGUAGES.index("en"), 70003),
        ("en", "cml", 0, 65, 50, 1000 + LANGUAGES.index("en"), 9900001),  # appended v5.2 row
    ]
    cache = _build_synthetic_disk_cache(tmp_path / "c3", sources=["hifitts2", "cml"], extra_specs=extra)
    pl_bad_idx = int(np.flatnonzero(cache.a["db_id"] == 70001)[0])
    en_bad_idx = int(np.flatnonzero(cache.a["db_id"] == 70003)[0])

    f1 = tmp_path / "excl_tier1.jsonl"
    f1.write_text(
        json.dumps({"i": pl_bad_idx, "db_id": 70001, "lang": "pl", "frames": 50}) + "\n"
    )
    # File 2 overlaps row 70001 AND adds row 70003 using stale index (resolved via db_id!).
    f2 = tmp_path / "excl_wrong_script.jsonl"
    f2.write_text(
        json.dumps({"i": pl_bad_idx, "db_id": 70001, "lang": "pl", "frames": 50}) + "\n"
        + json.dumps({"i": 999999, "db_id": 70003, "lang": "en", "frames": 60}) + "\n"
    )

    excluded = apply_multi_exclusions(cache, [str(f1), str(f2)])
    assert excluded == frozenset({pl_bad_idx, en_bad_idx})
    assert cache.weights[pl_bad_idx] == 0.0
    assert cache.weights[en_bad_idx] == 0.0
    # Comma-separated string produces the identical union.
    assert apply_multi_exclusions(cache, f"{f1},{f2}") == excluded

    sampler = V52Sampler(cache, seed=470, split=0, excluded_ids=excluded, stitch_prob=1.0)
    for _ in range(10):
        plan = sampler.prepare(16, pin=False)
        assert not (set(plan["ids"].tolist()) & excluded)
        stitched = {int(x) for x in plan["stitch_ids"].tolist() if x >= 0}
        assert not (stitched & excluded)
    # Original split array untouched (excluded rows still available as references if needed).
    assert cache.a["split"][pl_bad_idx] == 0


def test_control4_target_edge_trimming_bounds_collate_eos_and_moments(tmp_path: Path):
    extra = [
        ("en", "hifitts2", 0, 50, 40, 1000, 80001),  # normal trim: start=6, end=8 -> 36 frames
        ("en", "hifitts2", 0, 20, 40, 1000, 80002),  # aggressive trim: start=8, end=8 -> clamped to >=12
        ("en", "hifitts2", 0, 10, 40, 1000, 80003),  # ultra-short (<=12) -> skipped (remains 10)
        ("en", "hifitts2", 1, 50, 40, 2000, 80004),  # validation row -> NEVER trimmed
        ("en", "hifitts2", 0, 44, 40, 1000, 80005),  # appended v5.2 row beyond total_train_rows -> untouched
    ]
    cache = _build_synthetic_disk_cache(tmp_path / "c4", sources=["hifitts2"], extra_specs=extra)
    i_norm = int(np.flatnonzero(cache.a["db_id"] == 80001)[0])
    i_clamp = int(np.flatnonzero(cache.a["db_id"] == 80002)[0])
    i_short = int(np.flatnonzero(cache.a["db_id"] == 80003)[0])
    i_val = int(np.flatnonzero(cache.a["db_id"] == 80004)[0])
    i_app = int(np.flatnonzero(cache.a["db_id"] == 80005)[0])

    orig_norm_lat = cache.audio(i_norm, "latent").copy()
    orig_norm_voice = cache.audio(i_norm, "voice").copy()
    orig_mean, orig_std = cache.moments()

    trim_npz = tmp_path / "target_trim_v52.npz"
    np.savez(
        trim_npz,
        row_idx=np.array([i_norm, i_clamp, i_short, i_val], dtype=np.int32),
        trim_start=np.array([6, 8, 3, 10], dtype=np.uint16),
        trim_end=np.array([8, 8, 3, 10], dtype=np.uint16),
        total_train_rows=np.int64(i_app),
    )

    rep = apply_target_trims(cache, trim_npz, min_remaining_frames=12)
    assert rep["rows_trimmed"] == 2
    assert rep["rows_clamped"] == 1
    assert rep["rows_skipped_short"] == 1

    # 1) Normal trim slices exact [6 : 50 - 8] = 36 frames; voice is untouched!
    assert int(cache.a["frames"][i_norm]) == 36
    np.testing.assert_array_equal(cache.audio(i_norm, "latent"), orig_norm_lat[6:42])
    np.testing.assert_array_equal(cache.audio(i_norm, "voice"), orig_norm_voice)

    # 2) Aggressive trim clamped so remaining == 12 frames.
    assert int(cache.a["frames"][i_clamp]) == 12
    assert len(cache.audio(i_clamp, "latent")) == 12

    # 3) Short clip (10 <= 12), validation row, and appended v5.2 row stay completely untouched.
    assert int(cache.a["frames"][i_short]) == 10
    assert int(cache.a["frames"][i_val]) == 50
    assert int(cache.a["frames"][i_app]) == 44

    # 4) Collate & EOS alignment match trimmed target lengths exactly!
    z, mask, _texts, _v, _vlen = collate(
        cache,
        np.array([i_norm, i_clamp, i_short]),
        np.array([i_app, i_app, i_app]),
        pin=False,
    )
    assert mask.sum(dim=1).tolist() == [36, 12, 10]
    # First invalid slot (EOS target) sits right after the trimmed target frames.
    is_eos = ~mask
    is_eos[:, 0] = False
    shifted_mask = torch.cat([mask[:, :1], mask[:, :-1]], dim=1)
    eos_pos = (is_eos & shifted_mask).nonzero(as_tuple=False)
    assert eos_pos.tolist() == [[0, 36], [1, 12], [2, 10]]
    np.testing.assert_array_equal(z[0, :36].numpy(), orig_norm_lat[6:42])

    # 5) Moments stay identical to untrimmed shard sums (using _orig_frames).
    mean_after, std_after = cache.moments()
    np.testing.assert_allclose(mean_after, orig_mean, atol=1e-6)
    np.testing.assert_allclose(std_after, orig_std, atol=1e-6)


def test_control5_within_language_clip_quality_weighting_and_appended_neutral(tmp_path: Path):
    extra = [
        # Polish: 4 scored clips spanning low..high UTMOS + 1 high-UTMOS capped single-speaker clip + 1 appended unscored v5.2 clip
        ("pl", "cml", 0, 40, 50, 4001, 60001),
        ("pl", "cml", 0, 40, 50, 4001, 60002),
        ("pl", "cml", 0, 40, 50, 4001, 60003),
        ("pl", "cml", 0, 40, 50, 4001, 60004),
        ("pl", "pl_mc_speech", 0, 200, 50, 4002, 60005),
        # Urdu: much lower absolute UTMOS than English!
        ("ur", "cml", 0, 40, 50, 4003, 60006),
        ("ur", "cml", 0, 40, 50, 4003, 60007),
        # Appended v5.2 rows at the tail (indices >= len(pred_utmos))!
        ("pl", "cml", 0, 40, 50, 4001, 9800001),
        ("ur", "cml", 0, 40, 50, 4003, 9800002),
    ]
    cache = _build_synthetic_disk_cache(
        tmp_path / "c5", sources=["hifitts2", "cml", "pl_mc_speech"], extra_specs=extra
    )
    orig_shares = cache.shares.copy()
    n = len(cache.a["frames"])
    # Simulate v5 quality file covering only base rows (excluding the final 2 appended v5.2 rows!).
    m_scored = n - 2

    pred_utmos = np.full(m_scored, 3.0, dtype=np.float16)
    pred_snr = np.full(m_scored, 20.0, dtype=np.float16)
    valid_mask = np.ones(m_scored, dtype=bool)

    # Massive cross-language UTMOS bias: EN=4.5, UR=1.4!
    en_idx = LANGUAGES.index("en")
    ur_idx = LANGUAGES.index("ur")
    pred_utmos[cache.a["language"][:m_scored] == en_idx] = 4.5
    pred_utmos[cache.a["language"][:m_scored] == ur_idx] = 1.4

    # Within Polish: monotonic UTMOS & SNR spread; make one invalid row too.
    i_pl = [int(np.flatnonzero(cache.a["db_id"] == 60000 + k)[0]) for k in range(1, 6)]
    pred_utmos[i_pl[0]] = 1.2
    pred_snr[i_pl[0]] = 5.0
    pred_utmos[i_pl[1]] = 2.5
    pred_snr[i_pl[1]] = 15.0
    pred_utmos[i_pl[2]] = 3.8
    pred_snr[i_pl[2]] = 30.0
    valid_mask[i_pl[3]] = False  # invalid -> neutral 1.0
    pred_utmos[i_pl[4]] = 4.8  # high-UTMOS single-speaker pl_mc_speech
    pred_snr[i_pl[4]] = 35.0

    # Within Urdu: low vs high UTMOS around mean 1.4.
    i_ur_lo = int(np.flatnonzero(cache.a["db_id"] == 60006)[0])
    i_ur_hi = int(np.flatnonzero(cache.a["db_id"] == 60007)[0])
    pred_utmos[i_ur_lo] = 1.0
    pred_utmos[i_ur_hi] = 2.2

    q_path = tmp_path / "clip_quality_v52.npz"
    np.savez(q_path, pred_utmos=pred_utmos, pred_snr=pred_snr, valid_mask=valid_mask)

    # strength=0.0 is an exact no-op.
    w_before = cache.weights.copy()
    noop = apply_clip_quality_weights(cache, q_path, strength=0.0)
    assert noop["enabled"] is False
    np.testing.assert_array_equal(cache.weights, w_before)

    # Enable strength=1.0 with Polish single-speaker cap 0.25.
    rep = apply_clip_quality_weights(
        cache,
        q_path,
        strength=1.0,
        min_mult=0.25,
        max_mult=2.0,
        lang_source_max_share={"pl": {"pl_mc_speech": 0.25}},
    )
    assert rep["enabled"] is True
    assert rep["neutral_appended_rows"] == 2

    # 1) Language shares are CONSERVED EXACTLY across all 25 languages despite EN=4.5 vs UR=1.4!
    train = cache.a["split"] == 0
    for li, lang in enumerate(LANGUAGES):
        m_tr = (cache.a["language"] == li) & train
        delivered = float(np.sum(cache.weights[m_tr] * cache.a["frames"][m_tr]))
        assert delivered == pytest.approx(orig_shares[li], rel=1e-11), lang

    # 2) Within Polish & Urdu: cleaner clips strictly outweigh noisier clips.
    assert cache.weights[i_pl[2]] > cache.weights[i_pl[1]] > cache.weights[i_pl[0]]
    assert cache.weights[i_ur_hi] > cache.weights[i_ur_lo]

    # 3) Newly appended unscored Polish row and valid_mask==False row share exact neutral weight!
    i_pl_app = int(np.flatnonzero(cache.a["db_id"] == 9800001)[0])
    assert cache.weights[i_pl_app] == pytest.approx(cache.weights[i_pl[3]], rel=1e-12)
    assert cache.weights[i_pl[2]] > cache.weights[i_pl_app] > cache.weights[i_pl[0]]

    # 4) Polish single-speaker cap (0.25) is STILL enforced even though pl_mc_speech had UTMOS=4.8!
    shares_after = compute_source_shares_by_lang(cache, languages=["pl"])
    assert shares_after["pl"]["pl_mc_speech"] == pytest.approx(0.25, abs=1e-9)


def test_end_to_end_v52_controls_pipeline_and_sampler_batches(tmp_path: Path):
    sources = ["hifitts2", "yodas3", "pl_mc_speech", "worldspeech", "cml"]
    extra = [
        ("pl", "yodas3", 0, 50, 50, 5001, 90001),  # will be excluded
        ("pl", "yodas3", 0, 50, 50, 5001, 90002),  # will be trimmed (6, 4) -> 40
        ("pl", "pl_mc_speech", 0, 120, 50, 5002, 90003),  # capped at 0.25
        ("pl", "cml", 0, 48, 50, 5001, 90004),  # blocked quiet ref
        ("pl", "cml", 0, 48, 50, 5001, 90005),  # clean ref partner with quiet-crop mask
        ("ur", "worldspeech", 0, 60, 50, 5003, 90006),  # quarantined to 0.0
        ("en", "cml", 0, 45, 50, 5004, 9999001),  # appended v5.2 row beyond quality & trim range
    ]
    cache = _build_synthetic_disk_cache(tmp_path / "e2e", sources=sources, extra_specs=extra)
    orig_shares = cache.shares.copy()
    n = len(cache.a["frames"])

    idx = {db: int(np.flatnonzero(cache.a["db_id"] == db)[0]) for db in (90001, 90002, 90003, 90004, 90005, 90006, 9999001)}

    excl_path = tmp_path / "excl.jsonl"
    excl_path.write_text(
        json.dumps({"i": idx[90001], "db_id": 90001, "lang": "pl", "frames": 50}) + "\n"
    )
    bl_path = tmp_path / "bl.csv"
    bl_path.write_text(f"i,db_id,lang,voice_frames\n{idx[90004]},90004,pl,50\n")
    masks_path = tmp_path / "masks.json"
    masks_path.write_text(
        json.dumps({"version": "v51-rms-50-40", "voices": [{"i": idx[90005], "db_id": 90005, "mask": "0" * 45 + "2" * 5}]})
    )
    trim_path = tmp_path / "trim.npz"
    np.savez(
        trim_path,
        row_idx=np.array([idx[90002]], dtype=np.int32),
        trim_start=np.array([6], dtype=np.uint16),
        trim_end=np.array([4], dtype=np.uint16),
        total_train_rows=np.int64(n - 1),
    )
    qual_path = tmp_path / "qual.npz"
    np.savez(
        qual_path,
        pred_utmos=np.linspace(2.0, 4.0, n - 1, dtype=np.float16),
        pred_snr=np.linspace(10.0, 30.0, n - 1, dtype=np.float16),
        valid_mask=np.ones(n - 1, dtype=bool),
    )

    args = pretrain.load_args(REPO_ROOT / "training/configs/pretrain.yaml")
    args.exclude_ids = [str(excl_path)]
    args.reference_blocklist = str(bl_path)
    args.reference_masks = str(masks_path)
    args.target_trim_path = str(trim_path)
    args.target_trim_min_frames = 12
    args.lang_source_weights = {"pl": {"yodas3": 0.25}, "ur": {"worldspeech": 0.0}}
    args.lang_source_max_share = {"pl": {"pl_mc_speech": 0.25}}
    args.clip_quality_path = str(qual_path)
    args.clip_quality_strength = 1.0
    args.clip_quality_min_mult = 0.25
    args.clip_quality_max_mult = 2.0

    controls = apply_v52_cache_controls(
        cache,
        args,
        active_languages=list(LANGUAGES),
        is_main=True,
        flat_source_weights=anneal.CLEAN_SOURCE_WEIGHTS,
        min_vf_frames=40,
        min_vf_penalty=0.25,
        log_prefix="E2E",
    )
    sampler = build_v52_train_sampler(
        cache,
        seed=470,
        rank=0,
        args=args,
        controls=controls,
        text_dropout=0.0,
        voice_dropout=0.0,
    )
    assert isinstance(sampler, V52Sampler)
    assert controls["excluded_ids"] == frozenset({idx[90001]})
    assert controls["blocked_refs"] == frozenset({idx[90004]})
    assert int(cache.a["frames"][idx[90002]]) == 40

    # Exact share conservation & source cap & quarantine checks.
    shares = compute_source_shares_by_lang(cache, languages=["pl", "ur"])
    assert shares["pl"]["pl_mc_speech"] == pytest.approx(0.25, abs=1e-9)
    assert shares["ur"].get("worldspeech", 0.0) == 0.0
    train = cache.a["split"] == 0
    for li, lang in enumerate(LANGUAGES):
        m_tr = (cache.a["language"] == li) & train
        assert float(np.sum(cache.weights[m_tr] * cache.a["frames"][m_tr])) == pytest.approx(
            orig_shares[li], rel=1e-11
        )

    # Draw batches cleanly with zero excluded targets and zero blocked references.
    for _ in range(10):
        plan = sampler.prepare(16, pin=False)
        assert idx[90001] not in set(plan["ids"].tolist())
        assert idx[90004] not in set(plan["refs"].tolist())
        for z, mask, texts, voice, vlen in plan["batches"]:
            assert z.ndim == 3 and z.shape[-1] == 32
            assert mask.shape[:2] == z.shape[:2]
            assert len(texts) == z.shape[0] == voice.shape[0] == vlen.shape[0]


def test_clip_quality_compact_train_order_alignment_and_misalignment_guards(tmp_path: Path):
    """Explicitly verify compact training order (`train_row_idx.npy`) vs interleaved val rows + fail-closed guards."""
    from pokka.data import cleanup_v51_manifest as manifest

    # Verify v5.2 & v5.2-globe manifest pair pins accept exact pairs and reject mismatched pairs.
    assert (manifest.V52_INDEX, manifest.V52_TOKENS) in manifest.VALID_ROOT_PAIRS
    assert (manifest.V52_GLOBE_INDEX, manifest.V52_GLOBE_TOKENS) in manifest.VALID_ROOT_PAIRS
    assert (manifest.V52_INDEX, manifest.TOKENS) not in manifest.VALID_ROOT_PAIRS
    assert (manifest.V52_GLOBE_INDEX, manifest.V52_TOKENS) not in manifest.VALID_ROOT_PAIRS
    assert (manifest.ORIGINAL, manifest.V52_TOKENS) not in manifest.VALID_ROOT_PAIRS

    # Synthetic cache has interleaved val rows (every 3rd row in base 75 rows has split == 1!),
    # plus 2 extra Polish train rows BEFORE the appended v5.2 tail, plus 2 appended v5.2 train rows.
    extra = [
        ("pl", "cml", 0, 40, 50, 4001, 61001),  # base train: will get LOW UTMOS=1.2
        ("pl", "cml", 1, 40, 50, 4001, 61002),  # interleaved val row (NOT in train_row_idx!)
        ("pl", "cml", 0, 40, 50, 4001, 61003),  # base train: will get HIGH UTMOS=4.6
        ("pl", "cml", 0, 40, 50, 4001, 9910001),  # appended v5.2 row -> neutral 1.0
        ("en", "vctk", 0, 40, 50, 4002, 9910002),  # appended v5.2 row -> neutral 1.0
    ]
    cache = _build_synthetic_disk_cache(tmp_path / "c_compact", sources=["hifitts2", "cml", "vctk"], extra_specs=extra)
    orig_shares = cache.shares.copy()
    n = len(cache.a["frames"])
    # Base v5 slice excludes the final 2 appended v5.2 rows.
    base_end = n - 2
    train_row_idx = np.flatnonzero(cache.a["split"][:base_end] == 0).astype(np.int32)
    m = len(train_row_idx)
    assert m < base_end  # interleaved validation rows exist!

    i_lo = int(np.flatnonzero(cache.a["db_id"] == 61001)[0])
    i_val = int(np.flatnonzero(cache.a["db_id"] == 61002)[0])
    i_hi = int(np.flatnonzero(cache.a["db_id"] == 61003)[0])
    i_app_pl = int(np.flatnonzero(cache.a["db_id"] == 9910001)[0])

    # Build compact-order scores (length m, NOT global length n!).
    pred_utmos = np.full(m, 3.0, dtype=np.float16)
    pred_snr = np.full(m, 20.0, dtype=np.float16)
    valid_mask = np.ones(m, dtype=bool)

    c_lo = int(np.searchsorted(train_row_idx, i_lo))
    c_hi = int(np.searchsorted(train_row_idx, i_hi))
    assert train_row_idx[c_lo] == i_lo and train_row_idx[c_hi] == i_hi
    pred_utmos[c_lo] = 1.2
    pred_utmos[c_hi] = 4.6

    # 1) Fail-closed if total_train_rows is present WITHOUT sibling train_row_idx.npy!
    q_no_map = tmp_path / "no_map" / "clip_quality_v52.npz"
    q_no_map.parent.mkdir()
    np.savez(
        q_no_map,
        pred_utmos=pred_utmos,
        pred_snr=pred_snr,
        valid_mask=valid_mask,
        total_train_rows=np.int64(m),
    )
    with pytest.raises(ValueError, match="compact training order"):
        apply_clip_quality_weights(cache, q_no_map, strength=1.0)

    # 2) Fail-closed if train_row_idx.npy is misaligned (points to val row or shifted)!
    bad_dir = tmp_path / "bad_map"
    bad_dir.mkdir()
    q_bad = bad_dir / "clip_quality_v52.npz"
    np.savez(q_bad, pred_utmos=pred_utmos, pred_snr=pred_snr, valid_mask=valid_mask, total_train_rows=np.int64(m))
    bad_idx = train_row_idx.copy()
    bad_idx[-1] = i_val  # points to val row!
    np.save(bad_dir / "train_row_idx.npy", bad_idx)
    with pytest.raises(ValueError, match="non-training rows"):
        apply_clip_quality_weights(cache, q_bad, strength=1.0)

    # Shifted train_row_idx (still all train rows, skipping row 0 -> includes appended row!) fails closed!
    shifted_idx = np.flatnonzero(cache.a["split"] == 0)[1 : m + 1].astype(np.int32)
    np.save(bad_dir / "train_row_idx.npy", shifted_idx)
    with pytest.raises(ValueError, match="alignment mismatch"):
        apply_clip_quality_weights(cache, q_bad, strength=1.0)

    # 3) Valid sibling train_row_idx.npy auto-detected and scatters onto exact global indices!
    ok_dir = tmp_path / "ok_map"
    ok_dir.mkdir()
    q_ok = ok_dir / "clip_quality_v52.npz"
    np.savez(q_ok, pred_utmos=pred_utmos, pred_snr=pred_snr, valid_mask=valid_mask, total_train_rows=np.int64(m))
    np.save(ok_dir / "train_row_idx.npy", train_row_idx)

    rep = apply_clip_quality_weights(cache, q_ok, strength=1.0, min_mult=0.25, max_mult=2.0)
    assert rep["enabled"] is True
    assert rep["scored_rows"] == m
    assert rep["neutral_appended_rows"] == 2
    assert rep["mapping_source"] == str(ok_dir / "train_row_idx.npy")

    # High-UTMOS Polish row strictly outweighs neutral appended Polish row, which strictly outweighs low-UTMOS row!
    assert cache.weights[i_hi] > cache.weights[i_app_pl] > cache.weights[i_lo]

    # Exact language-share conservation across all 25 languages!
    train = cache.a["split"] == 0
    for li, lang in enumerate(LANGUAGES):
        m_tr = (cache.a["language"] == li) & train
        assert float(np.sum(cache.weights[m_tr] * cache.a["frames"][m_tr])) == pytest.approx(
            orig_shares[li], rel=1e-11
        )


def test_native_mini_v52_configs_resolution_and_mini15_pipeline(tmp_path: Path):
    """Verify Native Mini 1.1 v5.2 configs + mini15 pretrain/anneal v5.2 pipeline invariants."""
    from pocket_tts.utils.config import load_config
    from pokka.train_lib.distill_mini import MINI_V5_LANGUAGES, prune_zero_weight_groups

    # 1) Pretrain Native Mini v5.2 YAML resolution
    p_pre = pretrain.build_arg_parser()
    o_pre = p_pre.parse_args(
        [
            "--run",
            "/tmp/mini-v52-pre",
            "--config",
            str(REPO_ROOT / "training/configs/pretrain_mini_native_v52.yaml"),
            "--language-set",
            "mini15",
        ]
    )
    a_pre = pretrain.resolve_train_args(o_pre, world_size=4)
    assert a_pre.model_config == "training/configs/model_mini_12l_native_v2.yaml"
    assert a_pre.max_steps == 400000
    assert a_pre.data_root == "data/pokka-dataset-v52-globe"
    assert a_pre.frame_budget == 65536
    assert a_pre.eos_pos_weight == pytest.approx(8.0)
    assert a_pre.voice_lead_prob == pytest.approx(0.15)
    assert a_pre.voice_lead_max_frames == 8
    assert a_pre.stitch_prob == pytest.approx(0.15)
    assert a_pre.clip_quality_strength == pytest.approx(0.0)
    assert a_pre.lang_source_weights["en"]["globe-v2"] == pytest.approx(1.5)
    assert a_pre.lang_source_max_share["en"]["globe-v2"] == pytest.approx(0.12)
    assert a_pre.lang_source_weights["ar"]["sada22-msa"] == 0.0
    assert a_pre.lang_source_max_share["fa"]["mana-tts"] == pytest.approx(0.25)
    assert a_pre.lang_source_max_share["uk"]["opentts-oleksa"] == pytest.approx(0.15)
    assert a_pre.lang_source_max_share["uk"]["opentts-tetiana"] == pytest.approx(0.15)
    assert set(a_pre.lang_source_weights).issubset(set(MINI_V5_LANGUAGES))
    assert set(a_pre.lang_source_max_share).issubset(set(MINI_V5_LANGUAGES))

    mcfg = load_config(REPO_ROOT / a_pre.model_config)
    assert mcfg.flow_lm.z_dim is None
    assert mcfg.flow_lm.transformer.rotary_dim_fraction == pytest.approx(1.0)
    assert mcfg.flow_lm.transformer.d_model == 640
    assert mcfg.flow_lm.transformer.num_layers == 12

    # 2) Anneal Native Mini v5.2 YAML resolution
    p_ann = anneal.build_arg_parser()
    o_ann = p_ann.parse_args(
        [
            "--run",
            "/tmp/mini-v52-ann",
            "--init-from",
            "/tmp/fake.pt",
            "--config",
            str(REPO_ROOT / "training/configs/anneal_mini_native_v52.yaml"),
            "--language-set",
            "mini15",
        ]
    )
    a_ann = anneal.resolve_anneal_args(o_ann, world_size=4)
    assert a_ann.model_config == "training/configs/model_mini_12l_native_v2.yaml"
    assert a_ann.max_steps == 20000
    assert a_ann.stitch_prob == pytest.approx(0.0)
    assert a_ann.eos_pos_weight == pytest.approx(8.0)
    assert a_ann.clip_quality_strength == pytest.approx(1.0)
    assert a_ann.lang_source_weights["en"]["vctk"] == pytest.approx(2.5)
    assert a_ann.lang_source_weights["ar"]["sada22-msa"] == 0.0
    assert a_ann.lang_source_max_share["fa"]["mana-tts"] == pytest.approx(0.25)
    assert len(normalize_exclude_paths(a_ann.exclude_ids)) == 3

    # 3) Run mini15 anneal + v5.2 controls (including compact clip_quality + caps + quarantine) on synthetic cache
    sources = ["hifitts2", "cml", "mana-tts", "opentts-oleksa", "opentts-tetiana", "sada22-msa", "vctk"]
    extra = [
        ("fa", "mana-tts", 0, 120, 50, 7001, 71001),
        ("fa", "cml", 0, 50, 50, 7002, 71002),
        ("uk", "opentts-oleksa", 0, 120, 50, 7003, 71003),
        ("uk", "opentts-tetiana", 0, 120, 50, 7004, 71004),
        ("uk", "cml", 0, 50, 50, 7005, 71005),
        ("ar", "sada22-msa", 0, 60, 50, 7006, 71006),
        ("en", "vctk", 0, 50, 50, 7007, 9971007),  # appended unscored v5.2 row
    ]
    cache = _build_synthetic_disk_cache(tmp_path / "mini15_c", sources=sources, extra_specs=extra)
    n = len(cache.a["frames"])
    base_train_idx = np.flatnonzero(cache.a["split"][: n - 1] == 0).astype(np.int32)
    q_dir = tmp_path / "mini15_q"
    q_dir.mkdir()
    np.save(q_dir / "train_row_idx.npy", base_train_idx)
    np.savez(
        q_dir / "clip_quality_v52.npz",
        pred_utmos=np.linspace(2.2, 4.4, len(base_train_idx), dtype=np.float16),
        pred_snr=np.linspace(12.0, 28.0, len(base_train_idx), dtype=np.float16),
        valid_mask=np.ones(len(base_train_idx), dtype=bool),
        total_train_rows=np.int64(len(base_train_idx)),
    )

    active_langs, _ = anneal.apply_anneal_language_set(
        cache, "mini15", temp_alpha=0.6, min_vf_frames=40, min_vf_penalty=0.25
    )
    assert active_langs == list(MINI_V5_LANGUAGES)
    expected_shares = cache.shares.copy()

    a_ann.exclude_ids = None
    a_ann.reference_blocklist = None
    a_ann.reference_masks = None
    a_ann.target_trim_path = None
    a_ann.clip_quality_path = str(q_dir / "clip_quality_v52.npz")

    controls = apply_v52_cache_controls(
        cache,
        a_ann,
        active_languages=active_langs,
        is_main=True,
        flat_source_weights=anneal.CLEAN_SOURCE_WEIGHTS,
        min_vf_frames=40,
        min_vf_penalty=0.25,
        log_prefix="MINI15_TEST",
    )
    sampler = build_v52_train_sampler(
        cache,
        seed=470,
        rank=0,
        args=a_ann,
        controls=controls,
        text_dropout=0.0,
        voice_dropout=0.0,
    )
    prune_zero_weight_groups(sampler)

    # All 10 non-mini languages remain EXACTLY 0.0; all 15 Shared-15 languages conserve exact shares!
    train = cache.a["split"] == 0
    mini_set = set(MINI_V5_LANGUAGES)
    for li, lang in enumerate(LANGUAGES):
        m_tr = (cache.a["language"] == li) & train
        delivered = float(np.sum(cache.weights[m_tr] * cache.a["frames"][m_tr]))
        if lang in mini_set:
            assert delivered == pytest.approx(expected_shares[li], rel=1e-11), lang
        else:
            assert delivered == 0.0, f"Non-mini language {lang} leaked weight {delivered}"

    # Single-speaker caps and quarantine hold under mini15 + clip_quality!
    shares_after = compute_source_shares_by_lang(cache, languages=["fa", "uk", "ar"])
    assert shares_after["fa"]["mana-tts"] == pytest.approx(0.25, abs=1e-9)
    assert shares_after["uk"]["opentts-oleksa"] == pytest.approx(0.15, abs=1e-9)
    assert shares_after["uk"]["opentts-tetiana"] == pytest.approx(0.15, abs=1e-9)
    assert shares_after["ar"].get("sada22-msa", 0.0) == 0.0

    # Drawn batches contain exclusively Shared-15 languages.
    mini_indices = {LANGUAGES.index(l) for l in MINI_V5_LANGUAGES}
    for _ in range(5):
        plan = sampler.prepare(12, pin=False)
        langs_drawn = set(cache.a["language"][plan["ids"]].tolist())
        assert langs_drawn.issubset(mini_indices)


def test_distill_b1_v52_resolution_and_full_rope_models():
    """Verify distill_b1.py resolves 1.0 defaults cleanly, loads v5.2 controls, and runs Full RoPE Mini."""
    from pokka.train_lib import distill_b1

    parser = distill_b1.build_arg_parser()

    # 1) Pokka 1.0 defaults remain 100% untouched.
    opts_v10 = parser.parse_args(
        ["--run", "/tmp/b1-v10", "--teacher-weights", "/tmp/t.safetensors"]
    )
    args_v10 = distill_b1.resolve_distill_args(opts_v10, world_size=4)
    assert args_v10.model_config == "training/configs/model_421m.yaml"
    assert opts_v10.model_config == "training/configs/model_421m.yaml"
    assert args_v10.exclude_ids is None
    assert args_v10.reference_blocklist is None
    assert args_v10.reference_masks is None
    assert args_v10.target_trim_path is None
    assert args_v10.lang_source_weights == {}
    assert args_v10.lang_source_max_share == {}
    assert args_v10.clip_quality_path is None
    assert args_v10.clip_quality_strength == 0.0

    # 2) Flagship 1.1 v5.2 config auto-selects Full RoPE model_421m_v51.yaml + all v5.2 controls.
    opts_f52 = parser.parse_args(
        [
            "--run",
            "/tmp/b1-f52",
            "--teacher-weights",
            "/tmp/t.safetensors",
            "--config",
            str(REPO_ROOT / "training/configs/anneal_421m_v52.yaml"),
        ]
    )
    args_f52 = distill_b1.resolve_distill_args(opts_f52, world_size=4)
    assert args_f52.model_config == "training/configs/model_421m_v51.yaml"
    assert args_f52.stitch_prob == 0.0
    assert len(normalize_exclude_paths(args_f52.exclude_ids)) == 3
    assert args_f52.reference_blocklist == "outputs/data-audit-v52/reference-blocklist.csv"
    assert args_f52.reference_masks == "outputs/data-audit-v52/reference-masks.json"
    assert args_f52.target_trim_path == "scratch/data-audit-v52/target_trim_v52.npz"
    assert args_f52.clip_quality_strength == pytest.approx(1.0)
    assert args_f52.lang_source_weights["ur"]["worldspeech"] == 0.0

    # 3) Native Mini 1.1 v5.2 config auto-selects model_mini_12l_native_v2.yaml + CLI overrides work.
    opts_m52 = parser.parse_args(
        [
            "--run",
            "/tmp/b1-m52",
            "--teacher-weights",
            "/tmp/t.safetensors",
            "--config",
            str(REPO_ROOT / "training/configs/anneal_mini_native_v52.yaml"),
            "--language-set",
            "mini15",
            "--clip-quality-strength",
            "0.5",
        ]
    )
    args_m52 = distill_b1.resolve_distill_args(opts_m52, world_size=4)
    assert args_m52.model_config == "training/configs/model_mini_12l_native_v2.yaml"
    assert args_m52.clip_quality_strength == pytest.approx(0.5)
    assert opts_m52.clip_quality_strength == pytest.approx(0.5)
    assert args_m52.lang_source_max_share["fa"]["mana-tts"] == pytest.approx(0.25)

    # 4) Full RoPE Native Mini B=1 distill forward + backward check (no z_proj, rotary_dim=64).
    torch.manual_seed(7)
    args_m52.input_latent_noise_std = 0.0
    model, _mimi, cfg = distill_b1.build_v5_b1_distill_models(
        REPO_ROOT / "training/configs/model_mini_12l_native_v2.yaml",
        None,
        args_m52,
        cfg_coef=1.9,
        eos_distill_weight=0.02,
        load_mimi_weights=False,
    )
    assert cfg.flow_lm.z_dim is None
    assert cfg.flow_lm.transformer.rotary_dim_fraction == pytest.approx(1.0)
    assert model.flow_lm.z_proj is None
    assert model.flow_lm.transformer.layers[0].self_attn.rope.rotary_dim == 64
    assert model.distill_teacher.transformer.layers[0].self_attn.rope.rotary_dim == 64

    model.train()
    z = torch.randn(2, 8, 32)
    mask = torch.ones(2, 8, dtype=torch.bool)
    texts = [torch.tensor([1, 2, 3, 4]), torch.tensor([1, 5, 6])]
    voice = torch.randn(2, 6, 32)
    counts = torch.tensor([6, 4])
    loss, metrics = model(z, mask, texts, voice, num_voice_prompt_frames=counts)
    assert torch.isfinite(loss)
    assert torch.isfinite(metrics["distill_mse"]) and torch.isfinite(metrics["eos_mse"])
    loss.backward()
    assert model.flow_lm.flow_net.cond_embed.weight.grad is None
    assert model.flow_lm.out_eos.weight.grad is None
    assert model.flow_lm.transformer.layers[0].norm1_post.weight.grad is not None


def test_sweep_cfg_native_mini_full_rope_and_best_cfg_selection(tmp_path: Path):
    """Verify post-training/sweep_cfg.py loads Native Mini Full RoPE (z_proj=None) & writes best_cfg.json."""
    import importlib.util
    import safetensors.torch
    import yaml
    from pocket_tts.models.flow_lm import FlowLMModel
    from pocket_tts.models.mimi import build_mimi
    from pocket_tts.utils.config import load_config
    from pokka.vocoder.models import build_vocoder_v2

    spec = importlib.util.spec_from_file_location(
        "pokka_sweep_cfg_mod", REPO_ROOT / "post-training/sweep_cfg.py"
    )
    assert spec is not None and spec.loader is not None
    sweep_cfg = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(sweep_cfg)

    # 1) Build synthetic Native Mini 1.1 checkpoint (Full RoPE 1.0, z_proj=None, speaker_proj_weight)
    #    using a tiny 2-layer YAML derivative of model_mini_12l_native_v2.yaml for fast CPU test.
    raw_cfg = yaml.safe_load((REPO_ROOT / "training/configs/model_mini_12l_native_v2.yaml").read_text())
    assert raw_cfg["flow_lm"]["transformer"]["rotary_dim_fraction"] == 1.0
    assert raw_cfg["flow_lm"].get("z_dim") is None
    raw_cfg["flow_lm"]["transformer"]["num_layers"] = 2
    raw_cfg["flow_lm"]["transformer"]["d_model"] = 128
    raw_cfg["flow_lm"]["transformer"]["dim_feedforward"] = 256
    raw_cfg["flow_lm"]["transformer"]["num_heads"] = 2
    raw_cfg["flow_lm"]["transformer"]["num_kv_heads"] = 1
    raw_cfg["flow_lm"]["lookup_table"]["dim"] = 128
    raw_cfg["flow_lm"]["flow"]["dim"] = 64
    raw_cfg["flow_lm"]["flow"]["depth"] = 2
    tiny_yaml = tmp_path / "mini_v2_tiny.yaml"
    tiny_yaml.write_text(yaml.safe_dump(raw_cfg))

    cfg = load_config(tiny_yaml)
    fl = FlowLMModel.from_pydantic_config(cfg.flow_lm, latent_dim=32, insert_bos_before_voice=True)
    fl.speaker_proj_weight = torch.nn.Parameter(torch.zeros((128, 32), dtype=torch.float32))
    mimi = build_mimi(cfg.mimi)

    ckpt_path = tmp_path / "mini_anneal.safetensors"
    state = {f"flow_lm.{k}": v.detach().cpu() for k, v in fl.state_dict().items()}
    state.update({f"mimi.{k}": v.detach().cpu() for k, v in mimi.state_dict().items()})
    safetensors.torch.save_file(state, str(ckpt_path))

    vocos = build_vocoder_v2(dim=64, num_layers=2, block_right_pads=[1, 0])
    vocos_path = tmp_path / "vocos_tiny.safetensors"
    safetensors.torch.save_file(
        {f"vocos.{k}": v.detach().cpu() for k, v in vocos.state_dict().items()},
        str(vocos_path),
        metadata={"config_json": json.dumps(vocos.config_dict())},
    )

    fl_l, mimi_l, vocos_l, cfg_l = sweep_cfg.load_sweep_models(
        ckpt_path, tiny_yaml, vocos_path, torch.device("cpu")
    )
    assert fl_l.z_proj is None
    assert cfg_l.flow_lm.transformer.rotary_dim_fraction == pytest.approx(1.0)
    assert fl_l.transformer.layers[0].self_attn.rope.rotary_dim == 64

    voice_lat = torch.randn(10, 32)
    for cfg_val in (1.7, 1.9):
        wav, info = sweep_cfg._generate_pt(
            fl_l,
            vocos_l,
            [1, 10, 20, 30],
            voice_lat,
            cfg_coef=cfg_val,
            temp=0.3,
            eos_threshold=100.0,  # force exact max_steps=8 for deterministic length check
            max_steps=8,
            seed=470,
            prefix_lm=True,
            device=torch.device("cpu"),
        )
        assert info["frames"] == 8
        assert wav.shape == (8 * 1920,)
        assert np.isfinite(wav).all()

    # 2) Verify select_best_cfg ranking & tie-breaking
    entries = [
        {"cfg": 1.5, "utmos": 3.8, "spk_cos": 0.72, "cer": 0.14, "hit_cap": False, "seconds": 3.0},
        {"cfg": 1.7, "utmos": 4.1, "spk_cos": 0.78, "cer": 0.06, "hit_cap": False, "seconds": 3.1},
        {"cfg": 1.9, "utmos": 4.2, "spk_cos": 0.80, "cer": 0.04, "hit_cap": False, "seconds": 3.0},
        {"cfg": 2.1, "utmos": 4.0, "spk_cos": 0.81, "cer": 0.05, "hit_cap": True, "seconds": 24.0},
    ]
    sel = sweep_cfg.select_best_cfg(entries, [1.5, 1.7, 1.9, 2.1])
    assert sel["best_cfg"] == pytest.approx(1.9)
    assert set(sel["scores"].keys()) == {"1.5", "1.7", "1.9", "2.1"}
    assert sel["scores"]["1.9"]["composite"] > sel["scores"]["1.7"]["composite"]
    assert sel["scores"]["1.9"]["composite"] > sel["scores"]["2.1"]["composite"]



