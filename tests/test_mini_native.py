"""Unit tests for Native Pokka Mini 12L (no z_proj) pretraining, mini15 filtering, and MLX/Rust CPU compatibility."""

from __future__ import annotations

import json
import math
from pathlib import Path

import numpy as np
import pytest
import torch
from safetensors.torch import save_file
from training.checkpointing import export_pocket_safetensors
from training.modules.builders import build_models

from pokka.constants import (
    LANGUAGES,
    V5_ASSETS_DIR,
    V5_FRONTEND_PIN_PATH,
    V5_TOKENIZER_PATH,
    VARIETIES,
    VARIETY_TO_IDX,
)
from pokka.data.cache import Cache, Sampler
from pokka.train_lib.distill_mini import (
    MINI_V5_LANGUAGES,
    MINI_V5_LANG_INDICES,
    compute_mini_v5_shares,
    prune_zero_weight_groups,
)
from pokka.train_lib.pretrain import (
    apply_pretrain_language_set,
    build_arg_parser,
    load_args,
    resolve_train_args,
    validation_plans,
)


def _make_synthetic_v5_cache(root: Path) -> Cache:
    """Create a tiny valid V5_ROOT cache covering all 25 languages, train+val splits, and multiple sources."""
    root.mkdir(parents=True, exist_ok=True)
    sources = ["hifitts2", "commonvoice17", "mosel_voxpopuli"]

    # Build 4 clips per language: 2 train (1 hifitts2, 1 commonvoice17) + 2 val (with varieties where applicable).
    shard_latents = []
    shard_latent_offsets = [0]
    shard_voices = []
    shard_voice_offsets = [0]
    shard_sums = []
    shard_sumsqs = []

    tokens_list = []
    token_offsets = [0]

    frames_arr = []
    voice_frames_arr = []
    token_length_arr = []
    lang_arr = []
    variety_arr = []
    split_arr = []
    source_arr = []
    shard_arr = []
    local_idx_arr = []
    token_idx_arr = []
    voice_key_arr = []
    duration_arr = []

    var_by_lang = {
        "en": [VARIETY_TO_IDX["en-US"], VARIETY_TO_IDX["en-GB"], VARIETY_TO_IDX["en-AU"]],
        "pt": [VARIETY_TO_IDX["pt-BR"], VARIETY_TO_IDX["pt-PT"]],
        "ar": [VARIETY_TO_IDX["ar-MSA"]],
    }

    rng = np.random.default_rng(1234)
    row_i = 0
    for lang_idx, lang in enumerate(LANGUAGES):
        # Varying durations across languages so temperature sampling is non-trivial.
        base_frames = 20 + (lang_idx % 5) * 10
        v_choices = var_by_lang.get(lang, [0])
        specs = [
            # (split, src_idx, frames, voice_frames, variety)
            (0, 0, base_frames, 30, v_choices[0]),
            (0, 1, base_frames, 20, v_choices[-1]),
            (0, 2, base_frames, 50, 0),
        ]
        for v in v_choices:
            specs.append((1, 0, base_frames, 50, v))
        if 0 not in v_choices:
            specs.append((1, 0, base_frames, 50, 0))

        for split, src_idx, n_frames, n_vframes, var_idx in specs:
            lat = rng.standard_normal((n_frames, 32)).astype(np.float32) * 0.2
            voice = rng.standard_normal((n_vframes, 32)).astype(np.float32) * 0.2
            shard_latents.append(lat)
            shard_latent_offsets.append(shard_latent_offsets[-1] + n_frames)
            shard_voices.append(voice)
            shard_voice_offsets.append(shard_voice_offsets[-1] + n_vframes)
            shard_sums.append(lat.sum(axis=0))
            shard_sumsqs.append((lat**2).sum(axis=0))

            toks = np.array([10 + lang_idx, 100 + (row_i % 50), 200], dtype=np.int32)
            tokens_list.append(toks)
            token_offsets.append(token_offsets[-1] + len(toks))

            frames_arr.append(n_frames)
            voice_frames_arr.append(n_vframes)
            token_length_arr.append(len(toks))
            lang_arr.append(lang_idx)
            variety_arr.append(var_idx)
            split_arr.append(split)
            source_arr.append(src_idx)
            shard_arr.append(0)
            local_idx_arr.append(row_i)
            token_idx_arr.append(row_i)
            voice_key_arr.append(1000 + lang_idx)
            duration_arr.append(n_frames / 12.5)
            row_i += 1

    shard_path = root / "shard_000.safetensors"
    save_file(
        {
            "latent": torch.from_numpy(np.concatenate(shard_latents, axis=0)),
            "latent_offsets": torch.tensor(shard_latent_offsets, dtype=torch.int64),
            "voice": torch.from_numpy(np.concatenate(shard_voices, axis=0)),
            "voice_offsets": torch.tensor(shard_voice_offsets, dtype=torch.int64),
            "sum": torch.from_numpy(np.stack(shard_sums, axis=0)),
            "sumsq": torch.from_numpy(np.stack(shard_sumsqs, axis=0)),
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
    n = row_i
    np.savez(
        root / "index.npz",
        frames=np.array(frames_arr, dtype=np.int32),
        voice_frames=np.array(voice_frames_arr, dtype=np.int32),
        token_length=np.array(token_length_arr, dtype=np.int32),
        language=np.array(lang_arr, dtype=np.int32),
        variety=np.array(variety_arr, dtype=np.int32),
        split=np.array(split_arr, dtype=np.int32),
        source=np.array(source_arr, dtype=np.int32),
        shard=np.array(shard_arr, dtype=np.int32),
        local_idx=np.array(local_idx_arr, dtype=np.int32),
        token_idx=np.array(token_idx_arr, dtype=np.int32),
        voice_key=np.array(voice_key_arr, dtype=np.int32),
        origin=np.arange(n, dtype=np.int64),
        start=np.zeros(n, dtype=np.float32),
        duration=np.array(duration_arr, dtype=np.float32),
        en_span_idx=np.full(n, -1, dtype=np.int32),
        fr_span_idx=np.full(n, -1, dtype=np.int32),
        ru_span_idx=np.full(n, -1, dtype=np.int32),
        ar_vocalized_idx=np.full(n, -1, dtype=np.int32),
    )
    catalog = {
        "languages": list(LANGUAGES),
        "sources": sources,
        "shards": [{"path": str(shard_path)}],
        "frontend": {
            "tokenizer_path": str(V5_TOKENIZER_PATH),
            "lang_token_ids": {lang: 12000 + i for i, lang in enumerate(LANGUAGES)},
            "variety_token_ids": {v: 12050 + i for i, v in enumerate(VARIETIES)},
        },
    }
    (root / "catalog.json").write_text(json.dumps(catalog))
    return Cache(root, load_workers=1, use_mmap=False, prewarm_page_cache=False, temp_alpha=0.6)


def test_native_mini_architecture_and_params(mimi_weights_path: str):
    args = load_args("training/configs/pretrain_mini_native.yaml")
    assert args.model_config == "training/configs/model_mini_12l_native.yaml"
    assert args.max_steps == 250000
    assert args.batch_size == 128
    assert args.optim.type == "muon"
    assert args.optim.lr == pytest.approx(0.00035)
    assert args.optim.muon_lr == pytest.approx(0.0085)
    assert args.optim.warmup_steps == 1500
    assert args.optim.lr_min_ratio == pytest.approx(0.05)
    assert args.ema_decay == pytest.approx(0.999)
    assert args.text_dropout == pytest.approx(0.2)
    assert args.voice_dropout == pytest.approx(0.1)
    assert args.input_latent_noise_std == pytest.approx(0.15)
    assert args.stitch_prob == pytest.approx(0.15)
    assert args.compile is True

    args.model_overrides = {**(args.model_overrides or {}), "weights_path": mimi_weights_path}
    model, _mimi, cfg = build_models(args)
    fl = model.flow_lm
    assert cfg.flow_lm.z_dim is None
    assert fl.z_proj is None
    assert not any("z_proj" in k for k in model.state_dict())
    assert tuple(fl.out_eos.weight.shape) == (1, 640)
    assert tuple(fl.flow_net.cond_embed.weight.shape) == (768, 640)

    flow_lm_params = sum(p.numel() for p in fl.parameters())
    trainable_params = sum(p.numel() for p in model.parameters() if p.requires_grad)
    assert flow_lm_params == 89_834_583
    assert trainable_params == 89_836_824


def test_native_mini_forward_backward_finite(mimi_weights_path: str):
    torch.manual_seed(42)
    args = load_args("training/configs/pretrain_mini_native.yaml")
    args.model_overrides = {**(args.model_overrides or {}), "weights_path": mimi_weights_path}
    model, _mimi, _ = build_models(args)
    model.train()

    B, T, L, V = 2, 16, 32, 8
    z = torch.randn(B, T, L)
    mask = torch.ones(B, T, dtype=torch.bool)
    texts = [
        torch.tensor([1, 2, 3, 4], dtype=torch.long),
        torch.tensor([1, 5, 6], dtype=torch.long),
    ]
    voice = torch.randn(B, V, L)
    counts = torch.tensor([V, V], dtype=torch.long)

    loss, metrics = model(z, mask, texts, voice, update_stats=False, num_voice_prompt_frames=counts)
    assert torch.isfinite(loss)
    assert math.isfinite(float(metrics["flow_loss"]))
    assert math.isfinite(float(metrics["eos_loss"]))

    loss.backward()
    assert model.flow_lm.out_eos.weight.grad is not None
    assert model.flow_lm.flow_net.cond_embed.weight.grad is not None
    grad_count = 0
    for name, p in model.named_parameters():
        if p.requires_grad and p.grad is not None:
            assert torch.isfinite(p.grad).all(), f"Nonfinite gradient on {name}"
            grad_count += 1
    assert grad_count >= 200


def test_cli_config_and_overrides_resolution():
    parser = build_arg_parser()

    # Default pretrain.yaml (all25) remains untouched.
    opts_default = parser.parse_args(["--run", "/tmp/test-run"])
    args_default = resolve_train_args(opts_default, world_size=4)
    assert opts_default.language_set == "all25"
    assert args_default.model_config == "training/configs/model_421m.yaml"
    assert args_default.optim.lr == pytest.approx(0.00028)
    assert args_default.optim.muon_lr == pytest.approx(0.007)
    assert args_default.max_steps == 485000
    assert args_default.batch_size == 128

    # Native Mini config loads its own hyperparameters cleanly without CLI overwrite.
    opts_native = parser.parse_args(
        [
            "--run",
            "/tmp/test-native",
            "--config",
            "training/configs/pretrain_mini_native.yaml",
            "--language-set",
            "mini15",
        ]
    )
    args_native = resolve_train_args(opts_native, world_size=4)
    assert opts_native.language_set == "mini15"
    assert args_native.model_config == "training/configs/model_mini_12l_native.yaml"
    assert args_native.optim.lr == pytest.approx(0.00035)
    assert args_native.optim.muon_lr == pytest.approx(0.0085)
    assert args_native.max_steps == 250000
    assert args_native.batch_size == 128

    # 2-GPU grad accumulation preserves effective global batch_size=128.
    opts_2gpu = parser.parse_args(
        [
            "--run",
            "/tmp/test-native-2gpu",
            "--config",
            "training/configs/pretrain_mini_native.yaml",
            "--local-batch-size",
            "32",
            "--grad-accum-steps",
            "2",
        ]
    )
    args_2gpu = resolve_train_args(opts_2gpu, world_size=2)
    assert args_2gpu.grad_accum_steps == 2
    assert args_2gpu.batch_size == 128


def test_mini15_language_filter_pruning_and_all25_untouched(tmp_path: Path):
    cache = _make_synthetic_v5_cache(tmp_path / "v5_cache")
    orig_weights = cache.weights.copy()
    orig_shares = cache.shares.copy()

    # all25 must be a strict no-op.
    langs_25 = apply_pretrain_language_set(cache, "all25", temp_alpha=0.6)
    assert langs_25 == list(LANGUAGES)
    np.testing.assert_array_equal(cache.weights, orig_weights)
    np.testing.assert_array_equal(cache.shares, orig_shares)

    # mini15 restricts weights and shares strictly to MINI_V5_LANGUAGES.
    langs_15 = apply_pretrain_language_set(cache, "mini15", temp_alpha=0.6)
    assert langs_15 == list(MINI_V5_LANGUAGES)
    assert len(langs_15) == 15

    mini_mask = np.isin(cache.a["language"], MINI_V5_LANG_INDICES)
    assert np.all(cache.weights[~mini_mask] == 0.0)
    assert np.all(cache.weights[mini_mask] > 0.0)
    assert np.isclose(cache.shares.sum(), 1.0)
    for idx, lang in enumerate(LANGUAGES):
        if lang in MINI_V5_LANGUAGES:
            assert cache.shares[idx] > 0.0
        else:
            assert cache.shares[idx] == 0.0

    # Verify exact temperature shares (temp_alpha=0.6, en_boost=1.20) and NO CLEAN_SOURCE_WEIGHTS downweighting.
    train_mask = (cache.a["split"] == 0) & mini_mask
    hours_by_lang = {
        lang: float(cache.a["frames"][(cache.a["language"] == LANGUAGES.index(lang)) & train_mask].sum()) / 45000.0
        for lang in MINI_V5_LANGUAGES
    }
    expected_shares = compute_mini_v5_shares(hours_by_lang, languages=MINI_V5_LANGUAGES, alpha=0.6, en_boost=1.20)
    for lang, exp_s in zip(MINI_V5_LANGUAGES, expected_shares, strict=True):
        assert cache.shares[LANGUAGES.index(lang)] == pytest.approx(exp_s, rel=1e-9)

    # Within English train rows, hifitts2 (src=0, vf=30) and commonvoice17 (src=1, vf=20)
    # must have IDENTICAL weights (no CLEAN_SOURCE_WEIGHTS and no min_vf_penalty in pretraining).
    en_idx = LANGUAGES.index("en")
    en_hifi = np.flatnonzero((cache.a["language"] == en_idx) & (cache.a["split"] == 0) & (cache.a["source"] == 0))
    en_cv = np.flatnonzero((cache.a["language"] == en_idx) & (cache.a["split"] == 0) & (cache.a["source"] == 1))
    assert cache.weights[en_hifi[0]] == pytest.approx(cache.weights[en_cv[0]], rel=1e-12)

    # Pruned sampler can never draw excluded languages.
    sampler = Sampler(cache, seed=470, split=0)
    prune_zero_weight_groups(sampler)
    for _b, ids, _cdf in sampler.groups:
        assert np.all(np.isin(cache.a["language"][ids], MINI_V5_LANG_INDICES))
    for _ in range(10):
        ids, _refs, _bucket = sampler.plan(8)
        assert np.all(np.isin(cache.a["language"][ids], MINI_V5_LANG_INDICES))

    # Validation plans restricted to MINI_V5_LANGUAGES + their varieties.
    plans = validation_plans(cache, batches=1, rank=0, world_size=1, pin=False, languages=langs_15)
    expected_val_keys = set(MINI_V5_LANGUAGES) | {"pt-BR", "pt-PT", "ar-MSA", "en-US", "en-GB", "en-AU"}
    assert set(plans.keys()) == expected_val_keys
    for excluded in set(LANGUAGES) - set(MINI_V5_LANGUAGES):
        assert excluded not in plans


def test_native_mini_export_and_rust_cpu_compatibility(tmp_path: Path):
    from pocket_tts.models.flow_lm import FlowLMModel
    from pocket_tts.models.mimi import build_mimi
    from pocket_tts.utils.config import load_config
    from safetensors.numpy import load_file as load_np

    from pokka._native import PokkaEngine
    from pokka.inference.export import export_bundle
    from pokka.vocoder.models import LookaheadVocosDecoder

    cfg = load_config(Path("training/configs/model_mini_12l_native.yaml"))
    torch.manual_seed(11)
    fl = FlowLMModel.from_pydantic_config(cfg.flow_lm, latent_dim=32, insert_bos_before_voice=True)
    fl.speaker_proj_weight = torch.nn.Parameter(torch.randn(cfg.flow_lm.transformer.d_model, 32) * 0.1)
    mimi = build_mimi(cfg.mimi)

    pt_st = tmp_path / "native_mini.safetensors"
    export_pocket_safetensors(pt_st, fl, mimi, ema=None)

    vocos = LookaheadVocosDecoder(dim=64, num_layers=1, mult=2)
    vocos_cfg = {
        "arch": "vocos",
        "in_dim": 32,
        "dim": 64,
        "num_layers": 1,
        "mult": 2,
        "pre_kernel_size": 3,
        "pre_right_pad": vocos.pre_right_pad,
        "kernel_size": 7,
        "block_right_pads": vocos.block_right_pads,
        "upsample_factor": 8,
        "n_fft": 960,
        "hop_length": 240,
        "istft_lookahead_hops": vocos.istft_lookahead_hops,
        "log_mag_min": -12.0,
        "log_mag_max": 6.0,
    }
    vocos_st = tmp_path / "vocos.safetensors"
    save_file(
        {k: v.detach().cpu().contiguous() for k, v in vocos.state_dict().items()},
        str(vocos_st),
        metadata={"config_json": json.dumps(vocos_cfg)},
    )
    voices_dir = tmp_path / "voices_empty"
    voices_dir.mkdir()

    pkg_dir = export_bundle(
        tmp_path / "native_mini_pkg",
        checkpoint=pt_st,
        mode="q4",
        mimi_fp16=True,
        flow_fp16=False,
        tokenizer_path=V5_TOKENIZER_PATH,
        vocos_path=vocos_st,
        vocos_mode="q8",
        drop_mimi_decoder=True,
        frontend_pin_path=V5_FRONTEND_PIN_PATH,
        frontend_assets_dir=V5_ASSETS_DIR,
        voices_dir=voices_dir,
    )
    cfg = json.loads((pkg_dir / "config.json").read_text())
    weights = load_np(str(pkg_dir / "model.safetensors"))
    assert "flow_lm.z_proj.weight" not in weights
    assert cfg["arch"]["z_dim"] is None
    assert cfg["arch"]["d_model"] == 640
    assert cfg["arch"]["flow_dim"] == 768
    assert weights["flow_lm.out_eos.weight"].shape == (1, 640)
    assert cfg["flow_quantization"] == {"bits": 8, "group_size": 64, "fused_adaln": True}
    assert weights["flow_lm.flow_net.cond_embed.weight"].shape == (768, 160)
    assert weights["flow_lm.flow_net.cond_embed.scales"].shape == (768, 10)
    assert "flow_lm.flow_net.t_const" in weights
    assert "flow_lm.flow_net.fused_adaln.weight" in weights

    # Rust CPU load + 4-step decode via pokka._native (no GPU).
    eng = PokkaEngine(str(pkg_dir), q8_flow=True, load_frontend=False, backend="cpu")
    assert eng.backend == "cpu"
    voice_lat = np.zeros((4, 32), dtype=np.float32)
    pcm, stats = eng.synthesize_with_latents(
        [1, 10, 20], voice_lat, max_steps=4, eos_threshold=100.0
    )
    assert len(pcm) > 0
    assert np.isfinite(pcm).all()
    assert stats["steps"] == 4
