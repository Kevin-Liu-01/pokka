"""CPU unit tests for Native Pokka Mini 12L Stage 2B Annealing and Stage 2C B=1 Self-Distillation."""

from __future__ import annotations

import json
import math
from pathlib import Path

import numpy as np
import pytest
import torch
from safetensors.torch import save_file
from training.checkpointing import EMA, export_pocket_safetensors
from training.modules.builders import build_models

from pokka.constants import LANGUAGES, V5_TOKENIZER_PATH, VARIETIES, VARIETY_TO_IDX
from pokka.data.cache import Cache, Sampler
from pokka.train_lib import anneal as anneal_mod
from pokka.train_lib import distill_b1 as distill_b1_mod
from pokka.train_lib.distill_mini import (
    MINI_V5_LANGUAGES,
    MINI_V5_LANG_INDICES,
    prune_zero_weight_groups,
)
from pokka.train_lib.pretrain import load_args, validation_plans


def _make_synthetic_post_cache(root: Path) -> Cache:
    """Create a tiny valid V5_ROOT cache with clean/noisy sources and short/long voice_frames."""
    root.mkdir(parents=True, exist_ok=True)
    sources = ["cml", "commonvoice17", "lemas"]

    shard_latents, shard_latent_offsets = [], [0]
    shard_voices, shard_voice_offsets = [], [0]
    shard_sums, shard_sumsqs = [], []
    tokens_list, token_offsets = [], [0]

    frames_arr, voice_frames_arr, token_length_arr = [], [], []
    lang_arr, variety_arr, split_arr, source_arr = [], [], [], []
    shard_arr, local_idx_arr, token_idx_arr, voice_key_arr, duration_arr = [], [], [], [], []

    var_by_lang = {
        "en": [VARIETY_TO_IDX["en-US"], VARIETY_TO_IDX["en-GB"], VARIETY_TO_IDX["en-AU"]],
        "pt": [VARIETY_TO_IDX["pt-BR"], VARIETY_TO_IDX["pt-PT"]],
        "ar": [VARIETY_TO_IDX["ar-MSA"]],
    }

    rng = np.random.default_rng(2026)
    row_i = 0
    for lang_idx, lang in enumerate(LANGUAGES):
        base_frames = 24 + (lang_idx % 4) * 8
        v_choices = var_by_lang.get(lang, [0])
        specs = [
            # (split, src_idx, frames, voice_frames, variety)
            (0, 0, base_frames, 50, v_choices[0]),   # cml, vf>=40
            (0, 0, base_frames, 20, v_choices[0]),   # cml, vf<40
            (0, 1, base_frames, 50, v_choices[-1]),  # commonvoice17, vf>=40
            (0, 2, base_frames, 50, 0),              # lemas, vf>=40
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
            voice_key_arr.append(2000 + lang_idx)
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


def test_anneal_mini_native_config_warm_start_and_step(tmp_path: Path, mimi_weights_path: str):
    torch.manual_seed(11)
    parser = anneal_mod.build_arg_parser()

    # Default all25 anneal.yaml remains untouched.
    opts_25 = parser.parse_args(["--run", str(tmp_path / "r25"), "--init-from", "fake.pt"])
    args_25 = anneal_mod.resolve_anneal_args(opts_25, world_size=4)
    assert opts_25.language_set == "all25"
    assert args_25.model_config == "training/configs/model_421m.yaml"
    assert args_25.max_steps == 30000
    assert args_25.optim.lr == pytest.approx(0.000025)
    assert args_25.optim.muon_lr == pytest.approx(0.0006)
    assert args_25.stitch_prob == pytest.approx(0.15)

    # Native Mini anneal config resolves cleanly without CLI overwrite.
    opts_mini = parser.parse_args(
        [
            "--run",
            str(tmp_path / "rmini"),
            "--init-from",
            "fake.pt",
            "--config",
            "training/configs/anneal_mini_native.yaml",
            "--language-set",
            "mini15",
        ]
    )
    args = anneal_mod.resolve_anneal_args(opts_mini, world_size=4)
    assert opts_mini.language_set == "mini15"
    assert args.model_config == "training/configs/model_mini_12l_native.yaml"
    assert args.max_steps == 20000
    assert args.batch_size == 128
    assert args.optim.type == "muon"
    assert args.optim.lr == pytest.approx(0.00003)
    assert args.optim.muon_lr == pytest.approx(0.00075)
    assert args.optim.warmup_steps == 500
    assert args.ema_decay == pytest.approx(0.9985)
    assert args.input_latent_noise_std == pytest.approx(0.10)
    assert args.stitch_prob == pytest.approx(0.0)
    assert args.text_dropout == pytest.approx(0.2)
    assert args.voice_dropout == pytest.approx(0.1)
    assert args.compile is True

    args.model_overrides = {**(args.model_overrides or {}), "weights_path": mimi_weights_path}
    model, mimi, cfg = build_models(args)
    assert cfg.flow_lm.z_dim is None
    assert model.flow_lm.z_proj is None
    assert not any("z_proj" in k for k in model.state_dict())

    # Test warm-start from both .pt (with EMA overlay) and .safetensors.
    ema = EMA(model, args.ema_decay)
    pt_ckpt = tmp_path / "stage2a_latest.pt"
    torch.save({"step": 250000, "model": model.state_dict(), "ema": ema.state_dict()}, pt_ckpt)
    src_step = anneal_mod.load_warm_start_weights(model, ema, pt_ckpt, init_from_ema=True)
    assert src_step == 250000

    st_ckpt = tmp_path / "milestone_00250000.safetensors"
    export_pocket_safetensors(st_ckpt, model.flow_lm, mimi, ema)
    assert anneal_mod.load_warm_start_weights(model, None, st_ckpt, init_from_ema=True) is None

    # One CPU forward + backward + optimizer step.
    args.text_dropout = args.voice_dropout = 0.0
    model.train()
    opt = torch.optim.AdamW(model.parameters(), lr=3e-5)
    B, T, L, V = 2, 16, 32, 8
    z = torch.randn(B, T, L)
    mask = torch.ones(B, T, dtype=torch.bool)
    texts = [torch.tensor([1, 2, 3, 4]), torch.tensor([1, 5, 6])]
    voice = torch.randn(B, V, L)
    counts = torch.tensor([V, V])

    opt.zero_grad()
    loss, metrics = model(z, mask, texts, voice, update_stats=False, num_voice_prompt_frames=counts)
    assert torch.isfinite(loss)
    assert math.isfinite(float(metrics["flow_loss"]))
    assert math.isfinite(float(metrics["eos_loss"]))
    loss.backward()
    for name, p in model.named_parameters():
        if p.requires_grad and p.grad is not None:
            assert torch.isfinite(p.grad).all(), f"Nonfinite anneal grad on {name}"
    opt.step()


def test_distill_b1_mini_native_model_and_step(tmp_path: Path, mimi_weights_path: str):
    torch.manual_seed(22)
    args = load_args("training/configs/anneal_mini_native.yaml")
    args.model_overrides = {**(args.model_overrides or {}), "weights_path": mimi_weights_path}
    teacher_base, mimi_base, _ = build_models(args)
    teacher_st = tmp_path / "anneal_model.safetensors"
    export_pocket_safetensors(teacher_st, teacher_base.flow_lm, mimi_base, ema=None)

    model, mimi, cfg = distill_b1_mod.build_v5_b1_distill_models(
        "training/configs/model_mini_12l_native.yaml",
        teacher_st,
        args,
        cfg_coef=1.9,
        eos_distill_weight=0.02,
    )
    assert cfg.flow_lm.z_dim is None
    assert model.flow_lm.z_proj is None
    assert model.distill_teacher.z_proj is None
    assert not any("z_proj" in k for k in model.state_dict())
    assert tuple(model.flow_lm.out_eos.weight.shape) == (1, 640)
    assert tuple(model.flow_lm.flow_net.cond_embed.weight.shape) == (768, 640)

    # Verify frozen heads / teacher / mimi vs trainable backbone.
    assert not any(p.requires_grad for p in model.flow_lm.flow_net.parameters())
    assert not any(p.requires_grad for p in model.flow_lm.out_eos.parameters())
    assert not model.flow_lm.bos_emb.requires_grad
    assert not any(p.requires_grad for p in model.distill_teacher.parameters())
    assert not any(p.requires_grad for p in mimi.parameters())
    assert all(p.requires_grad for p in model.flow_lm.transformer.parameters())

    trainable = [p for p in model.parameters() if p.requires_grad]
    assert sum(p.numel() for p in trainable) == 68_806_038

    # Forward + backward + step on CPU.
    model.train()
    opt = torch.optim.AdamW(trainable, lr=6e-5)
    B, T, L, V = 2, 16, 32, 8
    z = torch.randn(B, T, L)
    mask = torch.ones(B, T, dtype=torch.bool)
    texts = [torch.tensor([1, 2, 3, 4]), torch.tensor([1, 5, 6])]
    voice = torch.randn(B, V, L)
    counts = torch.tensor([V, V])

    opt.zero_grad()
    loss, metrics = model(z, mask, texts, voice, update_stats=False, num_voice_prompt_frames=counts)
    assert torch.isfinite(loss)
    assert math.isfinite(float(metrics["distill_mse"]))
    assert math.isfinite(float(metrics["eos_mse"]))
    loss.backward()

    for name, p in model.named_parameters():
        if p.requires_grad:
            assert p.grad is not None, f"Missing grad on trainable param {name}"
            assert torch.isfinite(p.grad).all(), f"Nonfinite B=1 grad on {name}"
        else:
            assert p.grad is None, f"Frozen param received grad: {name}"
    opt.step()

    # CLI parser defaults (all25 untouched) + mini15 milestone-steps option.
    parser = distill_b1_mod.build_arg_parser()
    o_def = parser.parse_args(["--run", "/tmp/r", "--teacher-weights", "t.safetensors"])
    assert o_def.language_set == "all25"
    assert o_def.export_name == "pokka-v5-421m-b1.safetensors"
    assert o_def.milestone_steps is None

    o_mini = parser.parse_args(
        [
            "--run",
            "/tmp/r",
            "--teacher-weights",
            "t.safetensors",
            "--language-set",
            "mini15",
            "--milestone-steps",
            "15000",
            "20000",
            "25000",
            "--export-name",
            "pokka-v5-mini12l-native-b1.safetensors",
        ]
    )
    assert o_mini.language_set == "mini15"
    assert o_mini.milestone_steps == [15000, 20000, 25000]
    assert o_mini.export_name == "pokka-v5-mini12l-native-b1.safetensors"


def test_post_training_mini15_clean_weights_pruning_and_all25_default(tmp_path: Path):
    cache = _make_synthetic_post_cache(tmp_path / "post_cache")

    # all25 keeps all 25 languages with positive weights.
    langs_25, rep_25 = anneal_mod.apply_anneal_language_set(
        cache, "all25", min_vf_frames=40, min_vf_penalty=0.25
    )
    assert langs_25 == list(LANGUAGES)
    assert set(rep_25.keys()) == set(LANGUAGES)
    assert np.all(cache.weights > 0.0)

    # mini15 restricts to MINI_V5_LANGUAGES with CLEAN_SOURCE_WEIGHTS + min_vf_penalty.
    langs_15, _rep_15 = anneal_mod.apply_anneal_language_set(
        cache, "mini15", temp_alpha=0.6, min_vf_frames=40, min_vf_penalty=0.25
    )
    assert langs_15 == list(MINI_V5_LANGUAGES)
    mini_mask = np.isin(cache.a["language"], MINI_V5_LANG_INDICES)
    assert np.all(cache.weights[~mini_mask] == 0.0)
    assert np.all(cache.weights[mini_mask] > 0.0)
    assert np.isclose(cache.shares.sum(), 1.0)
    for idx, lang in enumerate(LANGUAGES):
        if lang in MINI_V5_LANGUAGES:
            assert cache.shares[idx] > 0.0
        else:
            assert cache.shares[idx] == 0.0

    # Within EN train clips: cml (2.0) > commonvoice17 (0.6) > lemas (0.04), and vf>=40 > vf<40 (0.25x).
    en_idx = LANGUAGES.index("en")
    en_tr = (cache.a["language"] == en_idx) & (cache.a["split"] == 0)
    w_cml_hi = cache.weights[en_tr & (cache.a["source"] == 0) & (cache.a["voice_frames"] >= 40)][0]
    w_cml_lo = cache.weights[en_tr & (cache.a["source"] == 0) & (cache.a["voice_frames"] < 40)][0]
    w_cv_hi = cache.weights[en_tr & (cache.a["source"] == 1) & (cache.a["voice_frames"] >= 40)][0]
    w_lemas_hi = cache.weights[en_tr & (cache.a["source"] == 2) & (cache.a["voice_frames"] >= 40)][0]
    assert w_cml_lo == pytest.approx(w_cml_hi * 0.25, rel=1e-9)
    assert w_cv_hi == pytest.approx(w_cml_hi * (0.60 / 2.0), rel=1e-9)
    assert w_lemas_hi == pytest.approx(w_cml_hi * (0.04 / 2.0), rel=1e-9)

    # Pruned sampler never draws excluded languages.
    sampler = Sampler(cache, seed=47001, split=0, stitch_prob=0.0)
    prune_zero_weight_groups(sampler)
    for _b, ids, _cdf in sampler.groups:
        assert np.all(np.isin(cache.a["language"][ids], MINI_V5_LANG_INDICES))
    for _ in range(10):
        ids, _refs, _bucket = sampler.plan(8)
        assert np.all(np.isin(cache.a["language"][ids], MINI_V5_LANG_INDICES))

    # Validation plans restricted to MINI_V5_LANGUAGES + varieties.
    plans = validation_plans(cache, batches=1, rank=0, world_size=1, pin=False, languages=langs_15)
    expected_keys = set(MINI_V5_LANGUAGES) | {"pt-BR", "pt-PT", "ar-MSA", "en-US", "en-GB", "en-AU"}
    assert set(plans.keys()) == expected_keys
