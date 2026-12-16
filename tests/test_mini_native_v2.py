"""CPU unit tests for Native Pokka Mini 12L v2 (Pokka 1.1: Full RoPE, eos_pos_weight=16, voice lead-in, exclusions)."""

from __future__ import annotations

import json
import math
import subprocess
import sys
from pathlib import Path

import numpy as np
import pytest
import torch
from safetensors.torch import save_file
from training.checkpointing import export_pocket_safetensors
from training.modules.builders import build_models

from pokka.constants import LANGUAGES, V5_TOKENIZER_PATH, VARIETIES, VARIETY_TO_IDX
from pokka.data.cache import Cache
from pokka.data.cleanup_v51 import CleanupSampler, apply_exclusions
from pokka.train_lib import anneal as anneal_mod
from pokka.train_lib import pretrain as pretrain_mod
from pokka.train_lib.distill_mini import MINI_V5_LANGUAGES, MINI_V5_LANG_INDICES, prune_zero_weight_groups
from pokka.vocoder.models import LookaheadVocosDecoder


def _make_mini_cache_with_exclusions(root: Path) -> tuple[Cache, Path]:
    root.mkdir(parents=True, exist_ok=True)
    sources = ["cml", "commonvoice17"]
    shard_latents, shard_latent_offsets = [], [0]
    shard_voices, shard_voice_offsets = [], [0]
    shard_sums, shard_sumsqs = [], []
    tokens_list, token_offsets = [], [0]
    fields = {
        k: []
        for k in (
            "frames",
            "voice_frames",
            "token_length",
            "language",
            "variety",
            "split",
            "source",
            "shard",
            "local_idx",
            "token_idx",
            "voice_key",
            "duration",
        )
    }
    rng = np.random.default_rng(77)
    row_i = 0
    for lang_idx, _lang in enumerate(LANGUAGES):
        for split in (0, 0, 0, 1):
            n_frames, n_vframes = 24, 48
            lat = rng.standard_normal((n_frames, 32)).astype(np.float32) * 0.2
            voice = rng.standard_normal((n_vframes, 32)).astype(np.float32) * 0.2
            shard_latents.append(lat)
            shard_latent_offsets.append(shard_latent_offsets[-1] + n_frames)
            shard_voices.append(voice)
            shard_voice_offsets.append(shard_voice_offsets[-1] + n_vframes)
            shard_sums.append(lat.sum(axis=0))
            shard_sumsqs.append((lat**2).sum(axis=0))
            toks = np.array([10 + lang_idx, 100 + (row_i % 40), 200], dtype=np.int32)
            tokens_list.append(toks)
            token_offsets.append(token_offsets[-1] + len(toks))

            fields["frames"].append(n_frames)
            fields["voice_frames"].append(n_vframes)
            fields["token_length"].append(len(toks))
            fields["language"].append(lang_idx)
            fields["variety"].append(0)
            fields["split"].append(split)
            fields["source"].append(row_i % 2)
            fields["shard"].append(0)
            fields["local_idx"].append(row_i)
            fields["token_idx"].append(row_i)
            fields["voice_key"].append(3000 + lang_idx)
            fields["duration"].append(n_frames / 12.5)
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
        frames=np.array(fields["frames"], dtype=np.int32),
        voice_frames=np.array(fields["voice_frames"], dtype=np.int32),
        token_length=np.array(fields["token_length"], dtype=np.int32),
        language=np.array(fields["language"], dtype=np.int32),
        variety=np.array(fields["variety"], dtype=np.int32),
        split=np.array(fields["split"], dtype=np.int32),
        source=np.array(fields["source"], dtype=np.int32),
        shard=np.array(fields["shard"], dtype=np.int32),
        local_idx=np.array(fields["local_idx"], dtype=np.int32),
        token_idx=np.array(fields["token_idx"], dtype=np.int32),
        voice_key=np.array(fields["voice_key"], dtype=np.int32),
        origin=np.arange(n, dtype=np.int64),
        start=np.zeros(n, dtype=np.float32),
        duration=np.array(fields["duration"], dtype=np.float32),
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
    cache = Cache(root, load_workers=1, use_mmap=False, prewarm_page_cache=False, temp_alpha=0.6)

    excl_path = root / "exclusions.jsonl"
    excl_rows = [
        {"i": 0, "lang": LANGUAGES[0], "frames": 24},
        {"i": 4, "lang": LANGUAGES[1], "frames": 24},
    ]
    excl_path.write_text("\n".join(json.dumps(r) for r in excl_rows) + "\n")
    return cache, excl_path


def test_native_mini_v2_configs_params_and_forward_backward(mimi_weights_path: str):
    torch.manual_seed(42)

    # Real audit exclusion files exist with expected row counts.
    tier1 = Path("outputs/data-audit-v52/exclusions-tier1.jsonl")
    anneal_excl = Path("outputs/data-audit-v52/exclusions-anneal.jsonl")
    assert tier1.is_file() and sum(1 for ln in tier1.read_text().splitlines() if ln.strip()) == 1213
    assert anneal_excl.is_file() and sum(1 for ln in anneal_excl.read_text().splitlines() if ln.strip()) == 5596

    # Pretrain v2 config resolution.
    pt_parser = pretrain_mod.build_arg_parser()
    pt_opts = pt_parser.parse_args(
        [
            "--run",
            "/tmp/test-mini-v2",
            "--config",
            "training/configs/pretrain_mini_native_v2.yaml",
            "--language-set",
            "mini15",
        ]
    )
    args = pretrain_mod.resolve_train_args(pt_opts, world_size=4)
    assert args.model_config == "training/configs/model_mini_12l_native_v2.yaml"
    assert args.max_steps == 400000
    assert args.batch_size == 128
    assert args.eos_pos_weight == pytest.approx(16.0)
    assert args.exclude_ids == "outputs/data-audit-v52/exclusions-tier1.jsonl"
    assert args.voice_lead_prob == pytest.approx(0.15)
    assert args.voice_lead_max_frames == 8
    assert args.optim.lr == pytest.approx(0.00035)
    assert args.optim.muon_lr == pytest.approx(0.0085)

    # Anneal v2 config resolution (and verify all25 default untouched).
    an_parser = anneal_mod.build_arg_parser()
    an_def = an_parser.parse_args(["--run", "/tmp/a25", "--init-from", "x.pt"])
    an_def_args = anneal_mod.resolve_anneal_args(an_def, world_size=4)
    assert an_def.language_set == "all25"
    assert an_def_args.eos_pos_weight == pytest.approx(1.0)
    assert an_def_args.exclude_ids is None

    an_v2 = an_parser.parse_args(
        [
            "--run",
            "/tmp/av2",
            "--init-from",
            "x.pt",
            "--config",
            "training/configs/anneal_mini_native_v2.yaml",
            "--language-set",
            "mini15",
        ]
    )
    an_v2_args = anneal_mod.resolve_anneal_args(an_v2, world_size=4)
    assert an_v2_args.model_config == "training/configs/model_mini_12l_native_v2.yaml"
    assert an_v2_args.eos_pos_weight == pytest.approx(16.0)
    assert an_v2_args.stitch_prob == pytest.approx(0.0)
    assert an_v2_args.exclude_ids == "outputs/data-audit-v52/exclusions-anneal.jsonl"

    # Build v2 model: 89.83M, z_proj=None, rotary_dim_fraction=1.0.
    args.model_overrides = {**(args.model_overrides or {}), "weights_path": mimi_weights_path}
    model, mimi, cfg = build_models(args)
    assert cfg.flow_lm.z_dim is None
    assert cfg.flow_lm.transformer.rotary_dim_fraction == pytest.approx(1.0)
    assert model.flow_lm.z_proj is None
    assert model.flow_lm.transformer.rotary_dim_fraction == pytest.approx(1.0)
    assert not any("z_proj" in k for k in model.state_dict())
    assert sum(p.numel() for p in model.flow_lm.parameters()) == 89_834_583
    assert sum(p.numel() for p in model.parameters() if p.requires_grad) == 89_836_824

    # Forward + backward with eos_pos_weight=16.0 + voice lead-in augmentation on CPU.
    silence = pretrain_mod.encode_voice_lead_silence(mimi, args.voice_lead_max_frames, torch.device("cpu"))
    assert tuple(silence.shape) == (8, 32)
    gen = torch.Generator().manual_seed(123)
    B, T, L, V = 2, 16, 32, 32
    z = torch.randn(B, T, L)
    mask = torch.ones(B, T, dtype=torch.bool)
    texts = [torch.tensor([1, 2, 3, 4]), torch.tensor([1, 5, 6])]
    voice = torch.randn(B, V, L)
    counts = torch.tensor([V, V])
    voice_aug = pretrain_mod.apply_voice_lead_in(
        voice, counts, silence, prob=1.0, max_frames=args.voice_lead_max_frames, generator=gen
    )
    assert not torch.equal(voice_aug, voice)

    args.text_dropout = args.voice_dropout = 0.0
    model.train()
    loss, metrics = model(z, mask, texts, voice_aug, update_stats=False, num_voice_prompt_frames=counts)
    assert torch.isfinite(loss)
    assert math.isfinite(float(metrics["flow_loss"]))
    assert math.isfinite(float(metrics["eos_loss"]))
    loss.backward()
    for name, p in model.named_parameters():
        if p.requires_grad and p.grad is not None:
            assert torch.isfinite(p.grad).all(), f"Nonfinite v2 grad on {name}"


def test_v2_exclusions_with_mini15_pruning(tmp_path: Path):
    cache, excl_path = _make_mini_cache_with_exclusions(tmp_path / "cache_v2")
    langs, _ = anneal_mod.apply_anneal_language_set(cache, "mini15", temp_alpha=0.6)
    assert langs == list(MINI_V5_LANGUAGES)

    excluded = apply_exclusions(cache, excl_path)
    assert excluded == frozenset({0, 4})
    assert cache.weights[0] == 0.0 and cache.weights[4] == 0.0

    sampler = CleanupSampler(cache, seed=470, split=0, excluded_ids=excluded, stitch_prob=0.0)
    prune_zero_weight_groups(sampler)
    for _b, ids, _cdf in sampler.groups:
        assert 0 not in ids and 4 not in ids
        assert np.all(np.isin(cache.a["language"][ids], MINI_V5_LANG_INDICES))


def test_native_mini_v2_export_bundle_cli_and_rust_cpu(tmp_path: Path):
    from pocket_tts.models.flow_lm import FlowLMModel
    from pocket_tts.models.mimi import build_mimi
    from pocket_tts.utils.config import load_config

    cfg = load_config(Path("training/configs/model_mini_12l_native_v2.yaml"))
    torch.manual_seed(13)
    fl = FlowLMModel.from_pydantic_config(cfg.flow_lm, latent_dim=32, insert_bos_before_voice=True)
    fl.speaker_proj_weight = torch.nn.Parameter(torch.randn(cfg.flow_lm.transformer.d_model, 32) * 0.1)
    mimi = build_mimi(cfg.mimi)
    pt_st = tmp_path / "native_mini_v2.safetensors"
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
    out_dir = tmp_path / "v2_bundle"

    res = subprocess.run(
        [
            sys.executable,
            "post-training/export_bundle.py",
            "--checkpoint",
            str(pt_st),
            "--model-config",
            "training/configs/model_mini_12l_native_v2.yaml",
            "--out-dir",
            str(out_dir),
            "--vocos",
            str(vocos_st),
            "--mode",
            "q8",
            "--vocos-mode",
            "q8",
            "--voices-dir",
            str(voices_dir),
            "--verify-backend",
            "cpu",
        ],
        capture_output=True,
        text=True,
        check=True,
    )
    assert "RELOAD_VERIFIED" in res.stdout

    cfg_json = json.loads((out_dir / "config.json").read_text())
    assert cfg_json["arch"]["rotary_dim_fraction"] == pytest.approx(1.0)
    assert cfg_json["arch"]["z_dim"] is None
    assert cfg_json["arch"]["d_model"] == 640
    assert cfg_json["arch"]["flow_dim"] == 768
    assert cfg_json["quantization"]["bits"] == 8

    from pokka._native import PokkaEngine

    eng = PokkaEngine(str(out_dir), q8_flow=True, load_frontend=False, backend="cpu")
    pcm, stats = eng.synthesize_with_latents(
        [1, 10, 20], np.zeros((4, 32), dtype=np.float32), max_steps=4, eos_threshold=100.0
    )
    assert len(pcm) > 0 and np.isfinite(pcm).all() and stats["steps"] == 4
