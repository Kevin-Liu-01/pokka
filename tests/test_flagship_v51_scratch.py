"""CPU verification tests for Pokka Flagship 1.1 (421M) from-scratch pretraining."""

from __future__ import annotations

import json
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import pytest
import torch
import torch.nn.functional as F
import yaml
from safetensors.torch import save_file
from training.checkpointing import export_pocket_safetensors
from training.modules.builders import build_models
from training.modules.model import TrainableTTS
from training.modules.samplers import build_flow

from pokka.constants import (
    LANGUAGES,
    V5_ASSETS_DIR,
    V5_FRONTEND_PIN_PATH,
    V5_TOKENIZER_PATH,
)
from pokka.data.cleanup_v51 import CleanupSampler, apply_exclusions, load_exclusion_ids
from pokka.train_lib.pretrain import (
    apply_voice_lead_in,
    build_arg_parser,
    encode_voice_lead_silence,
    load_args,
    resolve_train_args,
)
from tests.test_distill_v5 import _make_fl

REPO_ROOT = Path(__file__).parents[1]
EXCLUSIONS_JSONL = REPO_ROOT / "outputs/data-audit-v51/candidate-exclusions.jsonl"
TIER1_EXCLUSIONS_JSONL = REPO_ROOT / "outputs/data-audit-v52/exclusions-tier1.jsonl"
TARGETS_JSON = REPO_ROOT / "training/audit_v51/targets.json"


def _make_small_full_rope_model_yaml(tmp_path: Path, rotary_dim_fraction: float = 1.0) -> Path:
    cfg = yaml.safe_load((REPO_ROOT / "training/configs/model_421m_v51.yaml").read_text())
    cfg["flow_lm"]["transformer"]["d_model"] = 128
    cfg["flow_lm"]["transformer"]["dim_feedforward"] = 384
    cfg["flow_lm"]["transformer"]["num_heads"] = 2
    cfg["flow_lm"]["transformer"]["num_kv_heads"] = 1
    cfg["flow_lm"]["transformer"]["num_layers"] = 2
    cfg["flow_lm"]["transformer"]["rotary_dim_fraction"] = rotary_dim_fraction
    cfg["flow_lm"]["lookup_table"]["dim"] = 128
    cfg["flow_lm"]["flow"]["depth"] = 2
    cfg["flow_lm"]["flow"]["dim"] = 128
    out = tmp_path / f"model_small_rope_{rotary_dim_fraction}.yaml"
    out.write_text(yaml.safe_dump(cfg, sort_keys=False))
    return out


def test_flagship_v51_configs_and_pokka10_defaults():
    m10 = yaml.safe_load((REPO_ROOT / "training/configs/model_421m.yaml").read_text())
    m11 = yaml.safe_load((REPO_ROOT / "training/configs/model_421m_v51.yaml").read_text())
    assert m10["flow_lm"]["transformer"]["rotary_dim_fraction"] == 0.5
    assert m11["flow_lm"]["transformer"]["rotary_dim_fraction"] == 1.0
    m11_copy = yaml.safe_load((REPO_ROOT / "training/configs/model_421m_v51.yaml").read_text())
    m11_copy["flow_lm"]["transformer"]["rotary_dim_fraction"] = 0.5
    assert m11_copy == m10

    parser = build_arg_parser()
    # Pokka 1.0 config keeps exact Pokka 1.0 defaults.
    opts_10 = parser.parse_args(["--run", "/tmp/pokka10-check", "--config", "training/configs/pretrain.yaml"])
    args_10 = resolve_train_args(opts_10, world_size=4)
    assert args_10.eos_pos_weight == 1.0
    assert args_10.exclude_ids is None
    assert args_10.voice_lead_prob == 0.0
    assert args_10.voice_lead_max_frames == 8

    # Flagship 1.1 config activates opt-in settings cleanly.
    opts_11 = parser.parse_args(
        ["--run", "/tmp/pokka11-check", "--config", "training/configs/pretrain_421m_v51.yaml"]
    )
    args_11 = resolve_train_args(opts_11, world_size=4)
    assert args_11.model_config == "training/configs/model_421m_v51.yaml"
    assert args_11.max_steps == 100000
    assert args_11.batch_size == 128
    assert args_11.optim.type == "muon"
    assert args_11.optim.lr == pytest.approx(0.00028)
    assert args_11.optim.muon_lr == pytest.approx(0.007)
    assert args_11.optim.warmup_steps == 1500
    assert args_11.optim.schedule == "cosine"
    assert args_11.ema_decay == pytest.approx(0.999)
    assert args_11.compile is True
    assert args_11.eos_pos_weight == pytest.approx(16.0)
    assert args_11.exclude_ids == "outputs/data-audit-v52/exclusions-tier1.jsonl"
    assert args_11.voice_lead_prob == pytest.approx(0.15)
    assert args_11.voice_lead_max_frames == 8
    assert len([l for l in TIER1_EXCLUSIONS_JSONL.read_text().splitlines() if l.strip()]) == 1213


def test_full_rope_forward_backward_finite_gradients(tmp_path: Path, mimi_weights_path: str):
    model_yaml = _make_small_full_rope_model_yaml(tmp_path, rotary_dim_fraction=1.0)
    args = load_args(REPO_ROOT / "training/configs/pretrain_421m_v51.yaml")
    args.model_config = str(model_yaml)
    args.model_overrides = {**(args.model_overrides or {}), "weights_path": mimi_weights_path}
    args.compile = False
    model, _mimi, _ = build_models(args)

    tr = model.flow_lm.transformer
    assert tr.rotary_dim_fraction == 1.0
    assert tr.rope.rotary_dim == 64
    assert tr.four_norm is True
    assert tr.prefix_lm is True

    torch.manual_seed(42)
    latents = torch.randn(2, 16, 32)
    mask = torch.arange(16)[None, :] < torch.tensor([[10], [13]])
    texts = [torch.tensor([1, 10, 20, 30]), torch.tensor([1, 5, 6])]
    voice = torch.randn(2, 32, 32)
    counts = torch.tensor([28, 32])

    model.train()
    loss, metrics = model(latents, mask, texts, voice, num_voice_prompt_frames=counts)
    assert torch.isfinite(loss)
    assert torch.isfinite(metrics["flow_loss"])
    assert torch.isfinite(metrics["eos_loss"])
    loss.backward()

    grad_count = 0
    for name, p in model.named_parameters():
        if p.requires_grad and p.grad is not None:
            assert torch.isfinite(p.grad).all(), f"Non-finite grad in {name}"
            grad_count += 1
    assert grad_count > 0
    assert model.flow_lm.out_eos.weight.grad.norm() > 0
    assert model.flow_lm.transformer.layers[0].self_attn.in_proj.weight.grad.norm() > 0


def test_eos_pos_weight_gradient_ratio_and_baseline_identity():
    torch.manual_seed(7)
    fl_base = _make_fl(d_model=64, num_heads=2, num_kv_heads=1, num_layers=1, dim_ff=192)
    fl_base.transformer.rotary_dim_fraction = 1.0
    args_1 = load_args(REPO_ROOT / "training/configs/pretrain.yaml")
    args_1.input_latent_noise_std = 0.0
    args_1.text_dropout = 0.0
    args_1.voice_dropout = 0.0
    args_1.eos_pos_weight = 1.0

    args_16 = load_args(REPO_ROOT / "training/configs/pretrain.yaml")
    args_16.input_latent_noise_std = 0.0
    args_16.text_dropout = 0.0
    args_16.voice_dropout = 0.0
    args_16.eos_pos_weight = 16.0

    m1 = TrainableTTS(fl_base, build_flow("lsd"), args_1).eval()
    m16 = TrainableTTS(fl_base, build_flow("lsd"), args_16).eval()

    latents = torch.randn(2, 16, 32)
    mask = torch.arange(16)[None, :] < torch.tensor([[6], [11]])
    texts = [torch.tensor([1, 2, 3]), torch.tensor([1, 4, 5, 6])]
    voice = torch.randn(2, 24, 32)
    counts = torch.tensor([24, 24])

    # Capture exact eos_logits gradients via hook on out_eos output.
    def run_and_capture(m: TrainableTTS):
        captured = {}

        def hook(_mod, _inp, out):
            out.retain_grad()
            captured["eos_logits"] = out

        h = m.flow_lm.out_eos.register_forward_hook(hook)
        try:
            torch.manual_seed(123)
            loss, metrics = m(latents, mask, texts, voice, num_voice_prompt_frames=counts)
            # Backprop purely through eos_loss to inspect exact EOS gradient ratio.
            m.zero_grad(set_to_none=True)
            loss.backward()
        finally:
            h.remove()
        return loss.detach(), metrics, captured["eos_logits"].detach().squeeze(-1), captured["eos_logits"].grad.detach().squeeze(-1)

    loss1, met1, logits1, grad1 = run_and_capture(m1)
    loss16, met16, logits16, grad16 = run_and_capture(m16)

    # Identical forward logits (same weights, eval mode).
    assert torch.equal(logits1, logits16)

    is_eos = ~mask
    is_eos[:, 0] = False
    shifted_mask = torch.cat([mask[:, :1], mask[:, :-1]], dim=1)
    pos_mask = is_eos & shifted_mask
    neg_mask = (~is_eos) & shifted_mask
    pad_mask = ~shifted_mask

    # Baseline (eos_pos_weight=1.0) matches exact Pokka 1.0 formula bitwise.
    ref_eos_1 = (
        (is_eos * F.softplus(-logits1) + (~is_eos) * F.softplus(logits1)) * shifted_mask
    ).sum() / shifted_mask.sum().clamp(min=1)
    assert torch.equal(met1["eos_loss"], ref_eos_1)

    # eos_pos_weight=16.0 matches PyTorch BCEWithLogitsLoss(pos_weight=16.0) over shifted_mask.
    ref_bce_16 = F.binary_cross_entropy_with_logits(
        logits16,
        is_eos.float(),
        pos_weight=torch.tensor(16.0),
        reduction="none",
    )
    ref_eos_16 = (ref_bce_16 * shifted_mask).sum() / shifted_mask.sum().clamp(min=1)
    torch.testing.assert_close(met16["eos_loss"], ref_eos_16, atol=1e-6, rtol=1e-6)

    # Positive EOS positions get exact 16.0x gradient; negative positions get exact 1.0x; pad gets 0.0.
    torch.testing.assert_close(grad16[pos_mask] / grad1[pos_mask], torch.full_like(grad1[pos_mask], 16.0))
    torch.testing.assert_close(grad16[neg_mask] / grad1[neg_mask], torch.ones_like(grad1[neg_mask]))
    assert torch.all(grad1[pad_mask] == 0.0)
    assert torch.all(grad16[pad_mask] == 0.0)

    # Weighted EOS contribution stays well-scaled relative to flow loss.
    assert (args_16.eos_loss_weight * met16["eos_loss"]) < met16["flow_loss"]


def test_exclusions_154_zeroed_and_never_sampled(tmp_path: Path):
    rows = [json.loads(line) for line in EXCLUSIONS_JSONL.read_text().splitlines() if line.strip()]
    assert len(rows) == 154
    target_rows = json.loads(TARGETS_JSON.read_text())
    assert {(r["i"], r["db_id"], r["lang"], r["frames"]) for r in rows} == {
        (r[0], r[1], r[2], r[3]) for r in target_rows
    }

    # Build a compact cache with 154 excluded rows (remapped to 0..153) + 16 clean rows (154..169).
    remapped = tmp_path / "exclusions_154.jsonl"
    remapped_lines = []
    n_exc = len(rows)
    n_clean = 16
    n_tot = n_exc + n_clean

    split = np.zeros(n_tot, dtype=np.int8)
    db_id = np.zeros(n_tot, dtype=np.int64)
    lang = np.zeros(n_tot, dtype=np.int32)
    frames = np.full(n_tot, 40, dtype=np.int32)
    voice_frames = np.full(n_tot, 50, dtype=np.int32)
    origin = np.arange(n_tot, dtype=np.int64)
    voice_key = np.ones(n_tot, dtype=np.int64)
    variety = np.zeros(n_tot, dtype=np.int32)

    for idx, r in enumerate(rows):
        db_id[idx] = int(r["db_id"])
        lang[idx] = LANGUAGES.index(r["lang"])
        frames[idx] = int(r["frames"])
        remapped_lines.append(
            json.dumps({**r, "i": idx})
        )
    remapped.write_text("\n".join(remapped_lines) + "\n")

    for idx in range(n_exc, n_tot):
        db_id[idx] = 9_000_000 + idx
        lang[idx] = LANGUAGES.index("en")
        frames[idx] = 40

    a = {
        "split": split,
        "db_id": db_id,
        "language": lang,
        "frames": frames,
        "voice_frames": voice_frames,
        "origin": origin,
        "voice_key": voice_key,
        "variety": variety,
    }
    cache = SimpleNamespace(
        a=a,
        weights=np.ones(n_tot, dtype=np.float64),
        bucket=np.zeros(n_tot, dtype=np.int32),
        bucket_stride=1,
        voices={(0, 1): np.arange(n_tot, dtype=np.int64)},
        root=tmp_path,
        meta={"languages": list(LANGUAGES)},
        audio=lambda i, field: np.zeros((int(frames[i]) if field == "latent" else 50, 32), dtype=np.float32),
        text=lambda i, rng=None: np.array([1, 10, 20], dtype=np.int64),
        text_body=lambda i, rng=None: np.array([10, 20], dtype=np.int64),
        var_id_set=set(),
        space_token_id=None,
        cjk_lang_ids=set(),
    )

    excluded = apply_exclusions(cache, remapped)
    assert len(excluded) == 154
    assert np.all(cache.weights[:n_exc] == 0.0)
    assert np.all(cache.weights[n_exc:] == 1.0)

    sampler = CleanupSampler(
        cache, seed=470, split=0, excluded_ids=excluded, stitch_prob=1.0, voice_dropout=0.0
    )
    for _ in range(10):
        plan = sampler.prepare(16, pin=False)
        assert not (set(plan["ids"].tolist()) & excluded)
        stitched = {int(x) for x in plan["stitch_ids"].tolist() if x >= 0}
        assert not (stitched & excluded)
    # Original split array remains intact for references.
    assert np.all(cache.a["split"] == 0)

    # Identity mismatch fails closed.
    cache.a["db_id"][0] += 1
    with pytest.raises(ValueError, match="db_id mismatch"):
        load_exclusion_ids(remapped, cache.a, list(LANGUAGES))


def test_voice_lead_in_augmentation_bounds_and_eval_disabled(tmp_path: Path, mimi_weights_path: str):
    model_yaml = _make_small_full_rope_model_yaml(tmp_path, rotary_dim_fraction=1.0)
    args = load_args(REPO_ROOT / "training/configs/pretrain_421m_v51.yaml")
    args.model_config = str(model_yaml)
    args.model_overrides = {**(args.model_overrides or {}), "weights_path": mimi_weights_path}
    args.compile = False
    _model, mimi, _ = build_models(args)

    silence = encode_voice_lead_silence(mimi, max_frames=8, device=torch.device("cpu"))
    assert silence.shape == (8, 32)
    assert torch.isfinite(silence).all()

    # Construct distinguishable voice tensor with sentinel padding beyond counts.
    bsz, max_v = 200, 40
    counts = torch.tensor(([0, 18, 20, 24, 32, 40] * 40)[:bsz], dtype=torch.long)
    voice = torch.arange(bsz * max_v, dtype=torch.float32).reshape(bsz, max_v, 1).expand(bsz, max_v, 32).clone()
    # Mark padding frames distinctively.
    for b in range(bsz):
        voice[b, counts[b] :] = -999.0

    # Disabled in eval mode -> exact identity.
    gen_eval = torch.Generator().manual_seed(123)
    out_eval = apply_voice_lead_in(
        voice, counts, silence, prob=1.0, max_frames=8, generator=gen_eval, training=False
    )
    assert torch.equal(out_eval, voice)

    # Disabled when prob=0.0 -> exact identity.
    out_zero = apply_voice_lead_in(
        voice, counts, silence, prob=0.0, max_frames=8, generator=gen_eval, training=True
    )
    assert torch.equal(out_zero, voice)

    # Enabled in training at prob=0.15: preserves global RNG, shifts 1..8 frames, keeps >=20 real frames & padding.
    torch.manual_seed(999)
    rng_before = torch.get_rng_state()
    gen = torch.Generator().manual_seed(47003)
    out = apply_voice_lead_in(
        voice, counts, silence, prob=0.15, max_frames=8, generator=gen, training=True
    )
    assert torch.equal(rng_before, torch.get_rng_state())

    shifted_eligible = 0
    eligible = 0
    for b in range(bsz):
        c = int(counts[b])
        # Padding beyond counts is always preserved verbatim.
        assert torch.equal(out[b, c:], voice[b, c:])
        if c <= 20:
            # Never shifts rows with <= 20 real voice frames.
            assert torch.equal(out[b], voice[b])
            continue
        eligible += 1
        if torch.equal(out[b], voice[b]):
            continue
        shifted_eligible += 1
        # Determine exact shift width w in 1..min(8, c - 20).
        max_w = min(8, c - 20)
        matched_w = None
        for w in range(1, max_w + 1):
            expected = torch.cat([silence[:w], voice[b, : c - w], voice[b, c:]], dim=0)
            if torch.equal(out[b], expected):
                matched_w = w
                break
        assert matched_w is not None, f"Row {b} (count={c}) did not match any valid shift 1..{max_w}"
        assert c - matched_w >= 20

    # With 100+ eligible rows at p=0.15, shifted fraction should be cleanly non-zero and near 0.15.
    assert shifted_eligible > 0
    assert 0.05 <= shifted_eligible / eligible <= 0.35


def test_full_rope_export_and_rust_cpu_roundtrip(tmp_path: Path):
    from pocket_tts.models.flow_lm import FlowLMModel
    from pocket_tts.models.mimi import build_mimi
    from pocket_tts.utils.config import load_config

    from pokka._native import PokkaEngine
    from pokka.inference.export import export_bundle
    from pokka.vocoder.models import LookaheadVocosDecoder

    model_yaml = _make_small_full_rope_model_yaml(tmp_path, rotary_dim_fraction=1.0)
    cfg = load_config(model_yaml)
    torch.manual_seed(7)
    fl = FlowLMModel.from_pydantic_config(cfg.flow_lm, latent_dim=32, insert_bos_before_voice=True)
    fl.speaker_proj_weight = torch.nn.Parameter(torch.randn(cfg.flow_lm.transformer.d_model, 32) * 0.1)
    mimi = build_mimi(cfg.mimi)

    pt_st = tmp_path / "flagship_v51_small.safetensors"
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

    # 1) Q4 bundle export with Full RoPE (1.0) from model_config.
    pkg_full = export_bundle(
        tmp_path / "pkg_v51_full",
        checkpoint=pt_st,
        mode="q4",
        mimi_fp16=True,
        flow_fp16=False,
        model_config=model_yaml,
        tokenizer_path=V5_TOKENIZER_PATH,
        vocos_path=vocos_st,
        vocos_mode="q8",
        drop_mimi_decoder=True,
        frontend_pin_path=V5_FRONTEND_PIN_PATH,
        frontend_assets_dir=V5_ASSETS_DIR,
        voices_dir=voices_dir,
    )
    saved_cfg = json.loads((pkg_full / "config.json").read_text())
    assert saved_cfg["arch"]["rotary_dim_fraction"] == 1.0
    assert saved_cfg["arch"]["four_norm"] is True
    assert saved_cfg["arch"]["prefix_lm"] is True

    # 2) Same checkpoint exported with Partial RoPE (0.5) must produce distinct Rust outputs.
    pkg_partial = export_bundle(
        tmp_path / "pkg_v51_partial",
        checkpoint=pt_st,
        mode="q4",
        mimi_fp16=True,
        flow_fp16=False,
        rotary_dim_fraction=0.5,
        tokenizer_path=V5_TOKENIZER_PATH,
        vocos_path=vocos_st,
        vocos_mode="q8",
        drop_mimi_decoder=True,
        frontend_pin_path=V5_FRONTEND_PIN_PATH,
        frontend_assets_dir=V5_ASSETS_DIR,
        voices_dir=voices_dir,
    )

    rng = np.random.default_rng(7)
    voice_np = (rng.standard_normal((6, 32)) * 0.3).astype(np.float32)
    tok_ids = [1, 15, 25, 35, 100]

    eng_full = PokkaEngine(str(pkg_full), q8_flow=True, load_frontend=False, backend="cpu")
    assert eng_full.backend == "cpu"
    pcm_full, stats = eng_full.synthesize_with_latents(
        tok_ids, voice_np, seed=470, max_steps=4, eos_threshold=100.0
    )
    assert len(pcm_full) > 0
    assert np.isfinite(pcm_full).all()
    assert stats["steps"] == 4

    eng_partial = PokkaEngine(str(pkg_partial), q8_flow=True, load_frontend=False, backend="cpu")
    pcm_partial, _ = eng_partial.synthesize_with_latents(
        tok_ids, voice_np, seed=470, max_steps=4, eos_threshold=100.0
    )
    assert not np.allclose(pcm_full, pcm_partial, atol=1e-3)
