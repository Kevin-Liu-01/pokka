"""Unit tests for Pokka v5 post-485k training pipelines: Stage 2B anneal, Stage 2C B=1, Mini v5 12L/8L."""

from __future__ import annotations

from pathlib import Path
from types import SimpleNamespace

import numpy as np
import torch
from pocket_tts.models.flow_lm import FlowLMModel
from pocket_tts.models.mimi import build_mimi
from pocket_tts.utils.config import load_config
from training.args import TrainArgs
from training.checkpointing import EMA
from training.modules.samplers import build_flow
from training.modules.utils import disable_grad, stamp_state_names
from training.train_utils import build_optimizer

from pokka.constants import LANGUAGES
from pokka.train_lib.anneal import apply_clean_anneal_weights, load_warm_start_weights
from pokka.train_lib.distill_b1 import V5DistillModel
from pokka.train_lib.distill_mini import (
    MINI_V5_LANG_INDICES,
    MINI_V5_LANGUAGES,
    apply_mini_v5_language_filter,
    shrink_v5_teacher_to_student,
)


def _make_fl(
    *,
    d_model: int,
    num_heads: int,
    num_kv_heads: int,
    num_layers: int,
    dim_ff: int,
    z_dim: int | None = None,
    n_bins: int = 12160,
    four_norm: bool = True,
    rotary_dim_fraction: float = 0.5,
    prefix_lm: bool = True,
    flow_dim: int = 64,
    flow_depth: int = 2,
    seed: int = 0,
) -> FlowLMModel:
    cfg = load_config(Path("training/configs/model_421m.yaml"))
    cfg.flow_lm.z_dim = z_dim
    cfg.flow_lm.transformer.d_model = d_model
    cfg.flow_lm.transformer.dim_feedforward = dim_ff
    cfg.flow_lm.transformer.num_heads = num_heads
    cfg.flow_lm.transformer.num_kv_heads = num_kv_heads
    cfg.flow_lm.transformer.num_layers = num_layers
    cfg.flow_lm.transformer.four_norm = four_norm
    cfg.flow_lm.transformer.rotary_dim_fraction = rotary_dim_fraction
    cfg.flow_lm.transformer.prefix_lm = prefix_lm
    cfg.flow_lm.lookup_table.dim = d_model
    cfg.flow_lm.lookup_table.n_bins = n_bins
    cfg.flow_lm.flow.dim = flow_dim
    cfg.flow_lm.flow.depth = flow_depth

    torch.manual_seed(seed)
    fl = FlowLMModel.from_pydantic_config(cfg.flow_lm, latent_dim=32, insert_bos_before_voice=True)
    fl.speaker_proj_weight = torch.nn.Parameter(torch.randn(d_model, 32) * 0.1)
    with torch.no_grad():
        fl.out_norm.weight.uniform_(0.5, 1.5)
        for layer in fl.transformer.layers:
            layer.norm1.weight.uniform_(0.5, 1.5)
            layer.norm2.weight.uniform_(0.5, 1.5)
            if layer.norm1_post is not None:
                layer.norm1_post.weight.uniform_(0.5, 1.5)
                layer.norm2_post.weight.uniform_(0.5, 1.5)
    return fl


def test_mini_v5_configs_and_param_counts():
    for layers, expected_flow_lo, expected_flow_hi in [
        (12, 85_000_000, 95_000_000),
        (8, 65_000_000, 75_000_000),
    ]:
        cfg = load_config(Path(f"training/configs/model_mini_{layers}l.yaml"))
        assert cfg.flow_lm.z_dim == 1024
        assert cfg.flow_lm.lookup_table.n_bins == 12160
        assert cfg.flow_lm.transformer.d_model == 640
        assert cfg.flow_lm.transformer.num_heads == 10
        assert cfg.flow_lm.transformer.num_kv_heads == 2
        assert cfg.flow_lm.transformer.dim_feedforward == 1920
        assert cfg.flow_lm.transformer.num_layers == layers
        assert cfg.flow_lm.transformer.rotary_dim_fraction == 0.5
        assert cfg.flow_lm.transformer.four_norm is True
        assert cfg.flow_lm.transformer.prefix_lm is True

        with torch.device("meta"):
            fl = FlowLMModel.from_pydantic_config(
                cfg.flow_lm, latent_dim=32, insert_bos_before_voice=True
            )
            fl.speaker_proj_weight = torch.nn.Parameter(torch.empty(640, 32))
            mimi = build_mimi(cfg.mimi)
        n_flow = sum(p.numel() for p in fl.parameters())
        assert expected_flow_lo <= n_flow <= expected_flow_hi, (layers, n_flow)
        assert len(fl.transformer.layers) == layers
        assert fl.z_proj is not None and fl.z_proj.weight.shape == (1024, 640)
        assert sum(p.numel() for p in mimi.parameters()) > 0


def test_shrink_v5_teacher_to_student_4norm_and_z_proj():
    teacher = _make_fl(
        d_model=128, num_heads=4, num_kv_heads=2, num_layers=6, dim_ff=384, z_dim=None, seed=1
    )
    student = _make_fl(
        d_model=64, num_heads=2, num_kv_heads=1, num_layers=3, dim_ff=192, z_dim=128, seed=2
    )
    seeded = shrink_v5_teacher_to_student(teacher, student)
    student.load_state_dict(seeded, strict=True)

    # Verify frozen heads & latent stats are bit-exact copies of teacher
    for k, v in teacher.state_dict().items():
        if k.startswith(("flow_net.", "out_eos.")) or k in ("emb_mean", "emb_std", "bos_emb"):
            assert torch.equal(seeded[k], v), f"Mismatch in verbatim key {k}"

    # Verify basis-aligned z_proj (each student channel maps to exactly one teacher channel with weight 1.0)
    zp = seeded["z_proj.weight"]
    assert zp.shape == (128, 64)
    col_sums = zp.sum(dim=0)
    assert torch.allclose(col_sums, torch.ones(64))
    keep_c = zp.argmax(dim=0)
    assert torch.equal(keep_c, keep_c.sort().values)
    assert len(keep_c.unique()) == 64

    # Verify norm1_post & norm2_post were sliced by exact keep_c!
    assert torch.equal(
        seeded["transformer.layers.0.norm1_post.weight"],
        teacher.transformer.layers[0].norm1_post.weight[keep_c],
    )
    assert torch.equal(
        seeded["transformer.layers.0.norm2_post.weight"],
        teacher.transformer.layers[0].norm2_post.weight[keep_c],
    )
    assert seeded["conditioner.embed.weight"].shape == (12161, 64)


def test_v5_b1_and_mini_distill_steps_with_eos_loss():
    for mode_name, d_s, h_s, kv_s, l_s, ff_s, z_dim in [
        ("stage2c_b1", 128, 4, 2, 3, 384, None),
        ("mini_v5", 64, 2, 1, 2, 192, 128),
    ]:
        teacher = _make_fl(
            d_model=128, num_heads=4, num_kv_heads=2, num_layers=3, dim_ff=384, z_dim=None, seed=10
        )
        student = _make_fl(
            d_model=d_s, num_heads=h_s, num_kv_heads=kv_s, num_layers=l_s, dim_ff=ff_s, z_dim=z_dim, seed=11
        )
        if z_dim is None:
            student.load_state_dict(teacher.state_dict(), strict=True)
        else:
            student.load_state_dict(shrink_v5_teacher_to_student(teacher, student), strict=True)

        teacher.eval()
        disable_grad(teacher)
        stamp_state_names(teacher)

        flow = build_flow("lsd")
        disable_grad(student.flow_net)
        disable_grad(student.out_eos)
        disable_grad(flow)
        student.bos_emb.requires_grad_(False)

        args = TrainArgs(
            model_config="training/configs/model_421m.yaml",
            text_dropout=0.0,
            voice_dropout=0.0,
            input_latent_noise_std=0.0,
            distill_cfg_coef=2.0,
        )
        args.optim.type = "muon"
        args.optim.lr = 1e-4
        args.optim.muon_lr = 5e-4
        model = V5DistillModel(student, flow, args, eos_distill_weight=0.005)
        model.__dict__["distill_teacher"] = teacher
        model.train()

        opt = build_optimizer(model, args, torch.device("cpu"), rank=0)
        for group in opt.param_groups:
            group["lr"] = args.optim.lr * group.get("lr_scale", 1.0)
        flow_w_before = student.flow_net.cond_embed.weight.detach().clone()
        eos_w_before = student.out_eos.weight.detach().clone()

        torch.manual_seed(77)
        lat = torch.randn(2, 10, 32)
        mask = torch.ones(2, 10, dtype=torch.bool)
        mask[0, 8:] = False
        mask[1, 7:] = False
        voice = torch.randn(2, 6, 32)
        counts = torch.tensor([6, 4])
        texts = [torch.randint(10, 500, (9,)), torch.randint(10, 500, (6,))]

        losses = []
        for _ in range(2):
            opt.zero_grad(set_to_none=True)
            loss, metrics = model(lat, mask, texts, voice, num_voice_prompt_frames=counts)
            assert torch.isfinite(loss)
            assert torch.isclose(
                metrics["loss"], metrics["distill_mse"] + 0.005 * metrics["eos_mse"], atol=1e-5
            ), (mode_name, metrics)
            loss.backward()
            for layer in student.transformer.layers:
                assert layer.norm1_post.weight.grad is not None and layer.norm1_post.weight.grad.abs().sum() > 0
                assert layer.norm2_post.weight.grad is not None and layer.norm2_post.weight.grad.abs().sum() > 0
            if student.z_proj is not None:
                assert student.z_proj.weight.grad is not None and student.z_proj.weight.grad.abs().sum() > 0
            assert student.flow_net.cond_embed.weight.grad is None
            assert student.out_eos.weight.grad is None
            opt.step()
            losses.append(float(loss.item()))

        assert torch.equal(student.flow_net.cond_embed.weight, flow_w_before)
        assert torch.equal(student.out_eos.weight, eos_w_before)
        assert losses[1] < losses[0], f"{mode_name}: expected loss to decrease, got {losses}"


def test_mini_flow_aware_output_distill_polish():
    from pokka.train_lib.distill_mini import _build_polish_adamw

    teacher = _make_fl(
        d_model=128, num_heads=4, num_kv_heads=2, num_layers=3, dim_ff=384, z_dim=None, seed=20
    )
    student = _make_fl(
        d_model=64, num_heads=2, num_kv_heads=1, num_layers=2, dim_ff=192, z_dim=128, seed=21
    )
    student.load_state_dict(shrink_v5_teacher_to_student(teacher, student), strict=True)
    teacher.eval()
    disable_grad(teacher)
    stamp_state_names(teacher)

    flow = build_flow("lsd")
    disable_grad(student.flow_net)
    disable_grad(student.out_eos)
    disable_grad(flow)
    student.bos_emb.requires_grad_(False)

    args = TrainArgs(
        model_config="training/configs/model_mini_12l.yaml",
        text_dropout=0.0,
        voice_dropout=0.0,
        input_latent_noise_std=0.0,
        distill_cfg_coef=1.9,
    )
    args.optim.type = "adamw"
    args.optim.lr = 1e-3
    model = V5DistillModel(
        student,
        flow,
        args,
        eos_distill_weight=0.005,
        z_distill_weight=0.25,
        flow_distill_weight=1.0,
        flow_noise_std=0.5,
    )
    model.__dict__["distill_teacher"] = teacher
    model.train()

    opt = _build_polish_adamw(model, args, low_layer_lr_scale=0.5, proj_lr_scale=3.0)
    scales = sorted({round(g["lr_scale"], 2) for g in opt.param_groups})
    assert scales == [0.5, 1.0, 3.0], scales

    flow_w_before = student.flow_net.cond_embed.weight.detach().clone()
    eos_w_before = student.out_eos.weight.detach().clone()

    torch.manual_seed(99)
    lat = torch.randn(2, 10, 32)
    mask = torch.ones(2, 10, dtype=torch.bool)
    mask[0, 8:] = False
    mask[1, 7:] = False
    voice = torch.randn(2, 6, 32)
    counts = torch.tensor([6, 4])
    texts = [torch.randint(10, 500, (9,)), torch.randint(10, 500, (6,))]

    opt.zero_grad(set_to_none=True)
    loss, metrics = model(lat, mask, texts, voice, num_voice_prompt_frames=counts)
    assert torch.isfinite(loss) and float(metrics["flow_mse"]) > 0.0
    expected = metrics["flow_mse"] + 0.25 * metrics["distill_mse"] + 0.005 * metrics["eos_mse"]
    assert torch.isclose(metrics["loss"], expected, atol=1e-5), metrics
    loss.backward()
    assert student.z_proj.weight.grad is not None and student.z_proj.weight.grad.abs().sum() > 0
    assert student.transformer.layers[0].norm1_post.weight.grad is not None
    assert student.transformer.layers[1].norm2_post.weight.grad is not None
    assert student.flow_net.cond_embed.weight.grad is None
    assert student.out_eos.weight.grad is None
    opt.step()
    assert torch.equal(student.flow_net.cond_embed.weight, flow_w_before)
    assert torch.equal(student.out_eos.weight, eos_w_before)


def test_anneal_warm_start_and_weighting_and_mini_filter(tmp_path: Path):
    # 1) Test EMA warm start overlays EMA params while keeping emb_mean/emb_std buffers
    fl = _make_fl(d_model=64, num_heads=2, num_kv_heads=1, num_layers=2, dim_ff=192, seed=5)
    ema = EMA(fl, decay=0.99)
    with torch.no_grad():
        fl.emb_mean.fill_(1.25)
        fl.emb_std.fill_(2.5)
        fl.out_norm.weight.fill_(3.0)  # raw model diverges from EMA
    ckpt_path = tmp_path / "stage2a.pt"
    torch.save({"step": 485000, "model": fl.state_dict(), "ema": ema.state_dict()}, ckpt_path)

    fl2 = _make_fl(d_model=64, num_heads=2, num_kv_heads=1, num_layers=2, dim_ff=192, seed=99)
    step = load_warm_start_weights(fl2, None, ckpt_path, init_from_ema=True)
    assert step == 485000
    assert torch.allclose(fl2.emb_mean, torch.full((32,), 1.25))
    assert torch.allclose(fl2.emb_std, torch.full((32,), 2.5))
    # EMA shadow held pre-mutation weights (~0.5..1.5), NOT 3.0!
    assert float(fl2.out_norm.weight.detach().max()) < 2.0

    # 2) Test clean anneal weighting & Mini 12-language filter on synthetic Cache stub
    n_langs = len(LANGUAGES)
    per_lang = 4
    n = n_langs * per_lang
    langs = np.repeat(np.arange(n_langs), per_lang)
    # Alternate noisy ("lemas") & clean ("cml") and short (20f) & long (60f) voice prompts
    sources = np.tile([0, 1, 0, 1], n_langs)
    vframes = np.tile([20, 20, 60, 60], n_langs)
    frames = np.full(n, 100, dtype=np.int32)
    split = np.zeros(n, dtype=np.int8)

    stub = SimpleNamespace(
        meta={"sources": ["lemas", "cml"]},
        a={"language": langs, "source": sources, "voice_frames": vframes, "frames": frames, "split": split},
        shares=np.full(n_langs, 1.0 / n_langs, dtype=np.float64),
        weights=np.ones(n, dtype=np.float64),
    )
    rep = apply_clean_anneal_weights(stub, min_vf_frames=40, min_vf_penalty=0.25)
    assert rep["en"]["vf40_share"] == 0.8  # 60f has 4x weight of 20f -> 4/5 = 0.80
    assert rep["en"]["sources"]["cml"] > 0.95  # cml (2.0) >> lemas (0.04)
    # Language shares preserved
    for li in range(n_langs):
        m = langs == li
        assert np.isclose((stub.weights[m] * frames[m]).sum(), 1.0 / n_langs)

    # Mini filter: zeroes out non-Mini languages, sums to 1.0 over the 15 Mini languages, and upweights clean/vf40 clips
    assert {"cs", "uk", "fa"}.issubset(set(MINI_V5_LANGUAGES))
    assert len(MINI_V5_LANGUAGES) == 15
    shares = apply_mini_v5_language_filter(stub, temp_alpha=0.6, en_boost=1.20)
    assert set(shares.keys()) == set(MINI_V5_LANGUAGES)
    assert shares["en"] > shares["fr"]  # en_boost=1.20 with equal hours
    non_mini = ~np.isin(langs, MINI_V5_LANG_INDICES)
    assert np.all(stub.weights[non_mini] == 0.0)
    assert np.isclose((stub.weights * frames).sum(), 1.0)
    # Clean cml (idx=1) + vf60 clip (slot 3) should vastly outweigh noisy lemas + vf20 clip (slot 0) within 'en'
    en_w = stub.weights[langs == LANGUAGES.index("en")]
    assert en_w[3] > 50.0 * en_w[0]

    # Custom --languages subset also works
    custom_shares = apply_mini_v5_language_filter(stub, languages=["en", "cs", "uk", "fa"])
    assert set(custom_shares.keys()) == {"en", "cs", "uk", "fa"}
    assert np.isclose((stub.weights * frames).sum(), 1.0)
