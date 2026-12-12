"""Section 3: Pokka-Mini v5 (12L & 8L, d=640, 10Q/2KV, ff=1920, Top 12 Languages) Distillation.

Key design choices:
- `shrink_v5_teacher_to_student`: extends v4 shrinking to 4-norm Gemma-3 blocks (`norm1_post`,
  `norm2_post` included in channel-importance ranking & sliced cleanly by `keep_c`), 12,160 vocab,
  50% Partial RoPE (head_dim=64 preserved), Prefix-LM, and basis-aligned `z_proj (640 -> 1024)`.
- Copies and freezes `flow_net` (dim=768, depth=6), `out_eos`, `emb_mean`, `emb_std`, `bos_emb`
  verbatim from `v5-anneal`.
- Joint depth + width + fixed-CFG `B=1` distillation via `V5DistillModel`:
      L = MSE(z_student, z_target) + 0.1 * MSE(out_eos(z_student), out_eos(z_target))
  over Top-12 languages (`en, es, fr, de, it, pt, ru, ar, zh, ja, ko, hi`) in `V5_ROOT` with
  full v5 online augmentations (word+sentence span dropout, AR-MSA 80/20, voice cropping, stitching).
"""

from __future__ import annotations

import argparse
import hashlib
import json
import os
import signal
import time
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import numpy as np
import safetensors.torch
import torch
import torch.distributed as dist
from torch import nn
from torch.nn.parallel import DistributedDataParallel as DDP
from training.checkpointing import EMA, export_pocket_safetensors
from training.distributed import (
    get_rank,
    get_world_size,
    init_distributed,
    is_torchrun,
)
from training.modules.builders import load_model_config
from training.modules.samplers import build_flow
from training.modules.utils import disable_grad, stamp_state_names
from training.scripts.shrink_checkpoint import select_layers
from training.train_utils import build_optimizer, lr_at

from pocket_tts.models.flow_lm import FlowLMModel
from pocket_tts.models.mimi import build_mimi
from pokka.constants import LANGUAGES, V5_ROOT, VARIETY_TO_IDX
from pokka.data.cache import Cache, Sampler, to_device
from pokka.data.shards import atomic_json
from pokka.train_lib.anneal import CLEAN_SOURCE_WEIGHTS
from pokka.train_lib.distill_b1 import (
    MIMI_LATENT_DIM,
    V5DistillModel,
    validate_distill,
)
from pokka.train_lib.pretrain import _CACHE_DROP_FIELDS, load_args

MINI_V5_LANGUAGES: list[str] = [
    "en",
    "es",
    "fr",
    "de",
    "it",
    "pt",
    "ru",
    "ar",
    "zh",
    "ja",
    "ko",
    "hi",
    "cs",
    "uk",
    "fa",
]
MINI_V5_LANG_INDICES: list[int] = [LANGUAGES.index(lang) for lang in MINI_V5_LANGUAGES]


def compute_mini_v5_shares(
    hours_by_lang: dict[str, float],
    *,
    languages: list[str] | None = None,
    alpha: float = 0.6,
    en_boost: float = 1.20,
) -> list[float]:
    langs = list(MINI_V5_LANGUAGES if languages is None else languages)
    raw = np.array([max(1e-6, hours_by_lang[l]) ** alpha for l in langs], dtype=np.float64)
    if "en" in langs:
        raw[langs.index("en")] *= en_boost
    raw /= raw.sum()
    return raw.tolist()


def apply_mini_v5_language_filter(
    cache: Cache,
    *,
    languages: list[str] | None = None,
    temp_alpha: float = 0.6,
    en_boost: float = 1.20,
    min_vf_frames: int = 40,
    min_vf_penalty: float = 0.25,
    source_weights: dict[str, float] | None = None,
) -> dict[str, float]:
    """Restrict a v5 `Cache` to `languages` with clean-source & `vf>=40` quality weighting."""
    langs = list(MINI_V5_LANGUAGES if languages is None else languages)
    for lang in langs:
        if lang not in LANGUAGES:
            raise ValueError(f"Unknown v5 language {lang!r}; expected one of {LANGUAGES}")
    lang_indices = [LANGUAGES.index(lang) for lang in langs]

    lang_mask = np.isin(cache.a["language"], lang_indices)
    n = len(cache.a["frames"])
    w = np.zeros(n, dtype=np.float64)
    w[lang_mask] = 1.0

    src_map = CLEAN_SOURCE_WEIGHTS if source_weights is None else source_weights
    sources = cache.meta["sources"]
    for src_name, mult in src_map.items():
        if src_name in sources:
            w[cache.a["source"] == sources.index(src_name)] *= float(mult)
    if min_vf_frames > 0 and min_vf_penalty < 1.0:
        w[cache.a["voice_frames"] < min_vf_frames] *= float(min_vf_penalty)

    train = (cache.a["split"] == 0) & lang_mask
    hours_by_lang = {}
    for lang_name, v5_idx in zip(langs, lang_indices):
        m = (cache.a["language"] == v5_idx) & train
        hours_by_lang[lang_name] = float(cache.a["frames"][m].sum()) / 45000.0

    shares = compute_mini_v5_shares(
        hours_by_lang, languages=langs, alpha=temp_alpha, en_boost=en_boost
    )
    assert abs(sum(shares) - 1.0) < 1e-9
    share_map: dict[str, float] = {}
    for share, v5_idx, lang_name in zip(shares, lang_indices, langs):
        m = (cache.a["language"] == v5_idx) & train
        denom = float(np.sum(w[m] * cache.a["frames"][m]))
        assert denom > 0, f"No training frames for Mini language {lang_name}"
        w[cache.a["language"] == v5_idx] *= share / denom
        share_map[lang_name] = round(float(share), 4)

    cache.weights = w
    return share_map


def prune_zero_weight_groups(sampler: Sampler) -> None:
    """Drop zero-weight clips/buckets from `sampler` so excluded languages can never be drawn."""
    new_groups = []
    mass = []
    for b, ids, _cdf in sampler.groups:
        w = sampler.c.weights[ids]
        keep = w > 0.0
        if not np.any(keep):
            continue
        k_ids = ids[keep]
        k_cdf = np.cumsum(w[keep])
        new_groups.append((b, k_ids, k_cdf))
        mass.append(float(k_cdf[-1]))
    assert new_groups, "No positive-weight clips left after language filtering"
    sampler.groups = new_groups
    sampler.mass = np.cumsum(mass)


def shrink_v5_teacher_to_student(
    teacher_fl: FlowLMModel,
    student_fl: FlowLMModel,
) -> dict[str, torch.Tensor]:
    """v5-aware depth + width shrinking from 421M teacher FlowLM to Pokka-Mini v5 student.

    Extends v4 shrinking to handle:
    - 4-norm Gemma-3 sandwich blocks (`norm1_post`, `norm2_post` ranked & sliced by `keep_c`)
    - 50% Partial RoPE (preserves `head_dim=64`, `rotary_dim=32`)
    - 12,160 unified v5 vocabulary (`conditioner.embed.weight`)
    - Basis-aligned `z_proj (d_s -> d_t)` injecting kept residual channels into teacher z-space
    - Verbatim frozen `flow_net`, `out_eos`, `emb_mean`, `emb_std`, `bos_emb`
    """
    src = {k: v.detach().float().clone() for k, v in teacher_fl.state_dict().items()}
    dst = student_fl.state_dict()

    n_t = len(teacher_fl.transformer.layers)
    n_s = len(student_fl.transformer.layers)
    d_t = teacher_fl.dim
    d_s = student_fl.dim
    t_attn = teacher_fl.transformer.layers[0].self_attn
    s_attn = student_fl.transformer.layers[0].self_attn
    heads_t = t_attn.num_heads
    heads_s = s_attn.num_heads
    head_dim = t_attn.attn_dim // heads_t
    kv_t = t_attn.num_kv_heads
    kv_s = s_attn.num_kv_heads
    assert s_attn.attn_dim // heads_s == head_dim, (
        f"Head dim mismatch: teacher={head_dim}, student={s_attn.attn_dim // heads_s}"
    )
    assert heads_s <= heads_t and heads_t % kv_t == 0 and heads_s % kv_s == 0

    kept_layers = select_layers(n_t, n_s)

    # 1. Rank residual channels by summed RMSNorm gains (pre + post norms!) across kept layers + out_norm
    chan_score = src["out_norm.weight"].abs().clone()
    for ti in kept_layers:
        chan_score += src[f"transformer.layers.{ti}.norm1.weight"].abs()
        chan_score += src[f"transformer.layers.{ti}.norm2.weight"].abs()
        if f"transformer.layers.{ti}.norm1_post.weight" in src:
            chan_score += src[f"transformer.layers.{ti}.norm1_post.weight"].abs()
        if f"transformer.layers.{ti}.norm2_post.weight" in src:
            chan_score += src[f"transformer.layers.{ti}.norm2_post.weight"].abs()
    keep_c = chan_score.topk(d_s).indices.sort().values  # [d_s]

    out: dict[str, torch.Tensor] = {}

    # 2. Exact frozen heads & latent stats copied verbatim from teacher
    for k in dst:
        if k.startswith(("flow_net.", "out_eos.")) or k in ("emb_mean", "emb_std", "bos_emb"):
            assert src[k].shape == dst[k].shape, (k, src[k].shape, dst[k].shape)
            out[k] = src[k].to(dst[k].dtype)

    # 3. Residual-sliced non-layer tensors (handles 12,160 vocab automatically)
    out["out_norm.weight"] = src["out_norm.weight"][keep_c]
    out["bos_before_voice"] = src["bos_before_voice"][:, :, keep_c]
    out["speaker_proj_weight"] = src["speaker_proj_weight"][keep_c, :]
    out["input_linear.weight"] = src["input_linear.weight"][keep_c, :]
    assert src["conditioner.embed.weight"].shape[0] == dst["conditioner.embed.weight"].shape[0], (
        f"Vocab mismatch: teacher={src['conditioner.embed.weight'].shape[0]}, "
        f"student={dst['conditioner.embed.weight'].shape[0]}"
    )
    out["conditioner.embed.weight"] = src["conditioner.embed.weight"][:, keep_c]

    # 4. Basis-aligned z_proj (d_s -> d_t): maps kept channels straight back into teacher z positions!
    if "z_proj.weight" in dst:
        zp = torch.zeros_like(dst["z_proj.weight"], dtype=torch.float32)
        zp[keep_c, torch.arange(d_s)] = 1.0
        out["z_proj.weight"] = zp

    # 5. Per-layer shrinking (4-norm + gated_attn + GQA + QK-Norm + value_residual + SwiGLU)
    group_t = torch.arange(heads_t) // (heads_t // kv_t)
    for si, ti in enumerate(kept_layers):
        tp = f"transformer.layers.{ti}"
        sp = f"transformer.layers.{si}"

        out[f"{sp}.norm1.weight"] = src[f"{tp}.norm1.weight"][keep_c]
        out[f"{sp}.norm2.weight"] = src[f"{tp}.norm2.weight"][keep_c]
        if f"{sp}.norm1_post.weight" in dst:
            out[f"{sp}.norm1_post.weight"] = (
                src[f"{tp}.norm1_post.weight"][keep_c]
                if f"{tp}.norm1_post.weight" in src
                else torch.ones(d_s, dtype=torch.float32)
            )
        if f"{sp}.norm2_post.weight" in dst:
            out[f"{sp}.norm2_post.weight"] = (
                src[f"{tp}.norm2_post.weight"][keep_c]
                if f"{tp}.norm2_post.weight" in src
                else torch.ones(d_s, dtype=torch.float32)
            )

        out[f"{sp}.self_attn.q_norm.weight"] = src[f"{tp}.self_attn.q_norm.weight"]
        out[f"{sp}.self_attn.k_norm.weight"] = src[f"{tp}.self_attn.k_norm.weight"]

        w_in = src[f"{tp}.self_attn.in_proj.weight"]
        w_out = src[f"{tp}.self_attn.out_proj.weight"]
        q, gate, k, v = w_in.split(
            [heads_t * head_dim, heads_t * head_dim, kv_t * head_dim, kv_t * head_dim], dim=0
        )
        q = q.reshape(heads_t, head_dim, d_t)
        gate = gate.reshape(heads_t, head_dim, d_t)
        k = k.reshape(kv_t, head_dim, d_t)
        v = v.reshape(kv_t, head_dim, d_t)

        wo_h = w_out.reshape(d_t, heads_t, head_dim)
        h_score = (
            q.square().sum((1, 2))
            + gate.square().sum((1, 2))
            + k[group_t].square().sum((1, 2))
            + v[group_t].square().sum((1, 2))
            + wo_h.square().sum((0, 2))
        )
        keep_h = h_score.topk(heads_s).indices.sort().values
        k_sel = k[group_t[keep_h]].reshape(kv_s, heads_s // kv_s, head_dim, d_t).mean(1)
        v_sel = v[group_t[keep_h]].reshape(kv_s, heads_s // kv_s, head_dim, d_t).mean(1)

        in_narrow = torch.cat(
            [
                q[keep_h].reshape(-1, d_t),
                gate[keep_h].reshape(-1, d_t),
                k_sel.reshape(-1, d_t),
                v_sel.reshape(-1, d_t),
            ],
            dim=0,
        )
        out[f"{sp}.self_attn.in_proj.weight"] = in_narrow[:, keep_c]
        out[f"{sp}.self_attn.out_proj.weight"] = wo_h[keep_c][:, keep_h, :].reshape(
            d_s, heads_s * head_dim
        )

        if f"{sp}.self_attn.v_res_logit" in dst:
            if f"{tp}.self_attn.v_res_logit" in src:
                vr = src[f"{tp}.self_attn.v_res_logit"].reshape(kv_t)
                vr_sel = vr[group_t[keep_h]].reshape(kv_s, heads_s // kv_s).mean(1)
                out[f"{sp}.self_attn.v_res_logit"] = vr_sel.reshape(1, 1, kv_s, 1)
            else:
                out[f"{sp}.self_attn.v_res_logit"] = dst[f"{sp}.self_attn.v_res_logit"].clone()

        l1 = src[f"{tp}.linear1.weight"]
        l2 = src[f"{tp}.linear2.weight"]
        ff_t = l2.shape[1]
        ff_s = dst[f"{sp}.linear2.weight"].shape[1]
        w_g, w_u = l1.split(ff_t, dim=0)
        ff_score = (w_g.norm(dim=1) + w_u.norm(dim=1)) * l2.norm(dim=0)
        keep_ff = ff_score.topk(ff_s).indices.sort().values
        out[f"{sp}.linear1.weight"] = torch.cat([w_g[keep_ff], w_u[keep_ff]], dim=0)[:, keep_c]
        out[f"{sp}.linear2.weight"] = l2[keep_c][:, keep_ff]

    missing = set(dst.keys()) - set(out.keys())
    assert not missing, f"Missing keys in shrink_v5_teacher_to_student: {sorted(missing)}"
    return {k: out[k].to(dst[k].dtype) for k in dst}


def build_v5_mini_distill_models(
    student_model_yaml: str | Path,
    teacher_model_yaml: str | Path,
    teacher_safetensors: str | Path | None,
    args,
    *,
    cfg_coef: float = 2.0,
    eos_distill_weight: float = 0.1,
    z_distill_weight: float = 1.0,
    flow_distill_weight: float = 0.0,
    flow_noise_std: float = 0.5,
    init_student_weights: str | Path | None = None,
    freeze_bottom_layers: int = 0,
    load_mimi_weights: bool = True,
):
    """Build Pokka-Mini v5 student seeded from teacher (or warm-started from an existing Mini ckpt)."""
    t_cfg = load_model_config(str(teacher_model_yaml), {})
    s_cfg = load_model_config(str(student_model_yaml), {})

    teacher_fl = FlowLMModel.from_pydantic_config(
        t_cfg.flow_lm, latent_dim=MIMI_LATENT_DIM, insert_bos_before_voice=True
    )
    teacher_fl.speaker_proj_weight = nn.Parameter(
        torch.zeros((t_cfg.flow_lm.transformer.d_model, MIMI_LATENT_DIM), dtype=torch.float32)
    )

    student_fl = FlowLMModel.from_pydantic_config(
        s_cfg.flow_lm, latent_dim=MIMI_LATENT_DIM, insert_bos_before_voice=True
    )
    student_fl.speaker_proj_weight = nn.Parameter(
        torch.zeros((s_cfg.flow_lm.transformer.d_model, MIMI_LATENT_DIM), dtype=torch.float32)
    )

    mimi = build_mimi(s_cfg.mimi)

    if teacher_safetensors is not None:
        raw = safetensors.torch.load_file(str(teacher_safetensors))
        t_state = {
            k.removeprefix("flow_lm."): v for k, v in raw.items() if k.startswith("flow_lm.")
        }
        teacher_fl.load_state_dict(t_state, strict=True)
        if load_mimi_weights:
            mimi_state = {
                k.removeprefix("mimi."): v for k, v in raw.items() if k.startswith("mimi.")
            }
            mimi.load_state_dict(mimi_state, strict=True)
        del raw

    if init_student_weights is not None:
        s_raw = safetensors.torch.load_file(str(init_student_weights))
        s_state = {
            k.removeprefix("flow_lm."): v for k, v in s_raw.items() if k.startswith("flow_lm.")
        }
        student_fl.load_state_dict(s_state, strict=True)
        del s_raw
    else:
        seeded = shrink_v5_teacher_to_student(teacher_fl, student_fl)
        student_fl.load_state_dict(seeded, strict=True)

    teacher_fl.eval()
    disable_grad(teacher_fl)
    stamp_state_names(teacher_fl)

    mimi.eval()
    disable_grad(mimi)
    stamp_state_names(mimi)

    flow = build_flow(args.flow.type, **args.flow.kwargs)
    disable_grad(student_fl.flow_net)
    disable_grad(student_fl.out_eos)
    disable_grad(flow)
    student_fl.bos_emb.requires_grad_(False)
    if isinstance(student_fl.emb_mean, nn.Parameter):
        student_fl.emb_mean.requires_grad_(False)
    if isinstance(student_fl.emb_std, nn.Parameter):
        student_fl.emb_std.requires_grad_(False)
    if freeze_bottom_layers > 0:
        disable_grad(student_fl.conditioner)
        disable_grad(student_fl.input_linear)
        student_fl.speaker_proj_weight.requires_grad_(False)
        student_fl.bos_before_voice.requires_grad_(False)
        for li in range(min(freeze_bottom_layers, len(student_fl.transformer.layers))):
            disable_grad(student_fl.transformer.layers[li])

    args.distill_cfg_coef = float(cfg_coef)
    args.text_dropout = 0.0
    args.voice_dropout = 0.0

    model = V5DistillModel(
        student_fl,
        flow,
        args,
        eos_distill_weight=eos_distill_weight,
        z_distill_weight=z_distill_weight,
        flow_distill_weight=flow_distill_weight,
        flow_noise_std=flow_noise_std,
    )
    model.__dict__["distill_teacher"] = teacher_fl
    return model, mimi, s_cfg


def _build_polish_adamw(
    model: V5DistillModel,
    args,
    *,
    low_layer_lr_scale: float = 1.0,
    proj_lr_scale: float = 1.0,
) -> torch.optim.Optimizer:
    """Build AdamW with optional per-region lr_scale (bottom layers vs top layers vs z_proj/out_norm)."""
    n_layers = len(model.flow_lm.transformer.layers)
    half = n_layers // 2
    buckets: dict[tuple[float, float], list[nn.Parameter]] = {}
    for name, p in model.named_parameters():
        if not p.requires_grad:
            continue
        wd = args.optim.weight_decay if p.ndim >= 2 else 0.0
        scale = 1.0
        if "z_proj" in name or "out_norm" in name:
            scale = proj_lr_scale
        elif "transformer.layers." in name:
            after = name.split("transformer.layers.", 1)[1]
            idx = int(after.split(".", 1)[0])
            if idx < half:
                scale = low_layer_lr_scale
        elif any(k in name for k in ("conditioner.", "input_linear.", "speaker_proj_weight", "bos_before_voice")):
            scale = low_layer_lr_scale
        buckets.setdefault((scale, wd), []).append(p)
    groups = [
        {"params": params, "lr": args.optim.lr * scale, "lr_scale": scale, "weight_decay": wd}
        for (scale, wd), params in buckets.items()
    ]
    return torch.optim.AdamW(groups, lr=args.optim.lr, betas=(0.9, 0.95), eps=1e-8)


def mini_validation_plans(
    cache: Cache,
    batches: int,
    rank: int,
    world_size: int,
    *,
    languages: list[str] | None = None,
    pin: bool = True,
):
    langs = list(MINI_V5_LANGUAGES if languages is None else languages)
    lang_set = set(langs)
    groups = [(name, LANGUAGES.index(name), None, batches, 32) for name in langs]
    for name in ("pt-BR", "pt-PT", "ar-MSA", "en-US", "en-GB", "en-AU"):
        if name[:2] in lang_set:
            groups.append((name, LANGUAGES.index(name[:2]), VARIETY_TO_IDX[name], 1, 16))
    plans = {}
    for i, (name, lang, variety, count, rows) in enumerate(groups):
        local = []
        if i % world_size == rank:
            sampler = Sampler(
                cache,
                9000 + lang,
                split=1,
                language=lang,
                variety=variety,
                voice_crop_min_frames=0,
                voice_crop_max_frames=0,
                stitch_prob=0.0,
            )
            if sampler.groups:
                for _ in range(count):
                    for batch in sampler.prepare(rows, 32768, pin=pin)["batches"]:
                        frames = int(batch[1].sum())
                        local.append((batch, frames, frames + len(batch[2])))
        plans[name] = (9000 + lang, local)
    return plans


def main():
    wall_start = time.perf_counter()
    p = argparse.ArgumentParser(description="Section 3: Pokka-Mini v5 (12L/8L) Distillation")
    p.add_argument("--run", required=True)
    p.add_argument("--config", default="training/configs/anneal.yaml")
    p.add_argument("--student-model-config", required=True)
    p.add_argument("--teacher-model-config", default="training/configs/model_421m.yaml")
    p.add_argument("--teacher-weights", required=True)
    p.add_argument("--init-student-weights", default=None, help="Optional existing Mini model.safetensors to warm-start Stage 2 polish")
    p.add_argument("--data-root", default=str(V5_ROOT))
    p.add_argument("--languages", nargs="+", default=list(MINI_V5_LANGUAGES))
    p.add_argument("--distill-cfg-coef", type=float, default=1.9)
    p.add_argument("--eos-distill-weight", type=float, default=0.005)
    p.add_argument("--z-distill-weight", type=float, default=1.0)
    p.add_argument("--flow-distill-weight", type=float, default=0.0, help="Weight on 1-step LSD output MSE through frozen flow_net")
    p.add_argument("--flow-noise-std", type=float, default=0.5, help="Noise std for 1-step flow output distillation (0.5 = temp 0.25)")
    p.add_argument("--freeze-bottom-layers", type=int, default=0, help="Optional: freeze embeddings + first K transformer layers")
    p.add_argument("--low-layer-lr-scale", type=float, default=1.0, help="AdamW LR multiplier for bottom half of layers + embeddings")
    p.add_argument("--proj-lr-scale", type=float, default=1.0, help="AdamW LR multiplier for z_proj and out_norm")
    p.add_argument("--input-latent-noise-std", type=float, default=0.10)
    p.add_argument("--min-vf-frames", type=int, default=40)
    p.add_argument("--min-vf-penalty", type=float, default=0.25)
    p.add_argument("--optimizer", choices=["muon", "adamw"], default="muon")
    p.add_argument("--lr", type=float, default=4e-4)
    p.add_argument("--muon-lr", type=float, default=8e-3)
    p.add_argument("--warmup-steps", type=int, default=500)
    p.add_argument("--steps", type=int, default=50000)
    p.add_argument("--ema-decay", type=float, default=0.999)
    p.add_argument("--local-batch-size", type=int, default=32)
    p.add_argument("--frame-budget", type=int, default=65536)
    p.add_argument("--temp-alpha", type=float, default=0.6)
    p.add_argument("--en-boost", type=float, default=1.20)
    p.add_argument("--eval-every", type=int, default=2000)
    p.add_argument("--eval-batches", type=int, default=4)
    p.add_argument("--ckpt-every", type=int, default=2000)
    p.add_argument("--milestone-every", type=int, default=10000)
    p.add_argument("--log-every", type=int, default=50)
    p.add_argument("--stop-check-every", type=int, default=20)
    p.add_argument("--load-workers", type=int, default=4)
    p.add_argument("--seed", type=int, default=47003)
    p.add_argument("--no-mmap", action="store_true")
    p.add_argument("--no-compile", action="store_true")
    p.add_argument("--resume", action="store_true")
    opts = p.parse_args()

    device = init_distributed()
    rank = get_rank()
    world_size = get_world_size()
    is_main = rank == 0

    data_root = Path(opts.data_root)
    run = Path(opts.run)
    if is_main:
        run.mkdir(parents=True, exist_ok=True)
    if world_size > 1:
        dist.barrier()

    if (run / "STOP").exists():
        raise SystemExit("STOP exists; refusing to start")
    if (run / "latest.pt").exists() and not opts.resume:
        raise SystemExit("Existing checkpoint: pass --resume")

    torch.set_num_threads(4)
    torch.manual_seed(opts.seed)
    np.random.seed(opts.seed + rank)
    torch.backends.cuda.matmul.allow_tf32 = True
    torch.backends.cudnn.allow_tf32 = True
    torch.backends.cuda.enable_cudnn_sdp(False)

    args = load_args(opts.config)
    args.model_config = opts.student_model_config
    args.optim.type = opts.optimizer
    args.optim.lr = opts.lr
    args.optim.muon_lr = opts.muon_lr
    args.optim.warmup_steps = opts.warmup_steps
    args.input_latent_noise_std = opts.input_latent_noise_std
    args.ema_decay = opts.ema_decay
    args.max_steps = opts.steps
    args.seed = opts.seed
    args.batch_size = opts.local_batch_size * world_size

    cache = Cache(
        data_root,
        load_workers=opts.load_workers,
        rank=rank,
        use_mmap=not opts.no_mmap,
        prewarm_page_cache=True,
        temp_alpha=opts.temp_alpha,
        **{k: getattr(args, k) for k in _CACHE_DROP_FIELDS},
    )
    mini_langs = list(dict.fromkeys(opts.languages))
    share_map = apply_mini_v5_language_filter(
        cache,
        languages=mini_langs,
        temp_alpha=opts.temp_alpha,
        en_boost=opts.en_boost,
        min_vf_frames=opts.min_vf_frames,
        min_vf_penalty=opts.min_vf_penalty,
    )
    sampler = Sampler(
        cache,
        opts.seed,
        rank=rank,
        text_dropout=0.0,
        voice_dropout=0.0,
        voice_crop_min_frames=args.voice_crop_min_frames,
        voice_crop_max_frames=args.voice_crop_max_frames,
        stitch_prob=args.stitch_prob,
    )
    prune_zero_weight_groups(sampler)

    model, mimi, _ = build_v5_mini_distill_models(
        opts.student_model_config,
        opts.teacher_model_config,
        opts.teacher_weights,
        args,
        cfg_coef=opts.distill_cfg_coef,
        eos_distill_weight=opts.eos_distill_weight,
        z_distill_weight=opts.z_distill_weight,
        flow_distill_weight=opts.flow_distill_weight,
        flow_noise_std=opts.flow_noise_std,
        init_student_weights=opts.init_student_weights,
        freeze_bottom_layers=opts.freeze_bottom_layers,
    )
    model.to(device).train()
    model.distill_teacher.to(device).eval()

    if opts.optimizer == "adamw" and (opts.low_layer_lr_scale != 1.0 or opts.proj_lr_scale != 1.0):
        optimizer = _build_polish_adamw(
            model,
            args,
            low_layer_lr_scale=opts.low_layer_lr_scale,
            proj_lr_scale=opts.proj_lr_scale,
        )
    else:
        optimizer = build_optimizer(model, args, device, rank)
    ema = EMA(model, args.ema_decay) if is_main else None

    legacy_fingerprint = hashlib.sha256(
        f"v5mini:{opts.student_model_config}:{opts.teacher_weights}:{opts.distill_cfg_coef}:{opts.eos_distill_weight}:{','.join(mini_langs)}".encode()
    ).hexdigest()
    using_polish_defaults = (
        opts.init_student_weights is None
        and opts.z_distill_weight == 1.0
        and opts.flow_distill_weight == 0.0
        and opts.flow_noise_std == 0.5
        and opts.freeze_bottom_layers == 0
        and opts.low_layer_lr_scale == 1.0
        and opts.proj_lr_scale == 1.0
    )
    if using_polish_defaults:
        fingerprint = legacy_fingerprint
    else:
        fingerprint = hashlib.sha256(
            f"v5mini:{opts.student_model_config}:{opts.teacher_weights}:{opts.init_student_weights}:{opts.distill_cfg_coef}:{opts.z_distill_weight}:{opts.flow_distill_weight}:{opts.flow_noise_std}:{opts.freeze_bottom_layers}:{opts.low_layer_lr_scale}:{opts.proj_lr_scale}:{opts.eos_distill_weight}:{','.join(mini_langs)}".encode()
        ).hexdigest()

    start = 0
    best = float("inf")
    active_seconds = 0.0

    if opts.resume:
        ck = torch.load(run / "latest.pt", map_location="cpu", weights_only=False)
        assert ck["fingerprint"] == fingerprint
        model.load_state_dict(ck["model"], strict=True)
        optimizer.load_state_dict(ck["optimizer"])
        if ema is not None and ck.get("ema") is not None:
            ema.load_state_dict(ck["ema"])
        if "rank_samplers" in ck and len(ck["rank_samplers"]) == world_size:
            sampler.load_state_dict(ck["rank_samplers"][rank])
        start = ck["step"]
        best = ck["best"]
        active_seconds = ck["active_seconds"]
        del ck
    else:
        torch.manual_seed(opts.seed + 7919 * rank)

    wrapped = model
    if is_torchrun() and world_size > 1:
        wrapped = DDP(
            model,
            device_ids=[device.index],
            broadcast_buffers=False,
            find_unused_parameters=False,
        )

    if not opts.no_compile:
        torch._dynamo.config.cache_size_limit = 32
        layer_compile_opts = {"max_autotune": True, "max_autotune_gemm_backends": "ATEN"}
        for layer in model.flow_lm.transformer.layers:
            layer.compile(dynamic=True, options=layer_compile_opts)
        for layer in model.distill_teacher.transformer.layers:
            layer.compile(dynamic=True, options=layer_compile_opts)

    if is_main:
        total_flow = sum(p.numel() for p in model.flow_lm.parameters())
        trainable = sum(p.numel() for p in model.parameters() if p.requires_grad)
        atomic_json(
            run / "config.json",
            {
                "options": vars(opts),
                "world_size": world_size,
                "global_batch_size": opts.local_batch_size * world_size,
                "layers": len(model.flow_lm.transformer.layers),
                "d_model": model.flow_lm.dim,
                "z_dim": model.flow_lm.z_proj.out_features if model.flow_lm.z_proj is not None else None,
                "flow_lm_parameters": total_flow,
                "trainable_parameters": trainable,
                "languages": mini_langs,
                "language_shares": share_map,
                "teacher_weights": opts.teacher_weights,
                "distill_cfg_coef": opts.distill_cfg_coef,
                "eos_distill_weight": opts.eos_distill_weight,
            },
        )
        print(
            f"V5_MINI_DISTILL_START layers={len(model.flow_lm.transformer.layers)} "
            f"d_model={model.flow_lm.dim} flow_lm={total_flow/1e6:.2f}M trainable={trainable/1e6:.2f}M "
            f"cfg={opts.distill_cfg_coef} eos_w={opts.eos_distill_weight}",
            flush=True,
        )

    stop = False

    def request_stop(*_):
        nonlocal stop
        stop = True

    signal.signal(signal.SIGTERM, request_stop)
    signal.signal(signal.SIGUSR1, request_stop)

    committed_sampler = sampler.state_dict()

    def checkpoint(step: int, is_best: bool = False):
        if world_size > 1:
            rank_samplers = [None] * world_size if is_main else None
            dist.gather_object(committed_sampler, rank_samplers, dst=0)
        else:
            rank_samplers = [committed_sampler]
        if not is_main:
            return
        payload = {
            "step": step,
            "model": model.state_dict(),
            "optimizer": optimizer.state_dict(),
            "ema": ema.state_dict() if ema is not None else None,
            "rank_samplers": rank_samplers,
            "fingerprint": fingerprint,
            "best": best,
            "active_seconds": active_seconds,
        }
        dest = run / "latest.pt"
        tmp = dest.with_suffix(".partial")
        torch.save(payload, tmp)
        tmp.replace(dest)
        if is_best:
            link = run / "best.partial"
            link.unlink(missing_ok=True)
            os.link(dest, link)
            link.replace(run / "best.pt")
        print("CHECKPOINT", step, dest, flush=True)

    log = (run / "progress.jsonl").open("a", buffering=1) if is_main else None
    plans = mini_validation_plans(cache, opts.eval_batches, rank, world_size, languages=mini_langs)
    pool = ThreadPoolExecutor(max_workers=1)
    future = pool.submit(sampler.prepare, opts.local_batch_size, opts.frame_budget)
    last_step = start

    if start == 0:
        val0 = validate_distill(model, plans, device, world_size)
        score0 = float(np.mean([val0[l]["loss"] for l in mini_langs]))
        z0 = float(np.mean([val0[l]["distill_mse"] for l in mini_langs]))
        f0 = float(np.mean([val0[l]["flow_mse"] for l in mini_langs]))
        e0 = float(np.mean([val0[l]["eos_mse"] for l in mini_langs]))
        if is_main:
            print(
                f"VALIDATION 0 macro_loss={score0:.5f} macro_flow={f0:.5f} macro_z={z0:.5f} macro_eos={e0:.5f}",
                json.dumps({l: round(val0[l]["flow_mse"] if opts.flow_distill_weight > 0 else val0[l]["distill_mse"], 5) for l in mini_langs}),
                flush=True,
            )

    try:
        for step in range(start, opts.steps):
            began = time.perf_counter()
            plan = future.result()
            committed_sampler = plan["state"]
            future = pool.submit(sampler.prepare, opts.local_batch_size, opts.frame_budget)

            mean_frames = torch.tensor(float(plan["frames"]), device=device)
            if world_size > 1:
                dist.all_reduce(mean_frames, op=dist.ReduceOp.AVG)

            lr = lr_at(step, args)
            for group in optimizer.param_groups:
                group["lr"] = lr * group.get("lr_scale", 1.0)
            optimizer.zero_grad(set_to_none=True)

            loss_accum = torch.zeros((), device=device)
            flow_accum = torch.zeros((), device=device)
            eos_accum = torch.zeros((), device=device)
            n_mb = len(plan["batches"])
            for mi, batch in enumerate(plan["batches"]):
                if isinstance(wrapped, DDP):
                    wrapped.require_backward_grad_sync = mi == n_mb - 1
                frames_mb = int(batch[1].sum())
                examples = len(batch[2])
                weight = (frames_mb + examples) / (mean_frames + opts.local_batch_size)
                z, mask, texts, voice, counts = to_device(batch, device)
                with torch.autocast("cuda", dtype=torch.bfloat16):
                    loss, metrics = wrapped(
                        z, mask, texts, voice, update_stats=False, num_voice_prompt_frames=counts
                    )
                (loss * weight).backward()
                loss_accum = loss_accum + loss.detach() * weight
                flow_accum = flow_accum + metrics["flow_mse"] * weight
                eos_accum = eos_accum + metrics["eos_mse"] * weight

            last_step = step + 1
            norm = torch.nn.utils.clip_grad_norm_(
                [p for p in model.parameters() if p.requires_grad], args.optim.max_norm
            )
            optimizer.step()
            if ema is not None:
                ema.update(model)

            elapsed = time.perf_counter() - began
            active_seconds += elapsed

            do_log = (
                (last_step % opts.log_every == 0)
                or (last_step == opts.steps)
                or (last_step <= start + 5)
            )
            if do_log:
                if world_size > 1:
                    dist.all_reduce(loss_accum, op=dist.ReduceOp.AVG)
                    dist.all_reduce(flow_accum, op=dist.ReduceOp.AVG)
                    dist.all_reduce(eos_accum, op=dist.ReduceOp.AVG)
                lv = float(loss_accum.item())
                fv = float(flow_accum.item())
                ev = float(eos_accum.item())
                nv = float(norm.item())
                if not np.isfinite(lv) or not np.isfinite(nv):
                    raise RuntimeError(f"Nonfinite at step {last_step}: loss={lv} norm={nv}")
                if is_main:
                    r = {
                        "step": last_step,
                        "lr": lr,
                        "loss": round(lv, 6),
                        "flow_mse": round(fv, 6),
                        "eos_mse": round(ev, 6),
                        "grad_norm": round(nv, 4),
                        "seconds": round(elapsed, 4),
                    }
                    assert log is not None
                    log.write(json.dumps({"type": "train", **r}) + "\n")
                    print("TRAIN", json.dumps(r), flush=True)

            should_stop = False
            if last_step % opts.stop_check_every == 0:
                should_stop = stop or (run / "STOP").exists()
                if world_size > 1:
                    flag = torch.tensor(int(should_stop), device=device)
                    dist.all_reduce(flag, op=dist.ReduceOp.MAX)
                    should_stop = bool(flag.item())

            evaluate = last_step % opts.eval_every == 0 or last_step == opts.steps
            save = evaluate or should_stop or last_step % opts.ckpt_every == 0

            score = float("inf")
            if evaluate:
                val = validate_distill(model, plans, device, world_size)
                score = float(np.mean([val[l]["loss"] for l in mini_langs]))
                mz = float(np.mean([val[l]["distill_mse"] for l in mini_langs]))
                mf = float(np.mean([val[l]["flow_mse"] for l in mini_langs]))
                me = float(np.mean([val[l]["eos_mse"] for l in mini_langs]))
                if is_main:
                    assert log is not None
                    log.write(
                        json.dumps({"type": "validation", "step": last_step, "macro_loss": score, "macro_flow": mf, "macro_z": mz, "macro_eos": me, "metrics": val})
                        + "\n"
                    )
                    print(
                        f"VALIDATION {last_step} macro_loss={score:.5f} macro_flow={mf:.5f} macro_z={mz:.5f} macro_eos={me:.5f}",
                        json.dumps({l: round(val[l]["flow_mse"] if opts.flow_distill_weight > 0 else val[l]["distill_mse"], 5) for l in mini_langs}),
                        flush=True,
                    )

            if save:
                improved = evaluate and score < best
                if improved:
                    best = score
                checkpoint(last_step, improved)
                if world_size > 1:
                    dist.barrier()

            if is_main and opts.milestone_every > 0 and last_step % opts.milestone_every == 0:
                export_pocket_safetensors(
                    run / f"milestone_{last_step:08d}.safetensors", model.flow_lm, mimi, ema
                )

            if should_stop:
                break

        if is_main:
            export_pocket_safetensors(run / "model.safetensors", model.flow_lm, mimi, ema)
            summary = {
                "step": last_step,
                "layers": len(model.flow_lm.transformer.layers),
                "d_model": model.flow_lm.dim,
                "languages": mini_langs,
                "best_macro_loss": best if np.isfinite(best) else None,
                "distill_cfg_coef": opts.distill_cfg_coef,
                "eos_distill_weight": opts.eos_distill_weight,
                "wall_seconds": time.perf_counter() - wall_start,
                "active_seconds": active_seconds,
                "complete": last_step == opts.steps,
            }
            atomic_json(run / "summary.json", summary)
            print("V5_MINI_COMPLETE", json.dumps(summary), flush=True)
    finally:
        pool.shutdown(wait=True)
        if log is not None:
            log.close()
        if world_size > 1 and dist.is_initialized():
            dist.destroy_process_group()


if __name__ == "__main__":
    main()
