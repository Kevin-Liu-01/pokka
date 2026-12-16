"""Stage 2C: Fixed-CFG Single-Pass (B=1) Self-Distillation for 421M Pokka v5 Flagship.

Freezes `v5-anneal` as teacher (`B=2` at `cfg*`) and initializes the 421M student verbatim from
`v5-anneal` with `flow_net`, `out_eos`, `emb_mean`, `emb_std`, `bos_emb` frozen.
Student runs single-pass conditional forward (`B=1`, `text_dropout=0`, `voice_dropout=0`) using
v5 Prefix-LM `flex_attention` to match:
    L = MSE(z_student, z_target) + 0.1 * MSE(out_eos(z_student), out_eos(z_target))
where `z_target = z_uncond + cfg* * (z_cond - z_uncond)`.

Exports `pokka-v5-421m-b1.safetensors` (+ `model.safetensors`) ready for B=1 MLX Q4 + Vocos Q8.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import shutil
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
from training.modules.model import TrainableTTS
from training.modules.samplers import build_flow
from training.modules.utils import disable_grad, stamp_state_names
from training.train_utils import build_optimizer, lr_at

from pocket_tts.models.flow_lm import FlowLMModel
from pocket_tts.models.mimi import build_mimi
from pokka.constants import V5_ROOT
from pokka.data.cache import Cache, to_device
from pokka.data.shards import atomic_json
from pokka.train_lib.anneal import (
    CLEAN_SOURCE_WEIGHTS,
    apply_anneal_language_set,
)
from pokka.train_lib.pretrain import (
    _CACHE_DROP_FIELDS,
    check_stop_requested,
    init_training_run,
    load_args,
    save_checkpoint_atomic,
    v52_fingerprint_parts,
    validation_plans,
)

MIMI_LATENT_DIM = 32


class V5DistillModel(TrainableTTS):
    """TrainableTTS subclass supporting z-MSE, EOS-logit MSE, and flow-aware 1-step output distillation.

    Works identically for both Stage 2C (421M B=1 self-distill) and Section 3 (Pokka-Mini v5
    12L/8L depth+width+CFG distill + flow-aware Stage 2 polish), keeping `external/pocket-tts` untouched.
    """

    def __init__(
        self,
        flow_lm: FlowLMModel,
        flow,
        args,
        *,
        eos_distill_weight: float = 0.1,
        z_distill_weight: float = 1.0,
        flow_distill_weight: float = 0.0,
        flow_noise_std: float = 0.5,
    ):
        super().__init__(flow_lm, flow, args)
        self.eos_distill_weight = float(eos_distill_weight)
        self.z_distill_weight = float(z_distill_weight)
        self.flow_distill_weight = float(flow_distill_weight)
        self.flow_noise_std = float(flow_noise_std)

    def forward(
        self,
        latents: torch.Tensor,
        mask: torch.Tensor,
        text_tokens: list[torch.Tensor],
        voice_latents: torch.Tensor,
        update_stats: bool = False,
        num_voice_prompt_frames: torch.Tensor | None = None,
        z_target: torch.Tensor | None = None,
    ) -> tuple[torch.Tensor, dict[str, torch.Tensor]]:
        fl = self.flow_lm
        normalized_latents = (latents - fl.emb_mean) / fl.emb_std
        inputs = (normalized_latents, text_tokens, voice_latents, num_voice_prompt_frames)

        backbone_latents = normalized_latents
        if self.training and self.args.input_latent_noise_std > 0.0:
            sigma = (
                torch.rand(
                    (normalized_latents.shape[0], 1, 1),
                    device=normalized_latents.device,
                    dtype=normalized_latents.dtype,
                )
                * self.args.input_latent_noise_std
            )
            backbone_latents = normalized_latents + sigma * torch.randn_like(normalized_latents)
        backbone_inputs = (backbone_latents, text_tokens, voice_latents, num_voice_prompt_frames)
        z = self.backbone_z(fl, *backbone_inputs, cfg_dropout=False)

        z_t = self.teacher_z(*inputs) if z_target is None else z_target
        shifted_mask = torch.cat([mask[:, :1], mask[:, :-1]], dim=1)
        denom = shifted_mask.sum().clamp(min=1)

        z_mse = ((z - z_t).square().mean(dim=-1) * shifted_mask).sum() / denom
        loss = self.z_distill_weight * z_mse

        if self.flow_distill_weight > 0.0:
            valid = mask.bool()
            z_v = z[valid]
            if z_v.shape[0] > 0:
                zt_v = z_t[valid].to(z_v.dtype)
                n_v = z_v.shape[0]
                s_t = torch.zeros((n_v, 1), device=z_v.device, dtype=z_v.dtype)
                t_t = torch.ones((n_v, 1), device=z_v.device, dtype=z_v.dtype)
                eps = torch.randn((n_v, fl.ldim), device=z_v.device, dtype=z_v.dtype) * self.flow_noise_std
                v_s = fl.flow_net(z_v, s_t, t_t, eps)
                with torch.no_grad():
                    v_t = fl.flow_net(zt_v, s_t, t_t, eps)
                # 1-step LSD output is y = eps + v, so (y_s - y_t) == (v_s - v_t) for matched eps.
                flow_mse = (v_s - v_t).square().mean()
            else:
                flow_mse = torch.zeros_like(z_mse)
            loss = loss + self.flow_distill_weight * flow_mse
        else:
            flow_mse = torch.zeros_like(z_mse)

        if self.eos_distill_weight > 0.0:
            eos_s = fl.out_eos(z).squeeze(-1)
            with torch.no_grad():
                eos_t = fl.out_eos(z_t.to(fl.out_eos.weight.dtype)).squeeze(-1)
            eos_mse = ((eos_s - eos_t).square() * shifted_mask).sum() / denom
            loss = loss + self.eos_distill_weight * eos_mse
        else:
            eos_mse = torch.zeros_like(z_mse)

        return loss, {
            "distill_mse": z_mse.detach(),
            "flow_mse": flow_mse.detach(),
            "eos_mse": eos_mse.detach(),
            "loss": loss.detach(),
        }


def _build_flow_lm(cfg) -> FlowLMModel:
    fl = FlowLMModel.from_pydantic_config(
        cfg.flow_lm, latent_dim=MIMI_LATENT_DIM, insert_bos_before_voice=True
    )
    fl.speaker_proj_weight = nn.Parameter(
        torch.zeros((cfg.flow_lm.transformer.d_model, MIMI_LATENT_DIM), dtype=torch.float32)
    )
    return fl


def build_v5_b1_distill_models(
    model_yaml: str | Path,
    teacher_safetensors: str | Path | None,
    args,
    *,
    cfg_coef: float = 2.0,
    eos_distill_weight: float = 0.1,
    load_mimi_weights: bool = True,
):
    """Build 421M teacher + 421M student (initialized verbatim from teacher with heads frozen)."""
    cfg = load_model_config(str(model_yaml), {})

    teacher_fl = _build_flow_lm(cfg)
    student_fl = _build_flow_lm(cfg)
    mimi = build_mimi(cfg.mimi)

    if teacher_safetensors is not None:
        raw = safetensors.torch.load_file(str(teacher_safetensors))
        t_state = {
            k.removeprefix("flow_lm."): v for k, v in raw.items() if k.startswith("flow_lm.")
        }
        teacher_fl.load_state_dict(t_state, strict=True)
        student_fl.load_state_dict(t_state, strict=True)
        if load_mimi_weights:
            mimi_state = {
                k.removeprefix("mimi."): v for k, v in raw.items() if k.startswith("mimi.")
            }
            mimi.load_state_dict(mimi_state, strict=True)
        del raw
    else:
        student_fl.load_state_dict(teacher_fl.state_dict(), strict=True)

    # Freeze teacher, mimi, and student's flow_net, out_eos, bos_emb, emb_mean, emb_std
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

    args.distill_cfg_coef = float(cfg_coef)
    args.text_dropout = 0.0
    args.voice_dropout = 0.0

    model = V5DistillModel(
        student_fl, flow, args, eos_distill_weight=eos_distill_weight
    )
    model.__dict__["distill_teacher"] = teacher_fl
    return model, mimi, cfg


@torch.no_grad()
def validate_distill(model, plans, device, world_size: int = 1):
    was_training = model.training
    model.eval()
    sums = torch.zeros((len(plans), 5), dtype=torch.float64, device=device)
    cuda = device.type == "cuda"
    try:
        with torch.random.fork_rng(devices=[device] if cuda else []):
            for i, (seed, batches) in enumerate(plans.values()):
                torch.manual_seed(seed)
                for batch, _frames, eos_steps in batches:
                    z, mask, text, voice, counts = to_device(batch, device)
                    with torch.autocast(device.type, dtype=torch.bfloat16, enabled=cuda):
                        _, metrics = model(z, mask, text, voice, num_voice_prompt_frames=counts)
                    sums[i, 0] += float(metrics["distill_mse"]) * eos_steps
                    sums[i, 1] += float(metrics["eos_mse"]) * eos_steps
                    sums[i, 2] += float(metrics["loss"]) * eos_steps
                    sums[i, 3] += float(metrics.get("flow_mse", 0.0)) * eos_steps
                    sums[i, 4] += eos_steps
    finally:
        model.train(was_training)
    if world_size > 1:
        dist.all_reduce(sums)
    out = {}
    for name, (zm, em, tot, fm, n) in zip(plans, sums.cpu().tolist()):
        if n:
            out[name] = {
                "distill_mse": zm / n,
                "flow_mse": fm / n,
                "eos_mse": em / n,
                "loss": tot / n,
            }
    return out


def build_arg_parser() -> argparse.ArgumentParser:
    p = argparse.ArgumentParser(description="Stage 2C: Pokka Fixed-CFG B=1 Self-Distillation")
    p.add_argument("--run", required=True)
    p.add_argument("--config", default="training/configs/anneal.yaml")
    p.add_argument(
        "--model-config",
        default=None,
        help="Optional model YAML override (defaults to `model_config` inside --config)",
    )
    p.add_argument("--teacher-weights", required=True, help="Stage 2B anneal model.safetensors")
    p.add_argument("--data-root", default=None)
    p.add_argument(
        "--language-set",
        choices=["all25", "mini15"],
        default="all25",
        help="Language subset for B=1 self-distillation ('all25' default, 'mini15' for Shared-15 Native Mini)",
    )
    p.add_argument("--distill-cfg-coef", type=float, default=2.0)
    p.add_argument("--eos-distill-weight", type=float, default=0.005)
    p.add_argument("--input-latent-noise-std", type=float, default=0.10)
    p.add_argument("--stitch-prob", type=float, default=None)
    p.add_argument(
        "--exclude-ids",
        default=None,
        help="Optional exclusion JSONL path or comma-separated paths (defaults to config `exclude_ids`)",
    )
    from pokka.data.data_controls_v52 import add_v52_data_control_args

    add_v52_data_control_args(p)
    p.add_argument("--optimizer", choices=["muon", "adamw"], default="muon")
    p.add_argument("--lr", type=float, default=5e-5)
    p.add_argument("--muon-lr", type=float, default=1e-3)
    p.add_argument("--warmup-steps", type=int, default=300)
    p.add_argument("--steps", type=int, default=12000)
    p.add_argument("--ema-decay", type=float, default=0.9985)
    p.add_argument("--min-vf-frames", type=int, default=40)
    p.add_argument("--min-vf-penalty", type=float, default=0.25)
    p.add_argument("--local-batch-size", type=int, default=32)
    p.add_argument("--frame-budget", type=int, default=None)
    p.add_argument("--temp-alpha", type=float, default=0.6)
    p.add_argument("--urdu-share-cap", type=float, default=1.0)
    p.add_argument("--eval-every", type=int, default=1000)
    p.add_argument("--eval-batches", type=int, default=4)
    p.add_argument("--ckpt-every", type=int, default=2000)
    p.add_argument("--milestone-every", type=int, default=4000)
    p.add_argument(
        "--milestone-steps",
        nargs="+",
        type=int,
        default=None,
        help="Optional explicit step list for milestone safetensors exports (overrides --milestone-every)",
    )
    p.add_argument("--export-name", default="pokka-v5-421m-b1.safetensors")
    p.add_argument("--log-every", type=int, default=50)
    p.add_argument("--stop-check-every", type=int, default=20)
    p.add_argument("--load-workers", type=int, default=4)
    p.add_argument("--seed", type=int, default=47002)
    p.add_argument("--no-mmap", action="store_true")
    p.add_argument("--no-compile", action="store_true")
    p.add_argument("--resume", action="store_true")
    return p


def resolve_distill_args(opts: argparse.Namespace, world_size: int):
    """Merge CLI flags onto the loaded `V5Args` (including opt-in v5.2 data controls)."""
    args = load_args(opts.config)
    if opts.model_config:
        args.model_config = opts.model_config
    opts.model_config = args.model_config
    args.optim.type = opts.optimizer
    args.optim.lr = opts.lr
    args.optim.muon_lr = opts.muon_lr
    args.optim.warmup_steps = opts.warmup_steps
    args.input_latent_noise_std = opts.input_latent_noise_std
    if opts.stitch_prob is not None:
        args.stitch_prob = opts.stitch_prob
    if opts.exclude_ids is not None:
        args.exclude_ids = opts.exclude_ids or None
    from pokka.data.data_controls_v52 import resolve_v52_data_control_args

    resolve_v52_data_control_args(opts, args)
    opts.data_root = opts.data_root or args.data_root or str(V5_ROOT)
    args.data_root = opts.data_root
    opts.frame_budget = opts.frame_budget if opts.frame_budget is not None else (args.frame_budget or 65536)
    args.frame_budget = opts.frame_budget
    opts.exclude_ids = args.exclude_ids
    opts.stitch_prob = args.stitch_prob
    args.ema_decay = opts.ema_decay
    args.max_steps = opts.steps
    args.seed = opts.seed
    args.batch_size = opts.local_batch_size * world_size
    return args


def main():
    wall_start = time.perf_counter()
    p = build_arg_parser()
    opts = p.parse_args()

    device = init_distributed()
    rank = get_rank()
    world_size = get_world_size()
    is_main = rank == 0

    args = resolve_distill_args(opts, world_size)

    data_root = Path(opts.data_root)
    run = Path(opts.run)
    init_training_run(run, resume=opts.resume, seed=opts.seed, rank=rank, world_size=world_size)

    cache = Cache(
        data_root,
        load_workers=opts.load_workers,
        rank=rank,
        use_mmap=not opts.no_mmap,
        prewarm_page_cache=True,
        temp_alpha=opts.temp_alpha,
        urdu_share_cap=opts.urdu_share_cap,
        **{k: getattr(args, k) for k in _CACHE_DROP_FIELDS},
    )
    active_languages, mix_report = apply_anneal_language_set(
        cache,
        opts.language_set,
        temp_alpha=opts.temp_alpha,
        min_vf_frames=opts.min_vf_frames,
        min_vf_penalty=opts.min_vf_penalty,
    )
    from pokka.data.data_controls_v52 import (
        apply_v52_cache_controls,
        build_v52_train_sampler,
    )

    use_v52_source_pass = bool(args.lang_source_weights or args.lang_source_max_share)
    v52_controls = apply_v52_cache_controls(
        cache,
        args,
        active_languages=active_languages,
        is_main=is_main,
        flat_source_weights=CLEAN_SOURCE_WEIGHTS if use_v52_source_pass else None,
        min_vf_frames=opts.min_vf_frames,
        min_vf_penalty=opts.min_vf_penalty,
        log_prefix="DISTILL_B1",
    )
    if v52_controls["source_report"] is not None:
        mix_report = v52_controls["source_report"]["per_lang_summary"]
    excluded_ids = v52_controls["excluded_ids"]
    sampler = build_v52_train_sampler(
        cache,
        seed=opts.seed,
        rank=rank,
        args=args,
        controls=v52_controls,
        text_dropout=0.0,
        voice_dropout=0.0,
    )
    if opts.language_set == "mini15":
        from pokka.train_lib.distill_mini import prune_zero_weight_groups

        prune_zero_weight_groups(sampler)

    model, mimi, _ = build_v5_b1_distill_models(
        args.model_config,
        opts.teacher_weights,
        args,
        cfg_coef=opts.distill_cfg_coef,
        eos_distill_weight=opts.eos_distill_weight,
    )
    model.to(device).train()
    model.distill_teacher.to(device).eval()

    optimizer = build_optimizer(model, args, device, rank)
    ema = EMA(model, args.ema_decay) if is_main else None

    fp_parts = v52_fingerprint_parts(args, opts.language_set)
    fp_suffix = (":" + ":".join(fp_parts)) if fp_parts else ""
    fingerprint = hashlib.sha256(
        f"v5b1:{args.model_config}:{opts.teacher_weights}:{opts.distill_cfg_coef}:{opts.eos_distill_weight}{fp_suffix}".encode()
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
        trainable = sum(p.numel() for p in model.parameters() if p.requires_grad)
        atomic_json(
            run / "config.json",
            {
                "options": vars(opts),
                "model_config": args.model_config,
                "world_size": world_size,
                "global_batch_size": opts.local_batch_size * world_size,
                "language_set": opts.language_set,
                "active_languages": active_languages,
                "stitch_prob": args.stitch_prob,
                "exclude_ids": args.exclude_ids,
                "excluded_count": len(excluded_ids),
                "reference_blocklist": args.reference_blocklist,
                "blocked_refs_count": len(v52_controls["blocked_refs"]),
                "reference_masks": args.reference_masks,
                "voice_masks_count": len(v52_controls["voice_masks"]),
                "target_trim_path": args.target_trim_path,
                "target_trim_report": v52_controls["trim_report"],
                "lang_source_weights": args.lang_source_weights,
                "lang_source_max_share": args.lang_source_max_share,
                "clip_quality_path": args.clip_quality_path,
                "clip_quality_strength": args.clip_quality_strength,
                "clip_quality_report": v52_controls["quality_report"],
                "mix_report": mix_report,
                "trainable_parameters": trainable,
                "teacher_weights": opts.teacher_weights,
                "distill_cfg_coef": opts.distill_cfg_coef,
                "eos_distill_weight": opts.eos_distill_weight,
            },
        )
        print(
            f"V5_B1_DISTILL_START cfg={opts.distill_cfg_coef} eos_w={opts.eos_distill_weight} "
            f"trainable={trainable/1e6:.2f}M",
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
        save_checkpoint_atomic(run, payload, step, is_best)

    log = (run / "progress.jsonl").open("a", buffering=1) if is_main else None
    plans = validation_plans(
        cache, opts.eval_batches, rank, world_size, languages=active_languages
    )
    milestone_steps_set = set(opts.milestone_steps) if opts.milestone_steps else None
    pool = ThreadPoolExecutor(max_workers=1)
    future = pool.submit(sampler.prepare, opts.local_batch_size, opts.frame_budget)
    last_step = start

    if start == 0:
        val0 = validate_distill(model, plans, device, world_size)
        score0 = float(np.mean([val0[l]["loss"] for l in active_languages]))
        z0 = float(np.mean([val0[l]["distill_mse"] for l in active_languages]))
        e0 = float(np.mean([val0[l]["eos_mse"] for l in active_languages]))
        if is_main:
            print(
                f"VALIDATION 0 macro_loss={score0:.5f} macro_z={z0:.5f} macro_eos={e0:.5f} "
                f"en_z={val0['en']['distill_mse']:.5f} en_eos={val0['en']['eos_mse']:.5f}",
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
                    dist.all_reduce(eos_accum, op=dist.ReduceOp.AVG)
                lv = float(loss_accum.item())
                ev = float(eos_accum.item())
                nv = float(norm.item())
                if not np.isfinite(lv) or not np.isfinite(nv):
                    raise RuntimeError(f"Nonfinite at step {last_step}: loss={lv} norm={nv}")
                if is_main:
                    r = {
                        "step": last_step,
                        "lr": lr,
                        "loss": round(lv, 6),
                        "eos_mse": round(ev, 6),
                        "grad_norm": round(nv, 4),
                        "seconds": round(elapsed, 4),
                    }
                    assert log is not None
                    log.write(json.dumps({"type": "train", **r}) + "\n")
                    print("TRAIN", json.dumps(r), flush=True)

            should_stop = (
                check_stop_requested(stop, run, device, world_size)
                if last_step % opts.stop_check_every == 0
                else False
            )

            evaluate = last_step % opts.eval_every == 0 or last_step == opts.steps
            save = evaluate or should_stop or last_step % opts.ckpt_every == 0

            score = float("inf")
            if evaluate:
                val = validate_distill(model, plans, device, world_size)
                score = float(np.mean([val[l]["loss"] for l in active_languages]))
                mz = float(np.mean([val[l]["distill_mse"] for l in active_languages]))
                me = float(np.mean([val[l]["eos_mse"] for l in active_languages]))
                if is_main:
                    assert log is not None
                    log.write(
                        json.dumps({"type": "validation", "step": last_step, "macro_loss": score, "macro_z": mz, "macro_eos": me, "metrics": val})
                        + "\n"
                    )
                    print(
                        f"VALIDATION {last_step} macro_loss={score:.5f} macro_z={mz:.5f} macro_eos={me:.5f} "
                        f"en_z={val['en']['distill_mse']:.5f} en_eos={val['en']['eos_mse']:.5f}",
                        flush=True,
                    )

            if save:
                improved = evaluate and score < best
                if improved:
                    best = score
                checkpoint(last_step, improved)
                if world_size > 1:
                    dist.barrier()

            save_milestone = (
                (last_step in milestone_steps_set)
                if milestone_steps_set is not None
                else (opts.milestone_every > 0 and last_step % opts.milestone_every == 0)
            )
            if is_main and save_milestone:
                export_pocket_safetensors(
                    run / f"milestone_{last_step:08d}.safetensors", model.flow_lm, mimi, ema
                )

            if should_stop:
                break

        if is_main:
            out_model = run / "model.safetensors"
            export_pocket_safetensors(out_model, model.flow_lm, mimi, ema)
            if opts.export_name and opts.export_name != out_model.name:
                shutil.copy2(out_model, run / opts.export_name)
            summary = {
                "step": last_step,
                "best_macro_loss": best if np.isfinite(best) else None,
                "distill_cfg_coef": opts.distill_cfg_coef,
                "eos_distill_weight": opts.eos_distill_weight,
                "wall_seconds": time.perf_counter() - wall_start,
                "active_seconds": active_seconds,
                "complete": last_step == opts.steps,
            }
            atomic_json(run / "summary.json", summary)
            print("V5_B1_COMPLETE", json.dumps(summary), flush=True)
    finally:
        pool.shutdown(wait=True)
        if log is not None:
            log.close()
        if world_size > 1 and dist.is_initialized():
            dist.destroy_process_group()


if __name__ == "__main__":
    main()
