"""25-language Pokka v5 cached trainer supporting single-GPU, multi-GPU DDP, scratch, and warm-start.

Upgrades over v4:
  - 421M v5 architecture: 12,160 vocab, 50% Partial RoPE, 4-norm Gemma-3 blocks, Prefix-LM flex_attention
  - Online v5 data augmentations: EN/FR/RU word+sentence dropout, AR-MSA 80/20, random 2-6s voice cropping,
    and ~15% multi-sentence same-speaker clip stitching
"""

from __future__ import annotations

import argparse
import hashlib
import json
import os
import signal
import time
from collections import deque
from concurrent.futures import ThreadPoolExecutor
from dataclasses import dataclass, field
from pathlib import Path

import numpy as np
import torch
import torch.distributed as dist
import yaml
from torch.nn.parallel import DistributedDataParallel as DDP
from training.args import TrainArgs, _from_dict
from training.checkpointing import EMA, export_pocket_safetensors
from training.distributed import (
    get_rank,
    get_world_size,
    init_distributed,
    is_torchrun,
)
from training.modules.builders import build_models

from pokka.constants import LANGUAGES, V5_ROOT, VARIETY_TO_IDX
from pokka.data.cache import Cache, Sampler, to_device
from pokka.data.shards import atomic_json

_CACHE_DROP_FIELDS = (
    "en_word_drop_prob",
    "en_sent_drop_prob",
    "fr_word_drop_prob",
    "fr_sent_drop_prob",
    "ru_word_drop_prob",
    "ru_sent_drop_prob",
    "arabic_diacritic_keep_prob",
    "arabic_diacritic_strip_prob",
    "arabic_diacritic_partial_prob",
    "variety_tag_keep_prob",
)


@dataclass
class V5Args(TrainArgs):
    en_word_drop_prob: float = 0.15
    en_sent_drop_prob: float = 0.05
    fr_word_drop_prob: float = 0.15
    fr_sent_drop_prob: float = 0.05
    ru_word_drop_prob: float = 0.15
    ru_sent_drop_prob: float = 0.05
    arabic_diacritic_keep_prob: float = 0.80
    arabic_diacritic_strip_prob: float = 0.20
    arabic_diacritic_partial_prob: float = 0.00
    variety_tag_keep_prob: float = 0.70
    voice_crop_min_frames: int = 25
    voice_crop_max_frames: int = 75
    stitch_prob: float = 0.15
    prefix_lm_seq_align: int = 16
    exclude_ids: str | list[str] | None = None
    voice_lead_prob: float = 0.0
    voice_lead_max_frames: int = 8
    reference_blocklist: str | None = None
    reference_masks: str | None = None
    target_trim_path: str | None = None
    target_trim_min_frames: int = 12
    lang_source_weights: dict[str, dict[str, float]] = field(default_factory=dict)
    lang_source_max_share: dict[str, dict[str, float]] = field(default_factory=dict)
    clip_quality_path: str | None = None
    clip_quality_strength: float = 0.0
    clip_quality_min_mult: float = 0.25
    clip_quality_max_mult: float = 2.0
    data_root: str | None = None
    frame_budget: int | None = None


def load_args(path):
    return _from_dict(V5Args, yaml.safe_load(Path(path).read_text()))


@torch.no_grad()
def encode_voice_lead_silence(
    mimi, max_frames: int, device: torch.device
) -> torch.Tensor:
    """Encode `max_frames` of zero-waveform silence through Mimi for voice lead-in augmentation."""
    if max_frames < 1:
        raise ValueError(f"voice_lead_max_frames must be >= 1, got {max_frames}")
    was_training = mimi.training
    mimi.eval()
    try:
        mimi_dev = next(mimi.parameters()).device
        wav = torch.zeros(
            1, 1, max_frames * mimi.frame_size, device=mimi_dev, dtype=torch.float32
        )
        silence = mimi.encode_to_latent(wav)[0]
    finally:
        mimi.train(was_training)
    if silence.shape != (max_frames, 32) or not torch.isfinite(silence).all():
        raise ValueError(
            f"Invalid Mimi silence encoding: shape={tuple(silence.shape)}"
        )
    return silence.detach().to(device=device, dtype=torch.float32)


def apply_voice_lead_in(
    voice: torch.Tensor,
    counts: torch.Tensor,
    silence: torch.Tensor | None,
    *,
    prob: float,
    max_frames: int,
    generator: torch.Generator | None = None,
    training: bool = True,
) -> torch.Tensor:
    """Shift a fraction of training voice prompts by 1..max_frames of Mimi silence (preserving >=20 real frames)."""
    if not training or prob <= 0.0 or max_frames <= 0 or silence is None:
        return voice
    from pokka.train_lib.reliability_v51 import add_lead

    bsz = voice.size(0)
    active = torch.rand((bsz,), generator=generator) < prob
    if not active.any():
        return voice
    widths = torch.randint(1, max_frames + 1, (bsz,), generator=generator)
    widths = torch.where(active, widths, torch.zeros_like(widths))
    widths = widths.to(device=counts.device, dtype=counts.dtype)
    quiet = silence.to(device=voice.device, dtype=voice.dtype)
    return add_lead(voice, counts, quiet, widths)


def apply_pretrain_language_set(
    cache: Cache,
    language_set: str,
    *,
    temp_alpha: float = 0.6,
    en_boost: float = 1.20,
) -> list[str]:
    """Optionally restrict a pretrain `Cache` to Shared-15 (`mini15`) without clean-source downweighting."""
    if language_set == "all25":
        return list(LANGUAGES)
    if language_set != "mini15":
        raise ValueError(
            f"Unsupported language_set {language_set!r}; expected 'all25' or 'mini15'"
        )

    from pokka.train_lib.distill_mini import MINI_V5_LANGUAGES, compute_mini_v5_shares

    langs = list(MINI_V5_LANGUAGES)
    lang_indices = [LANGUAGES.index(lang) for lang in langs]
    lang_mask = np.isin(cache.a["language"], lang_indices)

    w = np.zeros(len(cache.a["frames"]), dtype=np.float64)
    w[lang_mask] = 1.0
    if "mosel_voxpopuli" in cache.meta["sources"]:
        w[
            cache.a["source"] == cache.meta["sources"].index("mosel_voxpopuli")
        ] *= 0.5

    train = (cache.a["split"] == 0) & lang_mask
    hours_by_lang = {
        lang_name: float(cache.a["frames"][(cache.a["language"] == v5_idx) & train].sum())
        / 45000.0
        for lang_name, v5_idx in zip(langs, lang_indices, strict=True)
    }
    shares = compute_mini_v5_shares(
        hours_by_lang, languages=langs, alpha=temp_alpha, en_boost=en_boost
    )
    assert abs(sum(shares) - 1.0) < 1e-9

    full_shares = np.zeros(len(LANGUAGES), dtype=np.float64)
    for share, v5_idx, lang_name in zip(shares, lang_indices, langs, strict=True):
        m = (cache.a["language"] == v5_idx) & train
        denom = float(np.sum(w[m] * cache.a["frames"][m]))
        assert denom > 0, f"No training frames for Mini language {lang_name}"
        w[cache.a["language"] == v5_idx] *= share / denom
        full_shares[v5_idx] = share

    cache.weights = w
    cache.shares = full_shares
    return langs


def init_training_run(
    run: Path, *, resume: bool, seed: int, rank: int, world_size: int
) -> None:
    """Create run directory, enforce STOP/resume guards, and configure deterministic CUDA settings."""
    if rank == 0:
        run.mkdir(parents=True, exist_ok=True)
    if world_size > 1:
        dist.barrier()

    if (run / "STOP").exists():
        raise SystemExit("STOP exists; refusing to start")
    if (run / "latest.pt").exists() and not resume:
        raise SystemExit("Existing checkpoint: pass --resume")

    torch.set_num_threads(4)
    torch.manual_seed(seed)
    np.random.seed(seed + rank)
    torch.backends.cuda.matmul.allow_tf32 = True
    torch.backends.cudnn.allow_tf32 = True
    # Keep cuDNN SDPA disabled: upstream notes bf16 backward NaNs at larger shapes.
    torch.backends.cuda.enable_cudnn_sdp(False)


def save_checkpoint_atomic(
    run: Path, payload: dict, step: int, is_best: bool = False
) -> None:
    """Atomically write `latest.pt` and optionally hardlink `best.pt`."""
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


def check_stop_requested(
    stop_flag: bool, run: Path, device: torch.device, world_size: int
) -> bool:
    """Check signal/file stop request and synchronize decision across DDP ranks."""
    should_stop = stop_flag or (run / "STOP").exists()
    if world_size > 1:
        flag = torch.tensor(int(should_stop), device=device)
        dist.all_reduce(flag, op=dist.ReduceOp.MAX)
        should_stop = bool(flag.item())
    return should_stop


def v52_fingerprint_parts(
    args, language_set: str = "all25", *, include_eos_pos_weight: bool = False
) -> list[str]:
    """Collect active v5.2 data-control suffixes for checkpoint resume fingerprinting."""
    parts: list[str] = []
    if language_set != "all25":
        parts.append(language_set)
    if args.exclude_ids:
        parts.append(f"excl={args.exclude_ids}")
    if include_eos_pos_weight and args.eos_pos_weight != 1.0:
        parts.append(f"epw={args.eos_pos_weight}")
    if args.reference_blocklist:
        parts.append(f"refbl={args.reference_blocklist}")
    if args.reference_masks:
        parts.append(f"refm={args.reference_masks}")
    if args.target_trim_path:
        parts.append(f"trim={args.target_trim_path}")
    if args.clip_quality_path and args.clip_quality_strength > 0.0:
        parts.append(f"cq={args.clip_quality_path}:{args.clip_quality_strength}")
    return parts


def validation_plans(
    cache, batches, rank, world_size, pin=True, languages=None, *, strict: bool = True
):
    active_languages = list(LANGUAGES if languages is None else languages)
    active_set = set(active_languages)
    groups = [
        (name, LANGUAGES.index(name), None, batches, 32)
        for name in active_languages
    ]
    for name in ("pt-BR", "pt-PT", "ar-MSA", "en-US", "en-GB", "en-AU"):
        if name[:2] in active_set:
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
            if not sampler.groups and strict and variety is None:
                raise ValueError(f"Missing validation language {name}")
            if not sampler.groups:
                if strict:
                    print(f"VALIDATION_NO_ROWS {name}", flush=True)
            else:
                for _ in range(count):
                    for batch in sampler.prepare(rows, 32768, pin=pin)["batches"]:
                        frames = int(batch[1].sum())
                        local.append((batch, frames, frames + len(batch[2])))
        plans[name] = (9000 + lang, local)
    return plans


@torch.no_grad()
def validate(model, plans, device, world_size=1):
    was_training = model.training
    model.eval()
    sums = torch.zeros((len(plans), 6), dtype=torch.float64, device=device)
    keys = ("flow_loss", "eos_loss", "flow_diag", "flow_distill")
    cuda = device.type == "cuda"
    try:
        with torch.random.fork_rng(devices=[device] if cuda else []):
            for i, (seed, batches) in enumerate(plans.values()):
                torch.manual_seed(seed)
                for batch, frames, eos in batches:
                    audio_lens_cpu = batch[1].sum(dim=1)
                    z, mask, text, voice, counts = to_device(batch, device)
                    with torch.autocast(
                        device.type, dtype=torch.bfloat16, enabled=cuda
                    ):
                        _, metrics = model(
                            z,
                            mask,
                            text,
                            voice,
                            num_voice_prompt_frames=counts,
                            audio_lengths_cpu=audio_lens_cpu,
                        )
                    for j, key in enumerate(keys):
                        sums[i, j] += metrics[key] * (eos if j == 1 else frames)
                    sums[i, 4] += frames
                    sums[i, 5] += eos
    finally:
        model.train(was_training)
    if world_size > 1:
        dist.all_reduce(sums)
    result = {}
    for name, (flow, eos, diag, teacher, nf, ne) in zip(plans, sums.cpu().tolist()):
        if nf:
            result[name] = {
                "flow_loss": flow / nf,
                "eos_loss": eos / ne,
                "flow_diag_per_channel": diag / nf / 32,
                "flow_distill_per_channel": teacher / nf / 32,
                "loss": flow / nf + model.args.eos_loss_weight * eos / ne,
            }
    return result


def build_arg_parser() -> argparse.ArgumentParser:
    p = argparse.ArgumentParser()
    p.add_argument("--run", required=True)
    p.add_argument("--config", default="training/configs/pretrain.yaml")
    p.add_argument("--data-root", default=None)
    p.add_argument(
        "--init-from",
        default=None,
        help="Optional .pt checkpoint to warm-start model+EMA weights from (fresh optimizer/step/sampler)",
    )
    p.add_argument("--optimizer", choices=["muon", "adamw"], default=None)
    p.add_argument("--lr", type=float, default=None)
    p.add_argument("--muon-lr", type=float, default=None)
    p.add_argument("--warmup-steps", type=int, default=None)
    p.add_argument("--steps", type=int, default=None)
    p.add_argument("--local-batch-size", type=int, default=32)
    p.add_argument("--grad-accum-steps", type=int, default=None)
    p.add_argument("--seed", type=int, default=None)
    p.add_argument("--smoke", action="store_true")
    p.add_argument("--resume", action="store_true")
    p.add_argument("--eval-every", type=int, default=1250)
    p.add_argument("--frame-budget", type=int, default=None)
    p.add_argument("--eval-batches", type=int, default=4)
    p.add_argument("--sample-every", type=int, default=5000)
    p.add_argument("--sample-first", type=int, default=2500)
    p.add_argument("--milestone-every", type=int, default=25000)
    p.add_argument("--pt-milestone-every", type=int, default=50000)
    p.add_argument(
        "--milestone-steps",
        nargs="+",
        type=int,
        default=None,
        help="Optional explicit step list that always saves both checkpoint_<step>.pt and milestone_<step>.safetensors",
    )
    p.add_argument("--load-workers", type=int, default=4)
    p.add_argument("--no-mmap", action="store_true")
    p.add_argument("--no-compile", action="store_true")
    p.add_argument("--model-config")
    p.add_argument(
        "--language-set",
        choices=["all25", "mini15"],
        default="all25",
        help="Language subset for pretraining ('all25' default, 'mini15' for Shared-15 Native Mini)",
    )
    p.add_argument("--temp-alpha", type=float, default=0.6)
    p.add_argument(
        "--urdu-share-cap",
        type=float,
        default=1.0,
        help="Maximum Urdu share with temperature sampling (1 allows its full computed share)",
    )
    p.add_argument("--flow-batch-multiplier", type=int, default=None)
    p.add_argument("--distill-prob", type=float, default=0.25)
    p.add_argument(
        "--eos-pos-weight",
        type=float,
        default=None,
        help="Positive-class BCE weight on EOS target (default 1.0 = Pokka 1.0 baseline)",
    )
    p.add_argument(
        "--exclude-ids",
        default=None,
        help="Optional path (or comma-separated paths) to verified exclusion rows (.jsonl or .json)",
    )
    p.add_argument(
        "--voice-lead-prob",
        type=float,
        default=None,
        help="Training-only probability of prepending Mimi silence lead-in to voice reference (default 0.0)",
    )
    p.add_argument(
        "--voice-lead-max-frames",
        type=int,
        default=None,
        help="Maximum lead-in silence frames when --voice-lead-prob > 0 (default 8)",
    )
    from pokka.data.data_controls_v52 import add_v52_data_control_args

    add_v52_data_control_args(p)
    p.add_argument("--prefix-lm-seq-align", type=int, default=16)
    p.add_argument("--rank0-ema", action=argparse.BooleanOptionalAction, default=True)
    p.add_argument("--fp8", action="store_true")
    p.add_argument(
        "--benchmark",
        action="store_true",
        help="Measure steps after 50 warmup steps; skip validation and exports",
    )
    p.add_argument("--stop-check-every", type=int, default=20)
    p.add_argument("--ckpt-every", type=int, default=2500)
    p.add_argument("--log-every", type=int, default=50)
    return p


def resolve_train_args(opts: argparse.Namespace, world_size: int) -> V5Args:
    args = load_args(opts.config)
    if opts.model_config:
        args.model_config = opts.model_config
    if opts.flow_batch_multiplier is not None:
        args.flow_batch_multiplier = opts.flow_batch_multiplier
    args.flow.kwargs["distill_prob"] = opts.distill_prob
    if opts.optimizer is not None:
        args.optim.type = opts.optimizer
    if opts.lr is not None:
        args.optim.lr = opts.lr
    if opts.muon_lr is not None:
        args.optim.muon_lr = opts.muon_lr
    if opts.warmup_steps is not None:
        args.optim.warmup_steps = opts.warmup_steps
    if opts.seed is not None:
        args.seed = opts.seed
    if opts.steps is not None:
        args.max_steps = opts.steps
    if opts.grad_accum_steps is not None:
        args.grad_accum_steps = opts.grad_accum_steps
    if opts.eos_pos_weight is not None:
        args.eos_pos_weight = opts.eos_pos_weight
    if opts.exclude_ids is not None:
        args.exclude_ids = opts.exclude_ids or None
    if opts.voice_lead_prob is not None:
        args.voice_lead_prob = opts.voice_lead_prob
    if opts.voice_lead_max_frames is not None:
        args.voice_lead_max_frames = opts.voice_lead_max_frames
    from pokka.data.data_controls_v52 import resolve_v52_data_control_args

    resolve_v52_data_control_args(opts, args)
    if args.eos_pos_weight <= 0:
        raise ValueError(f"eos_pos_weight must be > 0, got {args.eos_pos_weight}")
    if not 0.0 <= args.voice_lead_prob <= 1.0:
        raise ValueError(
            f"voice_lead_prob must be in [0, 1], got {args.voice_lead_prob}"
        )
    if args.voice_lead_max_frames < 0:
        raise ValueError(
            f"voice_lead_max_frames must be >= 0, got {args.voice_lead_max_frames}"
        )
    args.batch_size = opts.local_batch_size * args.grad_accum_steps * world_size
    args.prefix_lm_seq_align = opts.prefix_lm_seq_align
    if opts.smoke:
        args.optim.warmup_steps = min(50, args.max_steps)

    # Sync resolved YAML/CLI values back onto opts for logging and loop consistency.
    opts.data_root = opts.data_root or args.data_root or str(V5_ROOT)
    args.data_root = opts.data_root
    opts.frame_budget = opts.frame_budget if opts.frame_budget is not None else (args.frame_budget or 65536)
    args.frame_budget = opts.frame_budget
    opts.optimizer = args.optim.type
    opts.lr = args.optim.lr
    opts.muon_lr = args.optim.muon_lr
    opts.warmup_steps = args.optim.warmup_steps
    opts.seed = args.seed
    opts.steps = args.max_steps
    opts.flow_batch_multiplier = args.flow_batch_multiplier
    opts.grad_accum_steps = args.grad_accum_steps
    opts.eos_pos_weight = args.eos_pos_weight
    opts.exclude_ids = args.exclude_ids
    opts.voice_lead_prob = args.voice_lead_prob
    opts.voice_lead_max_frames = args.voice_lead_max_frames
    return args


def compile_training_model(model, opts=None) -> None:
    """Compile transformer layers and outer-compiled analytical-JVP LSD steps cleanly."""
    # Headroom above default 8 in case rare B=1 microbatches appear alongside B>=2.
    torch._dynamo.config.cache_size_limit = 32
    # Autotune flex_attention (faster H100/B200 forward+backward Triton configs) while keeping
    # GEMMs on cuBLAS ATEN (0s GEMM autotune overhead; cuBLAS beats Triton GEMM on Hopper/Blackwell).
    layer_compile_opts = {
        "max_autotune": True,
        "max_autotune_gemm_backends": "ATEN",
    }
    for layer in model.flow_lm.transformer.layers:
        layer.compile(dynamic=True, options=layer_compile_opts)
    if hasattr(model.flow, "compile_fast_steps") and hasattr(
        model.flow_lm.flow_net, "res_blocks"
    ):
        model.flow.compile_fast_steps(model.flow_lm.flow_net)
    else:
        model.flow_lm.flow_net.compile(dynamic=True)


def main():
    wall_start = time.perf_counter()
    p = build_arg_parser()
    opts = p.parse_args()

    from training.train_utils import build_optimizer, lr_at

    device = init_distributed()
    rank = get_rank()
    world_size = get_world_size()
    is_main = rank == 0

    args = resolve_train_args(opts, world_size)
    if (
        min(
            opts.stop_check_every,
            opts.ckpt_every,
            opts.eval_every,
            opts.log_every,
            opts.flow_batch_multiplier,
            opts.local_batch_size,
            opts.grad_accum_steps,
        )
        < 1
        or not 0 < opts.distill_prob <= 1
    ):
        p.error("Invalid interval, batch size, flow multiplier, or distillation probability")

    data_root = Path(opts.data_root)
    run = Path(opts.run)
    init_training_run(run, resume=opts.resume, seed=opts.seed, rank=rank, world_size=world_size)

    cache = Cache(
        data_root,
        load_workers=opts.load_workers,
        rank=rank,
        use_mmap=not opts.no_mmap,
        prewarm_page_cache=not opts.benchmark,
        temp_alpha=opts.temp_alpha,
        urdu_share_cap=opts.urdu_share_cap,
        **{k: getattr(args, k) for k in _CACHE_DROP_FIELDS},
    )
    active_languages = apply_pretrain_language_set(
        cache, opts.language_set, temp_alpha=opts.temp_alpha
    )
    from pokka.data.data_controls_v52 import (
        apply_v52_cache_controls,
        build_v52_train_sampler,
    )

    v52_controls = apply_v52_cache_controls(
        cache,
        args,
        active_languages=active_languages,
        is_main=is_main,
    )
    excluded_ids = v52_controls["excluded_ids"]
    sampler = build_v52_train_sampler(
        cache,
        seed=opts.seed,
        rank=rank,
        args=args,
        controls=v52_controls,
        text_dropout=args.text_dropout,
        voice_dropout=args.voice_dropout,
    )
    if opts.language_set == "mini15":
        from pokka.train_lib.distill_mini import prune_zero_weight_groups

        prune_zero_weight_groups(sampler)
    effective_local_batch = opts.local_batch_size * opts.grad_accum_steps
    model, mimi, _ = build_models(args)
    if is_main:
        mean, std = cache.moments()
    if world_size > 1:
        dist.barrier()
    if not is_main:
        mean, std = cache.moments()
    model.flow_lm.emb_mean.copy_(torch.from_numpy(mean))
    model.flow_lm.emb_std.copy_(torch.from_numpy(std))
    model.to(device).train()

    voice_lead_silence = None
    voice_lead_rng = None
    if args.voice_lead_prob > 0.0 and args.voice_lead_max_frames > 0:
        voice_lead_silence = encode_voice_lead_silence(
            mimi, args.voice_lead_max_frames, device
        )
        voice_lead_rng = torch.Generator().manual_seed(opts.seed + 47003 + rank)

    if opts.fp8:
        try:
            from torchao.float8 import Float8LinearConfig, convert_to_float8_training
        except ImportError as exc:
            raise RuntimeError(
                "--fp8 requires torchao.float8; omit --fp8 for BF16"
            ) from exc
        convert_to_float8_training(
            model.flow_lm.transformer.layers,
            config=Float8LinearConfig(pad_inner_dim=True),
            module_filter_fn=lambda module, name: (
                isinstance(module, torch.nn.Linear)
                and min(module.in_features, module.out_features) >= 16
            ),
        )
    optimizer = build_optimizer(model, args, device, rank)
    ema = EMA(model, args.ema_decay) if is_main or not opts.rank0_ema else None

    start = 0
    best = float("inf")
    active_seconds = 0.0
    seen_frames = 0
    seen_examples = 0
    n_langs = len(LANGUAGES)
    lang_frames = np.zeros(n_langs, dtype=np.int64)

    lang_clips = np.zeros_like(lang_frames)
    pending = np.zeros(2 * n_langs + 4, dtype=np.int64)
    text_seen = 0
    val_seconds = ckpt_seconds = 0.0

    digest = hashlib.sha256((data_root / "catalog.json").read_bytes())
    with (data_root / "index.npz").open("rb") as f:
        for chunk in iter(lambda: f.read(8 << 20), b""):
            digest.update(chunk)
    fingerprint = digest.hexdigest()

    if opts.resume:
        ck = torch.load(run / "latest.pt", map_location="cpu", weights_only=False)
        assert (
            ck["fingerprint"] == fingerprint and ck["optimizer_type"] == opts.optimizer
        )
        model.load_state_dict(ck["model"])
        optimizer.load_state_dict(ck["optimizer"])
        if ema is not None:
            ema.load_state_dict(ck["ema"])
        if "rank_samplers" in ck and len(ck["rank_samplers"]) == world_size:
            sampler.load_state_dict(ck["rank_samplers"][rank])
        else:
            sampler.load_state_dict(ck["sampler"])
        start = ck["step"]
        best = ck["best"]
        active_seconds = ck["active_seconds"]
        seen_frames = ck["seen_frames"]
        seen_examples = ck["seen_examples"]
        lang_frames = ck["lang_frames"]
        lang_clips = ck["lang_clips"]
        text_seen = ck["text_tokens_seen"]
        val_seconds = ck.get("validation_seconds", 0.0)
        ckpt_seconds = ck.get("checkpoint_seconds", 0.0)
        torch.set_rng_state(ck["torch_rng"])
        if "cuda_rng_rank" in ck and len(ck["cuda_rng_rank"]) == world_size:
            torch.set_rng_state(ck["cpu_rng_rank"][rank])
            torch.cuda.set_rng_state(ck["cuda_rng_rank"][rank], device=device)
        else:
            torch.cuda.set_rng_state(ck["cuda_rng"][0], device=device)
        if "numpy_rng_rank" in ck and len(ck["numpy_rng_rank"]) == world_size:
            np.random.set_state(ck["numpy_rng_rank"][rank])
        else:
            np.random.set_state(ck["numpy_rng"])
        model.flow._skip_rng.set_state(ck["loss_rng"])
        if (
            voice_lead_rng is not None
            and "voice_lead_rng_rank" in ck
            and len(ck["voice_lead_rng_rank"]) == world_size
            and ck["voice_lead_rng_rank"][rank] is not None
        ):
            voice_lead_rng.set_state(ck["voice_lead_rng_rank"][rank])
        if is_main:
            print(
                f"RESUMED from step {start} (best={best:.6f}, world_size={world_size})",
                flush=True,
            )
    elif opts.init_from:
        ck = torch.load(opts.init_from, map_location="cpu", weights_only=False)
        model.load_state_dict(ck["model"], strict=True)
        if "ema" in ck and ema is not None:
            ema.load_state_dict(ck["ema"])
        else:
            ema = EMA(model, args.ema_decay) if is_main or not opts.rank0_ema else None
        if is_main:
            print(
                f"WARM_START from {opts.init_from} (source step={ck.get('step')}, preserving source emb_mean/std)",
                flush=True,
            )

    if opts.resume or opts.init_from:
        del ck

    # Distinct per-rank RNG for flow noise draws (weights already identical across ranks).
    if not opts.resume:
        torch.manual_seed(opts.seed + 7919 * rank)

    wrapped = model
    if is_torchrun() and world_size > 1:
        wrapped = DDP(
            model,
            device_ids=[device.index],
            broadcast_buffers=False,
            find_unused_parameters=False,
            gradient_as_bucket_view=True,
            bucket_cap_mb=64,
        )

    if args.compile and not opts.no_compile:
        compile_training_model(model, opts)

    if is_main:
        config = {
            "options": vars(opts),
            "world_size": world_size,
            "global_batch_size": effective_local_batch * world_size,
            "language_set": opts.language_set,
            "active_languages": active_languages,
            "recipe_files": {
                str(fp): fp.read_text()
                for fp in [Path(opts.config), Path(args.model_config)]
            },
            "code_sha256": {
                str(fp): hashlib.sha256(fp.read_bytes()).hexdigest()
                for folder in ["pokka", "training", "pocket_tts"]
                for fp in sorted(Path(folder).rglob("*.py"))
            },
            "data_fingerprint": fingerprint,
            "tokenizer": cache.meta["frontend"],
            "trainable_parameters": sum(
                x.numel() for x in model.parameters() if x.requires_grad
            ),
            "architecture": {
                "rotary_dim_fraction": model.flow_lm.transformer.rotary_dim_fraction,
                "four_norm": model.flow_lm.transformer.four_norm,
                "prefix_lm": model.flow_lm.transformer.prefix_lm,
                "prefix_lm_seq_align": args.prefix_lm_seq_align,
            },
            "augmentations": {
                "voice_crop_min_frames": args.voice_crop_min_frames,
                "voice_crop_max_frames": args.voice_crop_max_frames,
                "stitch_prob": args.stitch_prob,
                "voice_lead_prob": args.voice_lead_prob,
                "voice_lead_max_frames": args.voice_lead_max_frames,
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
                **{k: getattr(args, k) for k in _CACHE_DROP_FIELDS},
            },
            "eos_pos_weight": args.eos_pos_weight,
            "precision": "FP8 transformer linears with BF16 flex_attention"
            if opts.fp8
            else "BF16 autocast with flex_attention",
            "hardware": f"{world_size}x {torch.cuda.get_device_name(device)}",
            "torch": torch.__version__,
            "languages": LANGUAGES,
            "language_target_seconds": cache.shares.tolist(),
            "latent_mean": model.flow_lm.emb_mean.detach().cpu().tolist(),
            "latent_std": model.flow_lm.emb_std.detach().cpu().tolist(),
            "voice_dropout": args.voice_dropout,
            "text_dropout": args.text_dropout,
            "input_latent_noise_std": args.input_latent_noise_std,
            "optimizer_settings": vars(args.optim),
        }
        atomic_json(run / "config.json", config)
        print(
            f"MODEL_READY params={config['trainable_parameters']:,} "
            f"prefix_lm={config['architecture']['prefix_lm']} "
            f"four_norm={config['architecture']['four_norm']} "
            f"rotary_frac={config['architecture']['rotary_dim_fraction']} "
            f"eos_pos_weight={args.eos_pos_weight} "
            f"voice_lead_prob={args.voice_lead_prob} "
            f"excluded={len(excluded_ids)}",
            flush=True,
        )

    # Sampler applies the configured CFG masks before computing telemetry.
    args.text_dropout = args.voice_dropout = 0.0
    stop = False

    def request_stop(*_):
        nonlocal stop
        stop = True

    signal.signal(signal.SIGTERM, request_stop)
    signal.signal(signal.SIGUSR1, request_stop)

    eos_weight = args.eos_loss_weight
    committed_sampler = sampler.state_dict()
    trainable_params = [p for p in model.parameters() if p.requires_grad]

    def checkpoint(step: int, is_best: bool = False):
        if world_size > 1:
            rank_samplers = [None] * world_size if is_main else None
            rank_cuda_rng = [None] * world_size if is_main else None
            rank_np_rng = [None] * world_size if is_main else None
            rank_lead_rng = [None] * world_size if is_main else None
            dist.gather_object(committed_sampler, rank_samplers, dst=0)
            dist.gather_object(
                (torch.get_rng_state(), torch.cuda.get_rng_state(device)),
                rank_cuda_rng,
                dst=0,
            )
            dist.gather_object(np.random.get_state(), rank_np_rng, dst=0)
            dist.gather_object(
                voice_lead_rng.get_state() if voice_lead_rng is not None else None,
                rank_lead_rng,
                dst=0,
            )
        else:
            rank_samplers = [committed_sampler]
            rank_cuda_rng = [(torch.get_rng_state(), torch.cuda.get_rng_state(device))]
            rank_np_rng = [np.random.get_state()]
            rank_lead_rng = [
                voice_lead_rng.get_state() if voice_lead_rng is not None else None
            ]

        if not is_main:
            return
        payload = {
            "step": step,
            "model": model.state_dict(),
            "optimizer": optimizer.state_dict(),
            "ema": ema.state_dict(),
            "sampler": committed_sampler,
            "rank_samplers": rank_samplers,
            "torch_rng": torch.get_rng_state(),
            "cuda_rng": [rank_cuda_rng[0][1]],
            "cuda_rng_rank": [cuda for _, cuda in rank_cuda_rng],
            "cpu_rng_rank": [cpu for cpu, _ in rank_cuda_rng],
            "numpy_rng": rank_np_rng[0],
            "numpy_rng_rank": rank_np_rng,
            "loss_rng": model.flow._skip_rng.get_state(),
            "voice_lead_rng_rank": rank_lead_rng,
            "fingerprint": fingerprint,
            "optimizer_type": opts.optimizer,
            "best": best,
            "active_seconds": active_seconds,
            "seen_frames": seen_frames,
            "seen_examples": seen_examples,
            "lang_frames": lang_frames,
            "lang_clips": lang_clips,
            "text_tokens_seen": text_seen,
            "validation_seconds": val_seconds,
            "checkpoint_seconds": ckpt_seconds,
        }
        save_checkpoint_atomic(run, payload, step, is_best)

    log = (run / "progress.jsonl").open("a", buffering=1) if is_main else None
    plans = (
        {}
        if opts.benchmark
        else validation_plans(
            cache, opts.eval_batches, rank, world_size, languages=active_languages
        )
    )
    pool = ThreadPoolExecutor(max_workers=1)
    prefetch_depth = 2
    prefetch_q = deque(
        pool.submit(sampler.prepare, effective_local_batch, opts.frame_budget)
        for _ in range(prefetch_depth)
    )
    last_step = start
    samples = None
    if is_main and opts.sample_every and not opts.benchmark:
        from pokka.train_lib.samples import SampleManager

        samples = SampleManager(
            run, model, mimi, ema, data_root, languages=active_languages
        )

    try:
        for step in range(start, opts.steps):
            began = time.perf_counter()
            plan = prefetch_q.popleft().result()
            data_wait = time.perf_counter() - began
            committed_sampler = plan["state"]
            prefetch_q.append(
                pool.submit(sampler.prepare, effective_local_batch, opts.frame_budget)
            )

            model.flow._skip_rng.manual_seed(opts.seed * 1000003 + step)

            mean_frames = torch.tensor(float(plan["frames"]), device=device)
            if world_size > 1:
                dist.all_reduce(mean_frames, op=dist.ReduceOp.AVG)

            lr = lr_at(step, args)
            for group in optimizer.param_groups:
                group["lr"] = lr * group.get("lr_scale", 1.0)
            optimizer.zero_grad(set_to_none=True)

            loss_accum = torch.zeros((), device=device)
            n_mb = len(plan["batches"])
            forward_start = time.perf_counter()
            for mi, batch in enumerate(plan["batches"]):
                if isinstance(wrapped, DDP):
                    wrapped.require_backward_grad_sync = mi == n_mb - 1
                audio_lens_cpu = batch[1].sum(dim=1)
                frames = int(audio_lens_cpu.sum())
                examples = len(batch[2])
                flow_weight = frames / mean_frames
                # DDP averages gradients. Normalize each objective by its own
                # global denominator (one extra supervised EOS slot per clip).
                args.eos_loss_weight = (
                    eos_weight
                    * (frames + examples)
                    / frames
                    * mean_frames
                    / (mean_frames + effective_local_batch)
                )
                z, mask, texts, voice, counts = to_device(batch, device)
                if voice_lead_silence is not None and args.voice_lead_prob > 0.0:
                    voice = apply_voice_lead_in(
                        voice,
                        counts,
                        voice_lead_silence,
                        prob=args.voice_lead_prob,
                        max_frames=args.voice_lead_max_frames,
                        generator=voice_lead_rng,
                        training=True,
                    )
                with torch.autocast("cuda", dtype=torch.bfloat16):
                    loss, _ = wrapped(
                        z,
                        mask,
                        texts,
                        voice,
                        update_stats=False,
                        num_voice_prompt_frames=counts,
                        audio_lengths_cpu=audio_lens_cpu,
                    )
                (loss * flow_weight).backward()
                loss_accum = loss_accum + loss.detach() * flow_weight
            args.eos_loss_weight = eos_weight

            last_step = step + 1
            do_log = (
                (last_step % opts.log_every == 0)
                or (last_step == opts.steps)
                or (last_step <= start + 5)
            )
            if do_log:
                torch.cuda.synchronize(device)
            forward_seconds = time.perf_counter() - forward_start

            opt_start = time.perf_counter()
            norm = torch.nn.utils.clip_grad_norm_(
                trainable_params, args.optim.max_norm, foreach=True
            )
            optimizer.step()
            if ema is not None:
                ema.update(model)
            if do_log:
                torch.cuda.synchronize(device)
            opt_seconds = time.perf_counter() - opt_start

            elapsed = time.perf_counter() - began
            active_seconds += elapsed
            langs = cache.a["language"][plan["ids"]]
            pending[:n_langs] += np.bincount(
                langs, weights=plan["clip_frames"], minlength=n_langs
            ).astype(np.int64)
            pending[n_langs : 2 * n_langs] += np.bincount(langs, minlength=n_langs)
            pending[-4:] += (
                plan["text_tokens"],
                plan["audio_slots"],
                plan["seq_used"],
                plan["seq_slots"],
            )

            should_stop = (
                check_stop_requested(stop, run, device, world_size)
                if last_step % opts.stop_check_every == 0
                else False
            )
            evaluate = not opts.benchmark and (
                last_step % opts.eval_every == 0 or last_step == opts.steps
            )
            extra_milestone = bool(opts.milestone_steps and last_step in opts.milestone_steps)
            save = not opts.benchmark and (
                evaluate
                or should_stop
                or extra_milestone
                or last_step % opts.ckpt_every == 0
                or (
                    opts.pt_milestone_every and last_step % opts.pt_milestone_every == 0
                )
            )
            if do_log or save or should_stop:
                counts = torch.from_numpy(pending).to(device)
                if world_size > 1:
                    dist.all_reduce(counts)
                totals = counts.cpu().numpy()
                frames_interval = int(totals[:n_langs].sum())
                seen_frames += frames_interval
                lang_frames += totals[:n_langs]
                lang_clips += totals[n_langs : 2 * n_langs]
                seen_examples = int(lang_clips.sum())
                text_seen += int(totals[-4])
                audio_pad = 1 - frames_interval / totals[-3]
                seq_pad = 1 - totals[-2] / totals[-1]
                pending.fill(0)

            if do_log:
                if world_size > 1:
                    dist.all_reduce(loss_accum, op=dist.ReduceOp.AVG)
                loss_value = float(loss_accum.item())
                norm_val = float(norm.item())
                if not np.isfinite(norm_val) or not np.isfinite(loss_value):
                    raise RuntimeError(
                        f"Nonfinite loss/grad at step {last_step}: loss={loss_value} norm={norm_val}"
                    )
                if is_main:
                    dynamo_frames = int(torch._dynamo.utils.counters["frames"]["ok"])
                    r = {
                        "step": last_step,
                        "lr": lr,
                        "loss": loss_value,
                        "grad_norm": norm_val,
                        "seconds": elapsed,
                        "data_wait": data_wait,
                        "forward_backward_transfer": forward_seconds,
                        "optimizer_seconds": opt_seconds,
                        "audio_frames_seen": seen_frames,
                        "text_tokens_seen": text_seen,
                        "audio_pad_frac": audio_pad,
                        "total_seq_pad_frac": seq_pad,
                        "microbatches": n_mb,
                        "no_reference_fraction": plan["no_reference_fraction"],
                        "stitched_fraction": plan["stitched_fraction"],
                        "dynamo_frames_ok": dynamo_frames,
                        "active_seconds": active_seconds,
                        "seen_frames": seen_frames,
                        "bucket": plan["bucket"],
                    }
                    assert log is not None
                    log.write(json.dumps({"type": "train", **r}) + "\n")
                    print("TRAIN", json.dumps(r), flush=True)

            if last_step == start + 50:
                torch.cuda.synchronize(device)
                steady_start = time.perf_counter()
                steady_val_start = val_seconds
                steady_ckpt_start = ckpt_seconds
                steady_frames = 0
            if last_step > start + 50:
                steady_frames += plan["frames"]

            if evaluate:
                t0 = time.perf_counter()
                val = validate(model, plans, device, world_size)
                val_seconds += time.perf_counter() - t0
                score = float(
                    np.mean([val[name]["loss"] for name in active_languages])
                )
                if is_main:
                    assert log is not None
                    log.write(
                        json.dumps(
                            {
                                "type": "validation",
                                "step": last_step,
                                "active_seconds": active_seconds,
                                "seen_frames": seen_frames,
                                "metrics": val,
                                "macro_loss": score,
                            }
                        )
                        + "\n"
                    )
                    print(
                        "VALIDATION",
                        last_step,
                        f"macro={score:.4f}",
                        json.dumps(
                            {l: round(val[l]["loss"], 4) for l in active_languages}
                        ),
                        flush=True,
                    )
            if save:
                improved = evaluate and score < best
                if improved:
                    best = score
                t0 = time.perf_counter()
                checkpoint(last_step, improved)
                if world_size > 1:
                    dist.barrier()
                ckpt_seconds += time.perf_counter() - t0

            if is_main and samples is not None:
                samples.poll()
                if (
                    last_step == opts.sample_first
                    or last_step % opts.sample_every == 0
                    or (opts.milestone_every and last_step % opts.milestone_every == 0)
                    or last_step == opts.steps
                ):
                    samples.submit(
                        last_step,
                        required=(
                            last_step == opts.steps
                            or (
                                opts.milestone_every > 0
                                and last_step % opts.milestone_every == 0
                            )
                        ),
                    )

            if (
                not opts.benchmark
                and is_main
                and (
                    extra_milestone
                    or (opts.pt_milestone_every > 0 and last_step % opts.pt_milestone_every == 0)
                )
            ):
                milestone = run / f"checkpoint_{last_step:08d}.pt"
                if not milestone.exists():
                    os.link(run / "latest.pt", milestone)
            if (
                not opts.benchmark
                and is_main
                and (
                    extra_milestone
                    or (opts.milestone_every > 0 and last_step % opts.milestone_every == 0)
                )
            ):
                export_pocket_safetensors(
                    run / f"milestone_{last_step:08d}.safetensors",
                    model.flow_lm,
                    mimi,
                    ema,
                )

            if should_stop:
                break

        torch.cuda.synchronize(device)
        steady_elapsed = (
            max(
                1e-9,
                (time.perf_counter() - steady_start)
                - (val_seconds - steady_val_start)
                - (ckpt_seconds - steady_ckpt_start),
            )
            if last_step > start + 50
            else 0
        )
        frames_t = torch.tensor(steady_frames if steady_elapsed else 0, device=device)
        peak = torch.tensor(
            torch.cuda.max_memory_allocated(device) / 1e9, device=device
        )
        if world_size > 1:
            dist.all_reduce(frames_t)
            dist.all_reduce(peak, op=dist.ReduceOp.MAX)
        if is_main:
            summary = {
                "step": last_step,
                "world_size": world_size,
                "global_batch_size": effective_local_batch * world_size,
                "best_macro_validation": best if np.isfinite(best) else None,
                "wall_seconds": time.perf_counter() - wall_start,
                "active_seconds": active_seconds,
                "audio_hours_seen": seen_frames / 12.5 / 3600.0,
                "examples_seen": seen_examples,
                "language_clips": dict(
                    zip(LANGUAGES, lang_clips.tolist(), strict=True)
                ),
                "language_audio_fractions": {
                    LANGUAGES[i]: float(lang_frames[i] / max(1, lang_frames.sum()))
                    for i in range(n_langs)
                },
                "peak_vram_gb": float(peak),
                "text_tokens_seen": text_seen,
                "audio_frames_seen": seen_frames,
                "validation_seconds": val_seconds,
                "checkpoint_seconds": ckpt_seconds,
                "dynamo_frames_ok": int(torch._dynamo.utils.counters["frames"]["ok"]),
                "steady_audio_seconds_per_second": float(frames_t)
                / 12.5
                / steady_elapsed
                if steady_elapsed
                else None,
                "steady_step_seconds": steady_elapsed / (last_step - start - 50)
                if steady_elapsed
                else None,
                "sampler_state_hash": hashlib.sha256(
                    json.dumps(committed_sampler, sort_keys=True).encode()
                ).hexdigest(),
                "complete": last_step == opts.steps,
            }
            atomic_json(run / "summary.json", summary)
            if not opts.benchmark:
                export_pocket_safetensors(
                    run / "model.safetensors", model.flow_lm, mimi, ema
                )
            print("RUN_COMPLETE", json.dumps(summary), flush=True)
    finally:
        pool.shutdown(wait=True)
        if samples is not None:
            samples.finish()
        if log is not None:
            log.close()
        if world_size > 1 and dist.is_initialized():
            dist.destroy_process_group()


if __name__ == "__main__":
    main()
