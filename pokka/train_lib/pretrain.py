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
from concurrent.futures import ThreadPoolExecutor
from dataclasses import dataclass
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


def load_args(path):
    return _from_dict(V5Args, yaml.safe_load(Path(path).read_text()))


def validation_plans(cache, batches, rank, world_size, pin=True):
    groups = [(name, lang, None, batches, 32) for lang, name in enumerate(LANGUAGES)]
    for name in ("pt-BR", "pt-PT", "ar-MSA", "en-US", "en-GB", "en-AU"):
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
            if not sampler.groups and variety is None:
                raise ValueError(f"Missing validation language {name}")
            if not sampler.groups:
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
                    z, mask, text, voice, counts = to_device(batch, device)
                    with torch.autocast(
                        device.type, dtype=torch.bfloat16, enabled=cuda
                    ):
                        _, metrics = model(
                            z, mask, text, voice, num_voice_prompt_frames=counts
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


def main():
    wall_start = time.perf_counter()
    p = argparse.ArgumentParser()
    p.add_argument("--run", required=True)
    p.add_argument("--config", default="training/configs/pretrain.yaml")
    p.add_argument("--data-root", default=str(V5_ROOT))
    p.add_argument(
        "--init-from",
        default=None,
        help="Optional .pt checkpoint to warm-start model+EMA weights from (fresh optimizer/step/sampler)",
    )
    p.add_argument("--optimizer", choices=["muon", "adamw"], default="muon")
    p.add_argument("--lr", type=float, default=2.8e-4)
    p.add_argument("--muon-lr", type=float, default=0.007)
    p.add_argument("--warmup-steps", type=int, default=1500)
    p.add_argument("--steps", type=int, default=485000)
    p.add_argument("--local-batch-size", type=int, default=32)
    p.add_argument("--seed", type=int, default=470)
    p.add_argument("--smoke", action="store_true")
    p.add_argument("--resume", action="store_true")
    p.add_argument("--eval-every", type=int, default=1250)
    p.add_argument("--frame-budget", type=int, default=65536)
    p.add_argument("--eval-batches", type=int, default=4)
    p.add_argument("--sample-every", type=int, default=5000)
    p.add_argument("--sample-first", type=int, default=2500)
    p.add_argument("--milestone-every", type=int, default=25000)
    p.add_argument("--pt-milestone-every", type=int, default=50000)
    p.add_argument("--load-workers", type=int, default=4)
    p.add_argument("--no-mmap", action="store_true")
    p.add_argument("--no-compile", action="store_true")
    p.add_argument("--model-config")
    p.add_argument("--temp-alpha", type=float, default=0.6)
    p.add_argument(
        "--urdu-share-cap",
        type=float,
        default=1.0,
        help="Maximum Urdu share with temperature sampling (1 allows its full computed share)",
    )
    p.add_argument("--flow-batch-multiplier", type=int, default=4)
    p.add_argument("--distill-prob", type=float, default=0.25)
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
    opts = p.parse_args()
    if (
        min(
            opts.stop_check_every,
            opts.ckpt_every,
            opts.eval_every,
            opts.log_every,
            opts.flow_batch_multiplier,
        )
        < 1
        or not 0 < opts.distill_prob <= 1
    ):
        p.error("Invalid interval, flow multiplier, or distillation probability")

    from training.train_utils import build_optimizer, lr_at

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
    # Keep cuDNN SDPA disabled: upstream notes bf16 backward NaNs at larger shapes.
    torch.backends.cuda.enable_cudnn_sdp(False)

    args = load_args(opts.config)
    if opts.model_config:
        args.model_config = opts.model_config
    args.flow_batch_multiplier = opts.flow_batch_multiplier
    args.flow.kwargs["distill_prob"] = opts.distill_prob
    args.optim.type = opts.optimizer
    args.optim.lr = opts.lr
    args.optim.muon_lr = opts.muon_lr
    if opts.warmup_steps is not None:
        args.optim.warmup_steps = opts.warmup_steps
    args.seed = opts.seed
    args.max_steps = opts.steps
    args.batch_size = opts.local_batch_size * world_size
    args.prefix_lm_seq_align = opts.prefix_lm_seq_align
    if opts.smoke:
        args.optim.warmup_steps = min(50, opts.steps)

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
    sampler = Sampler(
        cache,
        opts.seed,
        rank=rank,
        text_dropout=args.text_dropout,
        voice_dropout=args.voice_dropout,
        voice_crop_min_frames=args.voice_crop_min_frames,
        voice_crop_max_frames=args.voice_crop_max_frames,
        stitch_prob=args.stitch_prob,
    )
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
        )

    if not opts.no_compile:
        # Headroom above default 8 in case rare B=1 microbatches appear alongside B>=2.
        torch._dynamo.config.cache_size_limit = 32
        # Autotune flex_attention (2.7x faster B200 forward+backward Triton configs) while keeping
        # GEMMs on cuBLAS ATEN (0s GEMM autotune overhead; cuBLAS beats Triton GEMM on B200).
        layer_compile_opts = {
            "max_autotune": True,
            "max_autotune_gemm_backends": "ATEN",
        }
        for layer in model.flow_lm.transformer.layers:
            layer.compile(dynamic=True, options=layer_compile_opts)
        model.flow_lm.flow_net.compile(dynamic=True)

    if is_main:
        config = {
            "options": vars(opts),
            "world_size": world_size,
            "global_batch_size": opts.local_batch_size * world_size,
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
                **{k: getattr(args, k) for k in _CACHE_DROP_FIELDS},
            },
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
            f"rotary_frac={config['architecture']['rotary_dim_fraction']}",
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

    def checkpoint(step: int, is_best: bool = False):
        if world_size > 1:
            rank_samplers = [None] * world_size if is_main else None
            rank_cuda_rng = [None] * world_size if is_main else None
            rank_np_rng = [None] * world_size if is_main else None
            dist.gather_object(committed_sampler, rank_samplers, dst=0)
            dist.gather_object(
                (torch.get_rng_state(), torch.cuda.get_rng_state(device)),
                rank_cuda_rng,
                dst=0,
            )
            dist.gather_object(np.random.get_state(), rank_np_rng, dst=0)
        else:
            rank_samplers = [committed_sampler]
            rank_cuda_rng = [(torch.get_rng_state(), torch.cuda.get_rng_state(device))]
            rank_np_rng = [np.random.get_state()]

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
    plans = (
        {}
        if opts.benchmark
        else validation_plans(cache, opts.eval_batches, rank, world_size)
    )
    pool = ThreadPoolExecutor(max_workers=1)
    future = pool.submit(sampler.prepare, opts.local_batch_size, opts.frame_budget)
    last_step = start
    samples = None
    if is_main and opts.sample_every and not opts.benchmark:
        from pokka.train_lib.samples import SampleManager

        samples = SampleManager(run, model, mimi, ema, data_root)

    try:
        for step in range(start, opts.steps):
            began = time.perf_counter()
            plan = future.result()
            data_wait = time.perf_counter() - began
            committed_sampler = plan["state"]
            future = pool.submit(
                sampler.prepare, opts.local_batch_size, opts.frame_budget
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
                frames = int(batch[1].sum())
                examples = len(batch[2])
                flow_weight = frames / mean_frames
                # DDP averages gradients. Normalize each objective by its own
                # global denominator (one extra supervised EOS slot per clip).
                args.eos_loss_weight = (
                    eos_weight
                    * (frames + examples)
                    / frames
                    * mean_frames
                    / (mean_frames + opts.local_batch_size)
                )
                z, mask, texts, voice, counts = to_device(batch, device)
                with torch.autocast("cuda", dtype=torch.bfloat16):
                    loss, _ = wrapped(
                        z,
                        mask,
                        texts,
                        voice,
                        update_stats=False,
                        num_voice_prompt_frames=counts,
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
                model.parameters(), args.optim.max_norm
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

            should_stop = False
            if last_step % opts.stop_check_every == 0:
                should_stop = stop or (run / "STOP").exists()
                if world_size > 1:
                    flag = torch.tensor(int(should_stop), device=device)
                    dist.all_reduce(flag, op=dist.ReduceOp.MAX)
                    should_stop = bool(flag.item())
            evaluate = not opts.benchmark and (
                last_step % opts.eval_every == 0 or last_step == opts.steps
            )
            save = not opts.benchmark and (
                evaluate
                or should_stop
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
                    np.mean([val[name]["loss"] for name in cache.meta["languages"]])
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
                        json.dumps({l: round(val[l]["loss"], 4) for l in LANGUAGES}),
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
                and opts.pt_milestone_every > 0
                and last_step % opts.pt_milestone_every == 0
            ):
                milestone = run / f"checkpoint_{last_step:08d}.pt"
                if not milestone.exists():
                    os.link(run / "latest.pt", milestone)
            if (
                not opts.benchmark
                and is_main
                and opts.milestone_every > 0
                and last_step % opts.milestone_every == 0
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
                "global_batch_size": opts.local_batch_size * world_size,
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
