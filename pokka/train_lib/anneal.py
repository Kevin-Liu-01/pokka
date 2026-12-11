"""Stage 2B: Clean-Data Cosine Anneal for 421M Pokka v5 Flagship.

Warm-starts from Stage 2A's EMA checkpoint (`runs/rc-multilingual25-v5/best.pt` or `latest.pt`),
upsamples clean studio/audiobook sources & >=3.2s voice prompts (`voice_frames >= 40`) while
preserving exact 25-language shares, reduces `input_latent_noise_std=0.10`, tightens
`eos_loss_weight=0.15`, and runs a 40k-step cosine LR tail (`5e-5 -> 2e-6`, `muon_lr 1.2e-3 -> 5e-5`).

Exports the canonical v5 teacher checkpoint to `runs/rc-multilingual25-v5-anneal/model.safetensors`.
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
import torch
import torch.distributed as dist
from torch.nn.parallel import DistributedDataParallel as DDP
from training.checkpointing import EMA, export_pocket_safetensors
from training.distributed import (
    get_rank,
    get_world_size,
    init_distributed,
    is_torchrun,
)
from training.modules.builders import build_models
from training.train_utils import build_optimizer, lr_at

from pokka.constants import LANGUAGES, V5_ROOT
from pokka.data.cache import Cache, Sampler, to_device
from pokka.data.shards import atomic_json
from pokka.train_lib.pretrain import (
    _CACHE_DROP_FIELDS,
    load_args,
    validate,
    validation_plans,
)

# Clean-data source multipliers matching the proven v4-anneal quality mix.
# Applied BEFORE re-normalizing each language to its exact `cache.shares[lang]`!
CLEAN_SOURCE_WEIGHTS: dict[str, float] = {
    # Downweight noisy ASR / broadcast / web-scraped sources where cleaner sources exist
    "lemas": 0.04,
    "shrutilipi": 0.02,
    "gigaspeech2": 0.04,
    "yodas3": 0.04,
    "alania-yodas3": 0.15,
    "mosel_voxpopuli": 0.25,
    "indicvoices": 0.10,
    "meta": 0.20,
    "commonvoice17": 0.60,
    "cantonese-youtube-tts": 0.30,
    # Upweight clean studio / audiobook sources
    "cml": 2.0,
    "cml-tts": 2.0,
    "emilia-original": 1.6,
    "openbible": 2.2,
    "clartts": 2.5,
    "kiraat": 2.0,
    "subakko": 3.0,
    "rasa": 2.5,
    "rasa-bn": 2.5,
    "syspin-hindi-male": 2.5,
    "syspin-hindi-female": 2.5,
    "tagarela-tts": 2.0,
    "coraa-mupe": 1.5,
    "worldspeech": 1.5,
    "voa-urdu-broadcast": 1.8,
    "urdutts": 2.0,
    "urduspeech": 2.0,
}


def apply_clean_anneal_weights(
    cache: Cache,
    *,
    min_vf_frames: int = 40,
    min_vf_penalty: float = 0.25,
    source_weights: dict[str, float] | None = None,
) -> dict[str, dict]:
    """Reweight `cache.weights` toward clean sources & rich voice prompts while preserving language shares."""
    src_map = CLEAN_SOURCE_WEIGHTS if source_weights is None else source_weights
    sources = cache.meta["sources"]
    n = len(cache.a["frames"])
    w = np.ones(n, dtype=np.float64)

    for src_name, mult in src_map.items():
        if src_name in sources:
            idx = sources.index(src_name)
            w[cache.a["source"] == idx] *= float(mult)

    if min_vf_frames > 0 and min_vf_penalty < 1.0:
        w[cache.a["voice_frames"] < min_vf_frames] *= float(min_vf_penalty)

    train = cache.a["split"] == 0
    report: dict[str, dict] = {}
    for lang_idx, lang_name in enumerate(LANGUAGES):
        m_lang = cache.a["language"] == lang_idx
        m_tr = m_lang & train
        frame_w = w[m_tr] * cache.a["frames"][m_tr]
        denom = float(frame_w.sum())
        assert denom > 0, f"No training frames for language {lang_name}"
        w[m_lang] *= cache.shares[lang_idx] / denom

        vf_share = float(frame_w[cache.a["voice_frames"][m_tr] >= min_vf_frames].sum() / denom)
        src_bc = np.bincount(cache.a["source"][m_tr], weights=frame_w, minlength=len(sources))
        src_top = {
            sources[i]: round(float(src_bc[i] / denom), 3)
            for i in np.argsort(-src_bc)
            if src_bc[i] / denom >= 0.01
        }
        report[lang_name] = {"vf40_share": round(vf_share, 3), "sources": src_top}

    cache.weights = w
    return report


def load_warm_start_weights(
    model: torch.nn.Module,
    ema: EMA | None,
    ckpt_path: str | Path,
    *,
    init_from_ema: bool = True,
) -> int | None:
    """Load Stage 2A `.pt` checkpoint into model + EMA (defaulting to EMA weights)."""
    ck = torch.load(str(ckpt_path), map_location="cpu", weights_only=False)
    if init_from_ema and ck.get("ema") is not None:
        # EMA stores shadow dict directly or under 'shadow' depending on version
        ema_state = ck["ema"]
        if isinstance(ema_state, dict) and "shadow" in ema_state:
            shadow = ema_state["shadow"]
        else:
            shadow = ema_state
        # Start from full model state_dict (preserves buffers like emb_mean, emb_std) then overlay EMA params
        merged = dict(ck["model"])
        for k, v in shadow.items():
            if k in merged:
                merged[k] = v
        model.load_state_dict(merged, strict=True)
        if ema is not None:
            ema.load_state_dict(ema_state)
    else:
        model.load_state_dict(ck["model"], strict=True)
        if ema is not None and ck.get("ema") is not None:
            ema.load_state_dict(ck["ema"])
    return ck.get("step")


def main():
    wall_start = time.perf_counter()
    p = argparse.ArgumentParser(description="Stage 2B Pokka v5 Clean-Data Cosine Anneal")
    p.add_argument("--run", required=True)
    p.add_argument("--init-from", required=True, help="Stage 2A .pt checkpoint (best.pt or latest.pt)")
    p.add_argument("--init-from-ema", action=argparse.BooleanOptionalAction, default=True)
    p.add_argument("--config", default="training/configs/anneal.yaml")
    p.add_argument("--data-root", default=str(V5_ROOT))
    p.add_argument("--optimizer", choices=["muon", "adamw"], default="muon")
    p.add_argument("--lr", type=float, default=2.5e-5)
    p.add_argument("--muon-lr", type=float, default=6.0e-4)
    p.add_argument("--warmup-steps", type=int, default=1000)
    p.add_argument("--steps", type=int, default=30000)
    p.add_argument("--eos-loss-weight", type=float, default=0.15)
    p.add_argument("--input-latent-noise-std", type=float, default=0.10)
    p.add_argument("--ema-decay", type=float, default=0.9985)
    p.add_argument("--min-vf-frames", type=int, default=40)
    p.add_argument("--min-vf-penalty", type=float, default=0.25)
    p.add_argument("--local-batch-size", type=int, default=32)
    p.add_argument("--frame-budget", type=int, default=65536)
    p.add_argument("--temp-alpha", type=float, default=0.6)
    p.add_argument("--urdu-share-cap", type=float, default=1.0)
    p.add_argument("--eval-every", type=int, default=1250)
    p.add_argument("--eval-batches", type=int, default=4)
    p.add_argument("--ckpt-every", type=int, default=2500)
    p.add_argument("--milestone-every", type=int, default=5000)
    p.add_argument("--sample-every", type=int, default=5000)
    p.add_argument("--sample-first", type=int, default=2500)
    p.add_argument("--log-every", type=int, default=50)
    p.add_argument("--stop-check-every", type=int, default=20)
    p.add_argument("--load-workers", type=int, default=4)
    p.add_argument("--seed", type=int, default=47001)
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
    args.optim.type = opts.optimizer
    args.optim.lr = opts.lr
    args.optim.muon_lr = opts.muon_lr
    args.optim.warmup_steps = opts.warmup_steps
    args.eos_loss_weight = opts.eos_loss_weight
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
        urdu_share_cap=opts.urdu_share_cap,
        **{k: getattr(args, k) for k in _CACHE_DROP_FIELDS},
    )
    mix_report = apply_clean_anneal_weights(
        cache,
        min_vf_frames=opts.min_vf_frames,
        min_vf_penalty=opts.min_vf_penalty,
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
    model.to(device).train()

    optimizer = build_optimizer(model, args, device, rank)
    ema = EMA(model, args.ema_decay) if is_main else None

    fingerprint = hashlib.sha256(
        f"v5anneal:{opts.init_from}:{opts.init_from_ema}:{opts.min_vf_penalty}".encode()
    ).hexdigest()

    start = 0
    best = float("inf")
    active_seconds = 0.0
    seen_frames = 0
    seen_examples = 0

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
        seen_frames = ck["seen_frames"]
        seen_examples = ck["seen_examples"]
        del ck
        if is_main:
            print(f"ANNEAL_RESUMED step={start} best={best:.6f}", flush=True)
    else:
        src_step = load_warm_start_weights(
            model, ema, opts.init_from, init_from_ema=opts.init_from_ema
        )
        # Re-initialize fresh EMA shadow on device from loaded weights
        if is_main:
            ema = EMA(model, args.ema_decay)
            print(
                f"ANNEAL_WARM_START from {opts.init_from} (src_step={src_step}, ema={opts.init_from_ema})",
                flush=True,
            )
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
        layer_compile_opts = {
            "max_autotune": True,
            "max_autotune_gemm_backends": "ATEN",
        }
        for layer in model.flow_lm.transformer.layers:
            layer.compile(dynamic=True, options=layer_compile_opts)
        model.flow_lm.flow_net.compile(dynamic=True)

    if is_main:
        anneal_cfg = {
            "options": vars(opts),
            "world_size": world_size,
            "global_batch_size": opts.local_batch_size * world_size,
            "eos_loss_weight": args.eos_loss_weight,
            "input_latent_noise_std": args.input_latent_noise_std,
            "tokenizer": cache.meta.get("frontend", {}),
            "mix_report": mix_report,
        }
        atomic_json(run / "anneal-config.json", anneal_cfg)
        atomic_json(run / "config.json", anneal_cfg)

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
            "seen_frames": seen_frames,
            "seen_examples": seen_examples,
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
    plans = validation_plans(cache, opts.eval_batches, rank, world_size)
    pool = ThreadPoolExecutor(max_workers=1)
    future = pool.submit(sampler.prepare, opts.local_batch_size, opts.frame_budget)
    last_step = start
    samples = None
    if is_main and opts.sample_every:
        from pokka.train_lib.samples import SampleManager

        samples = SampleManager(run, model, mimi, ema, data_root)

    # Initial step-0 baseline validation
    if start == 0:
        val0 = validate(model, plans, device, world_size)
        score0 = float(np.mean([val0[l]["loss"] for l in LANGUAGES]))
        if is_main:
            print(f"VALIDATION 0 macro={score0:.5f} en={val0['en']['loss']:.5f}", flush=True)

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
            n_mb = len(plan["batches"])
            for mi, batch in enumerate(plan["batches"]):
                if isinstance(wrapped, DDP):
                    wrapped.require_backward_grad_sync = mi == n_mb - 1
                frames_mb = int(batch[1].sum())
                examples = len(batch[2])
                weight = (frames_mb + examples) / (mean_frames + opts.local_batch_size)
                z, mask, texts, voice, counts = to_device(batch, device)
                with torch.autocast("cuda", dtype=torch.bfloat16):
                    loss, _ = wrapped(
                        z, mask, texts, voice, update_stats=False, num_voice_prompt_frames=counts
                    )
                (loss * weight).backward()
                loss_accum = loss_accum + loss.detach() * weight

            last_step = step + 1
            norm = torch.nn.utils.clip_grad_norm_(model.parameters(), args.optim.max_norm)
            optimizer.step()
            if ema is not None:
                ema.update(model)

            elapsed = time.perf_counter() - began
            active_seconds += elapsed
            seen_frames += plan["frames"] * world_size
            seen_examples += plan["examples"] * world_size

            do_log = (
                (last_step % opts.log_every == 0)
                or (last_step == opts.steps)
                or (last_step <= start + 5)
            )
            if do_log:
                if world_size > 1:
                    dist.all_reduce(loss_accum, op=dist.ReduceOp.AVG)
                loss_val = float(loss_accum.item())
                norm_val = float(norm.item())
                if not np.isfinite(loss_val) or not np.isfinite(norm_val):
                    raise RuntimeError(f"Nonfinite at step {last_step}: loss={loss_val} norm={norm_val}")
                if is_main:
                    r = {
                        "step": last_step,
                        "lr": lr,
                        "loss": round(loss_val, 6),
                        "grad_norm": round(norm_val, 4),
                        "seconds": round(elapsed, 4),
                        "active_seconds": round(active_seconds, 1),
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
                val = validate(model, plans, device, world_size)
                score = float(np.mean([val[l]["loss"] for l in LANGUAGES]))
                if is_main:
                    assert log is not None
                    log.write(
                        json.dumps({"type": "validation", "step": last_step, "macro": score, "metrics": val})
                        + "\n"
                    )
                    print(
                        f"VALIDATION {last_step} macro={score:.5f} en={val['en']['loss']:.5f}",
                        flush=True,
                    )

            if save:
                improved = evaluate and score < best
                if improved:
                    best = score
                checkpoint(last_step, improved)
                if world_size > 1:
                    dist.barrier()

            if is_main and samples is not None:
                samples.poll()
                if (
                    last_step == opts.sample_first
                    or last_step % opts.sample_every == 0
                    or last_step == opts.steps
                ):
                    samples.submit(last_step, required=(last_step == opts.steps))

            if (
                is_main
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

        if is_main:
            export_pocket_safetensors(run / "model.safetensors", model.flow_lm, mimi, ema)
            summary = {
                "step": last_step,
                "best_macro": best if np.isfinite(best) else None,
                "wall_seconds": time.perf_counter() - wall_start,
                "active_seconds": active_seconds,
                "complete": last_step == opts.steps,
            }
            atomic_json(run / "summary.json", summary)
            print("ANNEAL_COMPLETE", json.dumps(summary), flush=True)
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
