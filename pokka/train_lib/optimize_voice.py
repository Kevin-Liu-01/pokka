"""Soft-Prompt Voice Optimization for Pokka v5 (Single-Model or Multi-Model Joint).

Freezes one or more Pokka v5 models (e.g., Flagship 421M B=1 + Mini 12L jointly for
the 15 shared languages, or Flagship 421M alone for the 10 Flagship-only languages)
and optimizes only a compact `[T_v, 32]` voice-latent tensor (~9.7 KB for 5s) against
clean studio clips from one speaker using Pokka's exact flow-matching + EOS loss plus
an L2 anchor to the initial clip.

Runs cleanly on Apple Silicon MPS (using dense Prefix-LM SDPA) or CUDA.
"""

from __future__ import annotations

import argparse
import json
import math
import time
from collections.abc import Sequence
from pathlib import Path

import numpy as np
import safetensors.torch
import torch
import torch.nn.functional as F

import pocket_tts.modules.transformer as _tr
from pocket_tts.models.flow_lm import FlowLMModel
from pocket_tts.modules.attention import _build_prefix_lm_dense_mask
from training.args import TrainArgs
from training.modules.builders import load_model_config
from training.modules.model import TrainableTTS
from training.modules.samplers import build_flow
from training.modules.utils import disable_grad

ModelSpec = tuple[str, TrainableTTS, float]


def _enable_dense_prefix_lm_if_needed(device: torch.device) -> None:
    """PyTorch FlexAttention backward is CUDA-only; use exact dense SDPA mask on MPS/CPU."""
    if device.type != "cuda":
        _tr.make_prefix_lm_block_mask = _build_prefix_lm_dense_mask


def _normalize_models(
    models: TrainableTTS | Sequence[ModelSpec],
) -> list[ModelSpec]:
    """Normalize a single TrainableTTS or weighted `(name, tts, weight)` sequence."""
    if isinstance(models, TrainableTTS):
        return [("model", models, 1.0)]
    specs = list(models)
    if not specs:
        raise ValueError("At least one frozen model is required.")
    total_w = 0.0
    for name, tts, w in specs:
        if w <= 0.0:
            raise ValueError(f"Model weight for {name!r} must be > 0, got {w}")
        total_w += float(w)
    return [(name, tts, float(w) / total_w) for name, tts, w in specs]


def load_frozen_v5_tts(
    checkpoint: str | Path,
    model_config: str | Path,
    device: torch.device,
    *,
    flow_batch_multiplier: int = 2,
    eos_loss_weight: float = 0.10,
) -> TrainableTTS:
    _enable_dense_prefix_lm_if_needed(device)
    cfg = load_model_config(str(model_config), {})
    fl = FlowLMModel.from_pydantic_config(
        cfg.flow_lm, latent_dim=32, insert_bos_before_voice=True
    )
    fl.speaker_proj_weight = torch.nn.Parameter(
        torch.zeros((cfg.flow_lm.transformer.d_model, 32), dtype=torch.float32)
    )
    raw = safetensors.torch.load_file(str(checkpoint))
    fl_state = {k.removeprefix("flow_lm."): v for k, v in raw.items() if k.startswith("flow_lm.")}
    fl.load_state_dict(fl_state, strict=True)
    del raw
    disable_grad(fl)
    fl.to(device).eval()

    args = TrainArgs(
        model_config=str(model_config),
        text_dropout=0.0,
        voice_dropout=0.0,
        input_latent_noise_std=0.0,
        flow_batch_multiplier=flow_batch_multiplier,
        eos_loss_weight=eos_loss_weight,
    )
    flow = build_flow("lsd")
    disable_grad(flow)
    tts = TrainableTTS(fl, flow, args).to(device).eval()
    return tts


def _collate_clips(
    clips: list[tuple[np.ndarray, np.ndarray]],
    device: torch.device,
) -> tuple[torch.Tensor, torch.Tensor, list[torch.Tensor]]:
    # Allocate max_t + 1 so even the longest clip in the batch has a False tail frame
    # for positive EOS supervision (matching cache.py and TrainableTTS.forward).
    max_t = max(c[0].shape[0] for c in clips) + 1
    bsz = len(clips)
    lat = torch.zeros((bsz, max_t, 32), dtype=torch.float32, device=device)
    mask = torch.zeros((bsz, max_t), dtype=torch.bool, device=device)
    texts = []
    for i, (arr, tok) in enumerate(clips):
        t = arr.shape[0]
        lat[i, :t] = torch.from_numpy(arr.astype(np.float32))
        mask[i, :t] = True
        texts.append(torch.from_numpy(tok.astype(np.int64)).to(device))
    return lat, mask, texts


@torch.no_grad()
def _eval_single_model(
    tts: TrainableTTS,
    voice_prompt: torch.Tensor,
    val_clips: list[tuple[np.ndarray, np.ndarray]],
    device: torch.device,
    *,
    batch_size: int = 8,
    seed: int = 1234,
) -> dict[str, float]:
    use_amp = device.type in ("cuda", "mps")
    amp_dtype = torch.bfloat16
    tot_loss = 0.0
    tot_flow = 0.0
    tot_eos = 0.0
    tot_n = 0.0
    gen_state = torch.get_rng_state()
    cuda_state = torch.cuda.get_rng_state(device) if device.type == "cuda" else None
    mps_state = torch.mps.get_rng_state() if torch.backends.mps.is_available() else None
    torch.manual_seed(seed)
    try:
        for i in range(0, len(val_clips), batch_size):
            sub = val_clips[i : i + batch_size]
            lat, mask, texts = _collate_clips(sub, device)
            bsz = len(sub)
            vp = voice_prompt.expand(bsz, -1, -1)
            counts = torch.full((bsz,), vp.shape[1], dtype=torch.long, device=device)
            with torch.autocast(device.type, dtype=amp_dtype, enabled=use_amp):
                loss, metrics = tts(lat, mask, texts, vp, num_voice_prompt_frames=counts)
            w = float(mask.sum().item())
            tot_loss += float(loss.detach().item()) * w
            tot_flow += float(metrics.get("flow_loss", loss).detach().item()) * w
            tot_eos += float(metrics.get("eos_loss", torch.zeros(())).detach().item()) * w
            tot_n += w
    finally:
        torch.set_rng_state(gen_state)
        if cuda_state is not None:
            torch.cuda.set_rng_state(cuda_state, device)
        if mps_state is not None:
            torch.mps.set_rng_state(mps_state)
    return {
        "loss": tot_loss / max(1.0, tot_n),
        "flow_loss": tot_flow / max(1.0, tot_n),
        "eos_loss": tot_eos / max(1.0, tot_n),
    }


@torch.no_grad()
def eval_voice_prompt(
    models: TrainableTTS | Sequence[ModelSpec],
    voice_prompt: torch.Tensor,
    val_clips: list[tuple[np.ndarray, np.ndarray]],
    device: torch.device,
    *,
    batch_size: int = 8,
    seed: int = 1234,
) -> dict:
    specs = _normalize_models(models)
    per_model: dict[str, dict[str, float]] = {}
    agg_loss = 0.0
    agg_flow = 0.0
    agg_eos = 0.0
    for idx, (name, tts, weight) in enumerate(specs):
        res = _eval_single_model(
            tts,
            voice_prompt,
            val_clips,
            device,
            batch_size=batch_size,
            seed=seed + idx * 1009,
        )
        per_model[name] = res
        agg_loss += weight * res["loss"]
        agg_flow += weight * res["flow_loss"]
        agg_eos += weight * res["eos_loss"]
    out: dict = {
        "loss": agg_loss,
        "flow_loss": agg_flow,
        "eos_loss": agg_eos,
    }
    if len(specs) > 1:
        out["per_model"] = per_model
    return out


def _format_per_model(v: dict) -> str:
    pm = v.get("per_model")
    if not pm:
        return ""
    parts = [f"{name}={m['loss']:.4f}" for name, m in pm.items()]
    return " | " + " ".join(parts)


def optimize_voice_prompt(
    models: TrainableTTS | Sequence[ModelSpec],
    voice_init: np.ndarray,
    clips: list[tuple[np.ndarray, np.ndarray]],
    device: torch.device,
    *,
    steps: int = 240,
    batch_size: int = 8,
    lr: float = 1.5e-2,
    min_lr: float = 2e-3,
    warmup_steps: int = 20,
    anchor_weight: float = 8e-2,
    eval_every: int = 30,
    val_fraction: float = 0.15,
    seed: int = 470,
) -> tuple[np.ndarray, dict]:
    """Optimize a `[T_v, 32]` soft-prompt voice latent tensor against one or more frozen models."""
    assert len(clips) >= 10, f"Need at least 10 clips, got {len(clips)}"
    specs = _normalize_models(models)
    torch.manual_seed(seed)
    rng = np.random.default_rng(seed)
    order = rng.permutation(len(clips))
    n_val = max(4, min(32, int(round(len(clips) * val_fraction))))
    val_clips = [clips[i] for i in order[:n_val]]
    train_clips = [clips[i] for i in order[n_val:]]

    init_t = torch.from_numpy(voice_init.astype(np.float32)).unsqueeze(0).to(device)
    voice_param = torch.nn.Parameter(init_t.clone())
    opt = torch.optim.AdamW([voice_param], lr=lr, weight_decay=0.0, betas=(0.9, 0.98))

    use_amp = device.type in ("cuda", "mps")
    amp_dtype = torch.bfloat16

    val0 = eval_voice_prompt(specs, voice_param.detach(), val_clips, device, batch_size=batch_size)
    best_val = val0["loss"]
    best_step = 0
    best_tensor = voice_param.detach().cpu().numpy()[0].copy()
    history = [{"step": 0, **val0, "drift_rms": 0.0}]
    grad_norm_sums: dict[str, float] = {name: 0.0 for name, _, _ in specs}
    grad_norm_count = 0
    print(
        f"  [step   0] val_loss={val0['loss']:.5f} flow={val0['flow_loss']:.5f} "
        f"eos={val0['eos_loss']:.5f}{_format_per_model(val0)}",
        flush=True,
    )

    t_start = time.perf_counter()
    for step in range(1, steps + 1):
        # Cosine LR with linear warmup
        if step <= warmup_steps:
            cur_lr = lr * step / max(1, warmup_steps)
        else:
            prog = (step - warmup_steps) / max(1, steps - warmup_steps)
            cur_lr = min_lr + 0.5 * (lr - min_lr) * (1.0 + math.cos(math.pi * prog))
        for g in opt.param_groups:
            g["lr"] = cur_lr

        pick = rng.choice(len(train_clips), size=min(batch_size, len(train_clips)), replace=False)
        sub = [train_clips[int(i)] for i in pick]
        lat, mask, texts = _collate_clips(sub, device)
        bsz = len(sub)
        counts = torch.full((bsz,), voice_param.shape[1], dtype=torch.long, device=device)

        opt.zero_grad(set_to_none=True)
        # Accumulate per-model gradients sequentially so only one activation graph lives in RAM at a time.
        prev_grad: torch.Tensor | None = None
        for name, tts, weight in specs:
            vp = voice_param.expand(bsz, -1, -1)
            with torch.autocast(device.type, dtype=amp_dtype, enabled=use_amp):
                tts_loss, _ = tts(lat, mask, texts, vp, num_voice_prompt_frames=counts)
            (weight * tts_loss).backward()
            if voice_param.grad is not None:
                delta_g = voice_param.grad if prev_grad is None else (voice_param.grad - prev_grad)
                grad_norm_sums[name] += float(delta_g.detach().norm().item())
                prev_grad = voice_param.grad.detach().clone()
        grad_norm_count += 1
        if anchor_weight > 0.0:
            anchor = F.mse_loss(voice_param, init_t)
            (anchor_weight * anchor).backward()
        torch.nn.utils.clip_grad_norm_([voice_param], 1.0)
        opt.step()

        if step % eval_every == 0 or step == steps:
            v = eval_voice_prompt(specs, voice_param.detach(), val_clips, device, batch_size=batch_size)
            drift = float(torch.sqrt(F.mse_loss(voice_param.detach(), init_t)).item())
            mean_gnorms = {
                name: round(grad_norm_sums[name] / max(1, grad_norm_count), 5)
                for name, _, _ in specs
            }
            grad_norm_sums = {name: 0.0 for name, _, _ in specs}
            grad_norm_count = 0
            history.append({"step": step, **v, "drift_rms": round(drift, 4), "grad_norms": mean_gnorms})
            marker = ""
            if v["loss"] < best_val:
                best_val = v["loss"]
                best_step = step
                best_tensor = voice_param.detach().cpu().numpy()[0].copy()
                marker = " *BEST*"
            print(
                f"  [step {step:3d}] val_loss={v['loss']:.5f} flow={v['flow_loss']:.5f} "
                f"eos={v['eos_loss']:.5f} drift={drift:.3f} lr={cur_lr:.4f}"
                f"{_format_per_model(v)}{marker}",
                flush=True,
            )

    elapsed = time.perf_counter() - t_start
    report = {
        "n_train": len(train_clips),
        "n_val": len(val_clips),
        "voice_frames": int(voice_init.shape[0]),
        "steps": steps,
        "best_step": best_step,
        "init_val_loss": round(val0["loss"], 5),
        "best_val_loss": round(best_val, 5),
        "val_delta": round(best_val - val0["loss"], 5),
        "anchor_weight": anchor_weight,
        "lr": lr,
        "min_lr": min_lr,
        "models": [{"name": name, "weight": round(w, 6)} for name, _, w in specs],
        "elapsed_s": round(elapsed, 2),
        "history": history,
    }
    return best_tensor, report


def save_voice_preset(
    out_path: str | Path,
    voice_latents: np.ndarray,
    metadata: dict,
) -> Path:
    out = Path(out_path)
    out.parent.mkdir(parents=True, exist_ok=True)
    safetensors.torch.save_file(
        {"voice_latents": torch.from_numpy(np.ascontiguousarray(voice_latents, dtype=np.float32))},
        str(out),
        metadata={k: json.dumps(v) if not isinstance(v, str) else v for k, v in metadata.items()},
    )
    out.with_suffix(".json").write_text(json.dumps(metadata, indent=2, ensure_ascii=False))
    return out


def _default_model_name(checkpoint: str, model_config: str, idx: int) -> str:
    parent = Path(checkpoint).parent.name
    if parent and parent not in (".", "outputs", "runs"):
        return parent
    return Path(model_config).stem or f"model_{idx}"


def main():
    p = argparse.ArgumentParser(
        description="Optimize a ~9.7 KB soft-prompt voice preset for Pokka v5 (single or multi-model joint)"
    )
    p.add_argument(
        "--checkpoint",
        action="append",
        required=True,
        help="Frozen Pokka v5 PyTorch checkpoint (repeatable for joint optimization)",
    )
    p.add_argument(
        "--model-config",
        action="append",
        required=True,
        help="Model YAML matching each --checkpoint (repeatable 1-to-1)",
    )
    p.add_argument(
        "--model-weight",
        action="append",
        type=float,
        default=None,
        help="Optional loss weight per model (repeatable 1-to-1; default equal weights)",
    )
    p.add_argument(
        "--model-name",
        action="append",
        default=None,
        help="Optional label per model (repeatable 1-to-1)",
    )
    p.add_argument("--clips-npz", required=True, help="Pre-encoded speaker clips npz (voice_init, lat_*, tok_*)")
    p.add_argument(
        "--voice-init-preset",
        default=None,
        help="Optional .safetensors voice preset to override npz voice_init (recommended to anchor to exact released preset)",
    )
    p.add_argument("--out", required=True, help="Output .safetensors voice preset path")
    p.add_argument("--steps", type=int, default=240)
    p.add_argument("--batch-size", type=int, default=8)
    p.add_argument("--lr", type=float, default=1.5e-2)
    p.add_argument("--min-lr", type=float, default=2e-3)
    p.add_argument("--anchor-weight", type=float, default=8e-2)
    p.add_argument("--eval-every", type=int, default=30)
    p.add_argument("--seed", type=int, default=470)
    args = p.parse_args()

    n_models = len(args.checkpoint)
    if len(args.model_config) != n_models:
        p.error(f"--checkpoint ({n_models}) and --model-config ({len(args.model_config)}) must match in count.")
    weights = args.model_weight if args.model_weight is not None else [1.0] * n_models
    if len(weights) != n_models:
        p.error(f"--model-weight ({len(weights)}) must match --checkpoint ({n_models}) in count.")
    names = (
        args.model_name
        if args.model_name is not None
        else [_default_model_name(c, m, i) for i, (c, m) in enumerate(zip(args.checkpoint, args.model_config))]
    )
    if len(names) != n_models:
        p.error(f"--model-name ({len(names)}) must match --checkpoint ({n_models}) in count.")

    device = torch.device(
        "cuda" if torch.cuda.is_available() else "mps" if torch.backends.mps.is_available() else "cpu"
    )
    model_specs: list[ModelSpec] = []
    for name, ckpt, mcfg, w in zip(names, args.checkpoint, args.model_config, weights):
        print(f"Loading frozen v5 model {name!r} ({ckpt}) on {device} (weight={w}) ...", flush=True)
        tts = load_frozen_v5_tts(ckpt, mcfg, device)
        model_specs.append((name, tts, w))

    d = np.load(args.clips_npz)
    if args.voice_init_preset:
        voice_init = safetensors.torch.load_file(str(args.voice_init_preset))["voice_latents"].float().cpu().numpy()
        print(f"Loaded canonical voice_init from {args.voice_init_preset} shape={voice_init.shape}", flush=True)
    else:
        voice_init = d["voice_init"].astype(np.float32)
    n_clips = int(d["n_clips"])
    clips = [(d[f"lat_{i}"], d[f"tok_{i}"]) for i in range(n_clips)]
    print(f"Loaded {n_clips} clips, voice_init shape={voice_init.shape}", flush=True)

    best_v, report = optimize_voice_prompt(
        model_specs,
        voice_init,
        clips,
        device,
        steps=args.steps,
        batch_size=args.batch_size,
        lr=args.lr,
        min_lr=args.min_lr,
        anchor_weight=args.anchor_weight,
        eval_every=args.eval_every,
        seed=args.seed,
    )
    report["checkpoints"] = [str(c) for c in args.checkpoint]
    report["model_configs"] = [str(m) for m in args.model_config]
    if n_models == 1:
        report["checkpoint"] = str(args.checkpoint[0])
        report["model_config"] = str(args.model_config[0])
    out = save_voice_preset(args.out, best_v, report)
    print(
        f"SAVED {out} ({out.stat().st_size} bytes) | val {report['init_val_loss']:.5f} -> "
        f"{report['best_val_loss']:.5f} ({report['val_delta']:+.5f})",
        flush=True,
    )


if __name__ == "__main__":
    main()
