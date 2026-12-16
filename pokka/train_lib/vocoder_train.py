"""DDP trainer for Pokka v5 Vocos v2 (Bounded-Lookahead Studio-Polish Vocoder).

Key upgrades over v1:
1. Bounded lookahead (`lookahead_frames = 2`, `160 ms` acoustic context):
   - `pre_conv` `k=3` with `(left=1, right=1)`, `10` ConvNeXt blocks (`dim=640, mult=3, k=7`)
     with `block_right_pads=[1,1,1,1,1,1,0,0,0,0]`, and centered iSTFT (`istft_lookahead_hops=2`).
   - Zero-delay time-aligned output (`delay_samples=0`), supervising start, mid, and EOS crops.
2. Discriminator & Loss upgrades:
   - MPD `(2, 3, 5, 7, 11)` + 4-scale Complex Multi-Band STFT Discriminator (`real + imag`).
   - Anti-Wrapping Phase Loss (IP + GD + IAF) + Multi-Scale Mel L1 + MR-STFT with rebalanced
     weights (`mel=25, stft=3, phase=2, adv=1.5, fm=12` with layer-normalized FM).
3. Disk hygiene:
   - Heavy checkpoints (`latest.pt`, periodic step safetensors) are written to `--ckpt-dir`
     (e.g. `$SCRATCH/pokka/vocos-v2/<run>`).
   - Permanent small artifacts (`vocos-v2-best.safetensors`, `config.json`, `metrics.jsonl`,
     compact val audio samples) are written to `--run` under `/home/.../runs/`.
4. Stage 2 studio polish & calibrated latent-residual robustness:
   - Supports isotropic or temporally correlated AR(1) latent jitter (`--latent-jitter-std`,
     `--latent-jitter-prob`, `--latent-ar-rho`) and optional Mimi-decoded target blending.
"""

from __future__ import annotations

import argparse
import json
import math
import os
import signal
import time
from contextlib import contextmanager
from pathlib import Path

import numpy as np
import safetensors.torch
import soundfile as sf
import torch
import torch.distributed as dist
from torch.nn.parallel import DistributedDataParallel as DDP
from torch.utils.data import DataLoader

from pocket_tts.models.mimi import build_mimi
from pocket_tts.modules.stateful_module import init_states
from training.checkpointing import EMA
from training.distributed import get_rank, get_world_size, init_distributed, is_torchrun
from training.modules.builders import load_model_config
from training.modules.utils import disable_grad, stamp_state_names

from pokka.data.shards import atomic_json
from pokka.vocoder.dataset import (
    CROP_END,
    CROP_START,
    LookaheadGTVocoderDataset,
    load_val_panel,
)
from pokka.vocoder.models import (
    AntiWrappingPhaseLoss,
    LookaheadVocosDecoder,
    MultiResolutionSTFTLoss,
    MultiScaleMelLoss,
    VocosV2Discriminator,
    compute_hop_ripple,
    default_block_right_pads,
    feature_matching_loss,
    hinge_disc_loss,
    hinge_gen_loss,
)


@contextmanager
def swap_ema(model: torch.nn.Module, ema: EMA):
    saved = {}
    with torch.no_grad():
        for k, p in model.named_parameters():
            if k in ema.shadow:
                saved[k] = p.detach().clone()
                p.copy_(ema.shadow[k].to(device=p.device, dtype=p.dtype))
    try:
        yield
    finally:
        with torch.no_grad():
            for k, p in model.named_parameters():
                if k in saved:
                    p.copy_(saved[k])


def export_vocoder_v2_safetensors(
    model: LookaheadVocosDecoder,
    path: Path,
    ema: EMA | None = None,
    step: int = 0,
    val_mel: float | None = None,
    val_phase: float | None = None,
    variant: str = "ema",
) -> None:
    if ema is not None:
        with swap_ema(model, ema):
            state = {
                f"vocos.{k}": v.detach().cpu().float().contiguous()
                for k, v in model.state_dict().items()
            }
    else:
        state = {
            f"vocos.{k}": v.detach().cpu().float().contiguous()
            for k, v in model.state_dict().items()
        }
    cfg = model.config_dict()
    cfg["delay_samples"] = 0
    meta = {
        "config_json": json.dumps(cfg),
        "arch": model.arch,
        "version": "vocos_v2",
        "variant": variant,
        "step": str(step),
        "delay_samples": "0",
        "lookahead_frames": str(model.lookahead_frames),
    }
    if val_mel is not None:
        meta["val_mel_l1"] = f"{val_mel:.6f}"
    if val_phase is not None:
        meta["val_phase"] = f"{val_phase:.6f}"
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_suffix(".tmp.safetensors")
    safetensors.torch.save_file(state, str(tmp), metadata=meta)
    os.replace(tmp, path)


def load_frozen_mimi(model_config: str, mimi_weights: str, device: torch.device):
    cfg = load_model_config(model_config, None)
    mimi = build_mimi(cfg.mimi)
    sd = safetensors.torch.load_file(mimi_weights)
    if any(k.startswith("mimi.") for k in sd):
        mimi_sd = {k.removeprefix("mimi."): v for k, v in sd.items() if k.startswith("mimi.")}
    else:
        mimi_sd = sd
    mimi.load_state_dict(mimi_sd, strict=True)
    mimi.to(device=device, dtype=torch.float32).eval()
    stamp_state_names(mimi)
    disable_grad(mimi)
    return mimi


@torch.no_grad()
def mimi_encode_batch(mimi, wav: torch.Tensor) -> torch.Tensor:
    """Encode `[B, 1, T * 1920]` float32 PCM -> `[B, T, 32]` float32 Mimi latents."""
    with torch.amp.autocast("cuda", enabled=False):
        return mimi.encode_to_latent(wav.float()).float()


@torch.no_grad()
def mimi_decode_batch(mimi, z: torch.Tensor) -> torch.Tensor:
    """Decode `[B, T, 32]` -> `[B, 1, T * 1920]` float32 via fresh Mimi states."""
    B, T, _ = z.shape
    seq_len = (T + 4) * round(mimi.encoder_frame_rate / mimi.frame_rate)
    st = init_states(mimi, B, seq_len)
    with torch.amp.autocast("cuda", enabled=False):
        return mimi.decode_from_latent(z.float(), st).float()


def apply_calibrated_latent_jitter(
    z: torch.Tensor,
    std: float,
    prob: float,
    ar_rho: float = 0.0,
    channel_std: torch.Tensor | None = None,
    *,
    std_min: float = 0.0,
    heavy_prob: float = 0.0,
    heavy_std_max: float = 0.0,
    nyquist_std: float = 0.0,
    nyquist_prob: float = 0.0,
) -> torch.Tensor:
    """Add isotropic, mixture-scaled AR(1), or 12.5 Hz alternating latent residuals matching TTS flow errors.

    When `std_min == 0.0` and `heavy_prob == 0.0` and `nyquist_std == 0.0`, matches legacy v2 behavior:
    each batch item gets scale `std` with probability `prob`, else `0.0`.
    When `std_min > 0.0` or `heavy_prob > 0.0`, draws per-sample scale from a clean-anchored two-tier mixture:
    - `u < heavy_prob`: `Uniform(std, max(std, heavy_std_max))` (Mini / noisy zero-shot residual regime)
    - `heavy_prob <= u < prob`: `Uniform(std_min, std)` (Flagship studio/multilingual residual regime)
    - `u >= prob`: `0.0` (exact clean GT anchor)
    Optional `nyquist_std > 0` independently injects frame-alternating `(-1)^t` 12.5 Hz ripple perturbations
    so the vocoder learns to suppress frame-boundary warble and boost harmonicity (HNR).
    """
    B, T, D = z.shape
    out = z
    cstd = (
        channel_std.to(device=z.device, dtype=z.dtype).view(1, 1, D)
        if channel_std is not None
        else None
    )

    if std > 0.0 and prob > 0.0:
        if std_min > 0.0 or heavy_prob > 0.0:
            u = torch.rand((B, 1, 1), device=z.device, dtype=z.dtype)
            r = torch.rand((B, 1, 1), device=z.device, dtype=z.dtype)
            lo = min(float(std_min), float(std))
            hi_heavy = max(float(std), float(heavy_std_max))
            mod_scale = lo + r * (float(std) - lo)
            heavy_scale = float(std) + r * (hi_heavy - float(std))
            sigma = torch.where(
                u < float(heavy_prob),
                heavy_scale,
                torch.where(u < float(prob), mod_scale, torch.zeros_like(u)),
            )
        else:
            sigma = (torch.rand((B, 1, 1), device=z.device) < prob).to(z.dtype) * float(std)

        eps = torch.randn_like(z)
        if ar_rho > 0.0:
            rho = float(min(max(ar_rho, 0.0), 0.98))
            scale = math.sqrt(max(1e-6, 1.0 - rho * rho))
            # Exact stationary AR(1) recursion over T (T=36 is tiny, fast on GPU)
            buf = [eps[:, 0, :]]
            for t in range(1, T):
                buf.append(rho * buf[-1] + scale * eps[:, t, :])
            eps = torch.stack(buf, dim=1)
        noise = eps * cstd if cstd is not None else eps
        out = out + noise * sigma

    if nyquist_std > 0.0 and nyquist_prob > 0.0 and T >= 2:
        n_mask = (torch.rand((B, 1, 1), device=z.device) < nyquist_prob).to(z.dtype)
        n_scale = (0.5 + 0.5 * torch.rand((B, 1, 1), device=z.device, dtype=z.dtype)) * float(nyquist_std)
        alt = torch.ones((1, T, 1), device=z.device, dtype=z.dtype)
        alt[:, 1::2, :] = -1.0
        amp = torch.randn((B, 1, D), device=z.device, dtype=z.dtype)
        if cstd is not None:
            amp = amp * cstd
        out = out + amp * alt * (n_scale * n_mask)

    return out


def slice_aligned_batch(
    y_full: torch.Tensor,
    y_hat_full: torch.Tensor,
    crop_modes: torch.Tensor,
    train_samples: int,
    warmup_samples: int,
    tail_samples: int,
) -> tuple[torch.Tensor, torch.Tensor]:
    """Slice mixed mid / start / EOS-end crops into static `[B, 1, train_samples]` tensors."""
    B = y_full.shape[0]
    total_samples = y_full.shape[-1]
    assert total_samples == warmup_samples + train_samples + tail_samples, (
        f"total_samples={total_samples} != {warmup_samples + train_samples + tail_samples}"
    )
    y_refs = []
    y_hats = []
    for b in range(B):
        mode = int(crop_modes[b].item())
        if mode == CROP_START:
            s0 = 0
        elif mode == CROP_END:
            s0 = warmup_samples + tail_samples
        else:
            s0 = warmup_samples
        s1 = s0 + train_samples
        y_refs.append(y_full[b : b + 1, :, s0:s1])
        y_hats.append(y_hat_full[b : b + 1, :, s0:s1])
    return torch.cat(y_refs, dim=0), torch.cat(y_hats, dim=0)


def cosine_lr(step: int, warmup: int, total: int, max_lr: float, min_lr: float) -> float:
    if step < warmup:
        return max_lr * (step + 1) / max(1, warmup)
    if step >= total:
        return min_lr
    prog = (step - warmup) / max(1, total - warmup)
    return min_lr + 0.5 * (max_lr - min_lr) * (1.0 + math.cos(math.pi * prog))


def set_lr(opt: torch.optim.Optimizer, lr: float) -> None:
    for pg in opt.param_groups:
        pg["lr"] = lr


def parse_block_right_pads(spec: str | None, num_layers: int, default_total: int = 6) -> list[int]:
    if not spec:
        return default_block_right_pads(num_layers, min(default_total, num_layers))
    pads = [int(x.strip()) for x in spec.split(",") if x.strip() != ""]
    assert len(pads) == num_layers, f"block_right_pads len {len(pads)} != num_layers {num_layers}"
    return pads


@torch.no_grad()
def evaluate_gt_panel(
    gen: LookaheadVocosDecoder,
    ema: EMA | None,
    val_z: torch.Tensor,
    val_wav: torch.Tensor,
    val_mimi: torch.Tensor,
    val_langs: list[str],
    mel_loss_fn: MultiScaleMelLoss,
    stft_loss_fn: MultiResolutionSTFTLoss,
    phase_loss_fn: AntiWrappingPhaseLoss,
    device: torch.device,
    sample_dir: Path | None = None,
    tag: str = "ema",
) -> dict[str, float]:
    gen.eval()
    mel_vals, stft_vals, phase_vals = [], [], []
    r100_vals, r200_vals, rat100_vals = [], [], []
    per_lang_written: set[str] = set()
    bs = 16

    ctx = swap_ema(gen, ema) if ema is not None else None
    if ctx is not None:
        ctx.__enter__()
    try:
        for i in range(0, len(val_z), bs):
            zb = val_z[i : i + bs].to(device)
            yb = val_wav[i : i + bs].to(device)
            with torch.amp.autocast("cuda", dtype=torch.bfloat16, enabled=device.type == "cuda"):
                yh = gen(zb)
            mel_vals.append(float(mel_loss_fn(yh, yb).item()))
            stft_vals.append(float(stft_loss_fn(yh, yb).item()))
            phase_vals.append(float(phase_loss_fn(yh, yb).item()))

            yh_np = yh[:, 0].float().cpu().numpy()
            for j in range(len(zb)):
                rip = compute_hop_ripple(yh_np[j], 24000)
                r100_vals.append(rip["ripple_100hz"])
                r200_vals.append(rip["ripple_200hz"])
                rat100_vals.append(rip["ratio_100hz"])

            if sample_dir is not None:
                sample_dir.mkdir(parents=True, exist_ok=True)
                gt_np = yb[:, 0].cpu().numpy()
                mi_np = val_mimi[i : i + bs, 0].cpu().numpy()
                for j in range(len(zb)):
                    lang = val_langs[i + j]
                    if lang in per_lang_written:
                        continue
                    per_lang_written.add(lang)
                    peak = max(
                        float(np.abs(gt_np[j]).max()),
                        float(np.abs(mi_np[j]).max()),
                        float(np.abs(yh_np[j]).max()),
                        1e-8,
                    )
                    gain = min(1.0, 0.98 / peak)
                    if not (sample_dir / f"{lang}_gt.wav").exists():
                        sf.write(sample_dir / f"{lang}_gt.wav", gt_np[j] * gain, 24000, subtype="PCM_16")
                    if not (sample_dir / f"{lang}_mimi.wav").exists():
                        sf.write(sample_dir / f"{lang}_mimi.wav", mi_np[j] * gain, 24000, subtype="PCM_16")
                    sf.write(
                        sample_dir / f"{lang}_vocos_v2_{tag}.wav",
                        yh_np[j] * gain,
                        24000,
                        subtype="PCM_16",
                    )
    finally:
        if ctx is not None:
            ctx.__exit__(None, None, None)
    gen.train()
    return {
        f"val_mel_{tag}": float(np.mean(mel_vals)),
        f"val_stft_{tag}": float(np.mean(stft_vals)),
        f"val_phase_{tag}": float(np.mean(phase_vals)),
        f"val_ripple100_{tag}": float(np.mean(r100_vals)),
        f"val_ripple200_{tag}": float(np.mean(r200_vals)),
        f"val_ratio100_{tag}": float(np.mean(rat100_vals)),
    }


def parse_args() -> argparse.Namespace:
    p = argparse.ArgumentParser(description="Train Pokka v5 Vocos v2 (Lookahead Studio-Polish Vocoder)")
    p.add_argument("--run", required=True, help="Permanent small-artifact dir (best weights, config, metrics)")
    p.add_argument(
        "--ckpt-dir",
        type=str,
        default=None,
        help="Scratch dir for heavy checkpoints (latest.pt, milestone exports). Defaults to --run.",
    )
    p.add_argument("--manifest-dir", default="runs/rc-pokka-v5-vocoder/clean_manifest")
    p.add_argument("--val-panel-file", default="val_panel.npz")
    p.add_argument("--model-config", default="training/configs/model_mini_12l.yaml")
    p.add_argument("--mimi-weights", default="rc/assets/mimi.safetensors")
    # Architecture (Vocos v2 defaults: dim=640, L=10, mult=3, lookahead_frames=2)
    p.add_argument("--dim", type=int, default=640)
    p.add_argument("--num-layers", type=int, default=10)
    p.add_argument("--mult", type=int, default=3)
    p.add_argument("--pre-kernel-size", type=int, default=3)
    p.add_argument("--pre-right-pad", type=int, default=1)
    p.add_argument("--kernel-size", type=int, default=7)
    p.add_argument("--block-right-pads", type=str, default=None, help="Comma-separated per-layer right pads")
    p.add_argument("--n-fft", type=int, default=960)
    p.add_argument("--hop-length", type=int, default=240)
    p.add_argument("--istft-lookahead-hops", type=int, default=2)
    p.add_argument("--stft-disc-channels", type=int, default=32)
    # Stage 2 / v3 warm-start & robustness
    p.add_argument("--init-from", type=str, default=None)
    p.add_argument("--init-ckpt", type=str, default=None, help="Warm-start EMA gen + disc from Stage 1 latest.pt")
    p.add_argument("--lang-profile", choices=["balanced", "studio", "studio_v3"], default="balanced")
    p.add_argument("--latent-jitter-std", type=float, default=0.0)
    p.add_argument("--latent-jitter-std-min", type=float, default=0.0, help="Lower bound for uniform moderate jitter mixture")
    p.add_argument("--latent-jitter-prob", type=float, default=0.35)
    p.add_argument("--latent-heavy-prob", type=float, default=0.0, help="Fraction of batch receiving heavy Mini/Seed TTS jitter")
    p.add_argument("--latent-heavy-std-max", type=float, default=0.0, help="Upper bound for heavy TTS jitter tier")
    p.add_argument("--latent-ar-rho", type=float, default=0.0, help="AR(1) temporal correlation for latent jitter")
    p.add_argument("--latent-nyquist-std", type=float, default=0.0, help="12.5 Hz frame-alternating ripple jitter std")
    p.add_argument("--latent-nyquist-prob", type=float, default=0.0, help="Probability of applying 12.5 Hz ripple jitter")
    p.add_argument("--latent-channel-std-json", type=str, default=None, help="Optional 32-dim per-channel residual std JSON")
    p.add_argument("--mimi-target-prob", type=float, default=0.0)
    # Training
    p.add_argument("--steps", type=int, default=80000)
    p.add_argument("--local-batch-size", type=int, default=32)
    p.add_argument("--train-frames", type=int, default=30)
    p.add_argument("--warmup-frames", type=int, default=4)
    p.add_argument("--tail-frames", type=int, default=2)
    p.add_argument("--start-prob", type=float, default=0.20)
    p.add_argument("--end-prob", type=float, default=0.15)
    p.add_argument("--lr", type=float, default=2e-4)
    p.add_argument("--lr-disc", type=float, default=None, help="Optional separate discriminator peak LR (defaults to --lr)")
    p.add_argument("--min-lr", type=float, default=2e-5)
    p.add_argument("--lr-warmup", type=int, default=1000)
    p.add_argument("--gan-start-step", type=int, default=1500)
    p.add_argument(
        "--disc-warmup-steps",
        type=int,
        default=0,
        help="Steps after --gan-start-step where only disc trains before enabling gen GAN losses",
    )
    # Rebalanced loss weights (layer-normalized FM)
    p.add_argument("--stft-fft-sizes", type=str, default="512,1024,2048", help="Comma-separated MR-STFT FFT sizes")
    p.add_argument("--phase-fft-sizes", type=str, default="512,960,1024", help="Comma-separated phase loss FFT sizes")
    p.add_argument("--lambda-mel", type=float, default=25.0)
    p.add_argument("--lambda-stft", type=float, default=3.0)
    p.add_argument("--lambda-phase", type=float, default=2.0)
    p.add_argument("--lambda-fm", type=float, default=12.0)
    p.add_argument("--lambda-adv", type=float, default=1.5)
    p.add_argument("--ema-decay", type=float, default=0.999)
    p.add_argument("--grad-clip", type=float, default=10.0)
    p.add_argument("--num-workers", type=int, default=8)
    p.add_argument("--log-every", type=int, default=100)
    p.add_argument("--eval-every", type=int, default=2500)
    p.add_argument("--eval-jitter-std", type=float, default=0.0, help="Optional deterministic jittered-latent val eval std")
    p.add_argument("--eval-jitter-ar-rho", type=float, default=0.12)
    p.add_argument("--eval-step0", action="store_true", help="Log step-0 baseline eval before training")
    p.add_argument("--best-metric", choices=["mel", "dual_mel_stft"], default="mel")
    p.add_argument("--export-every", type=int, default=10000)
    p.add_argument("--export-prefix", type=str, default="vocos-v2", help="Filename prefix for exported safetensors")
    p.add_argument("--ckpt-every", type=int, default=5000)
    p.add_argument("--seed", type=int, default=472)
    p.add_argument("--resume", action="store_true")
    p.add_argument("--dry-run", action="store_true", help="Verify data, model, init, 1 train step, and Q8 export then exit")
    return p.parse_args()


def main() -> None:
    o = parse_args()
    distributed = is_torchrun()
    if distributed:
        init_distributed()
    rank = get_rank()
    world_size = get_world_size()
    device = torch.device(
        f"cuda:{int(os.environ.get('LOCAL_RANK', 0))}" if torch.cuda.is_available() else "cpu"
    )
    if device.type == "cuda":
        torch.cuda.set_device(device)
        torch.backends.cuda.matmul.allow_tf32 = True
        torch.backends.cudnn.allow_tf32 = True
        torch.backends.cudnn.benchmark = True

    run = Path(o.run)
    ckpt_dir = Path(o.ckpt_dir) if o.ckpt_dir else run
    if rank == 0:
        run.mkdir(parents=True, exist_ok=True)
        ckpt_dir.mkdir(parents=True, exist_ok=True)
    if distributed:
        dist.barrier()

    torch.manual_seed(o.seed + rank)
    np.random.seed(o.seed + rank)

    block_right_pads = parse_block_right_pads(o.block_right_pads, o.num_layers)
    dataset = LookaheadGTVocoderDataset(
        manifest_dir=o.manifest_dir,
        train_frames=o.train_frames,
        warmup_frames=o.warmup_frames,
        tail_frames=o.tail_frames,
        start_prob=o.start_prob,
        end_prob=o.end_prob,
        lang_profile=o.lang_profile,
        seed=o.seed,
        rank=rank,
    )
    eff_workers = 0 if o.dry_run else o.num_workers
    loader = DataLoader(
        dataset,
        batch_size=(min(2, o.local_batch_size) if o.dry_run else o.local_batch_size),
        num_workers=eff_workers,
        pin_memory=(device.type == "cuda"),
        persistent_workers=(eff_workers > 0),
        prefetch_factor=(4 if eff_workers > 0 else None),
    )

    mimi = load_frozen_mimi(o.model_config, o.mimi_weights, device)
    gen = LookaheadVocosDecoder(
        in_dim=32,
        dim=o.dim,
        num_layers=o.num_layers,
        mult=o.mult,
        pre_kernel_size=o.pre_kernel_size,
        pre_right_pad=o.pre_right_pad,
        kernel_size=o.kernel_size,
        block_right_pads=block_right_pads,
        upsample_factor=1920 // o.hop_length,
        n_fft=o.n_fft,
        hop_length=o.hop_length,
        istft_lookahead_hops=o.istft_lookahead_hops,
    ).to(device)
    assert o.tail_frames >= gen.lookahead_frames, (
        f"tail_frames={o.tail_frames} must be >= lookahead_frames={gen.lookahead_frames}"
    )

    stft_ffts = tuple(int(x.strip()) for x in o.stft_fft_sizes.split(",") if x.strip())
    phase_ffts = tuple(int(x.strip()) for x in o.phase_fft_sizes.split(",") if x.strip())
    phase_hops = tuple(n // 4 for n in phase_ffts)

    disc = VocosV2Discriminator(stft_channels=o.stft_disc_channels).to(device)
    mel_loss_fn = MultiScaleMelLoss(sample_rate=24000).to(device)
    stft_loss_fn = MultiResolutionSTFTLoss(fft_sizes=stft_ffts).to(device)
    phase_loss_fn = AntiWrappingPhaseLoss(fft_sizes=phase_ffts, hop_sizes=phase_hops).to(device)

    channel_std: torch.Tensor | None = None
    if o.latent_channel_std_json:
        raw_cstd = json.loads(Path(o.latent_channel_std_json).read_text())
        vals = raw_cstd["channel_std"] if isinstance(raw_cstd, dict) else raw_cstd
        channel_std = torch.tensor(vals, dtype=torch.float32, device=device)
        assert channel_std.shape == (32,), channel_std.shape

    if o.init_ckpt:
        ck0 = torch.load(o.init_ckpt, map_location="cpu", weights_only=False)
        gen_sd = dict(ck0["gen"])
        if "ema" in ck0 and ck0["ema"] is not None:
            ema_raw = ck0["ema"]
            shadow = ema_raw.get("shadow", ema_raw) if isinstance(ema_raw, dict) else None
            assert isinstance(shadow, dict), f"Unexpected ema format in {o.init_ckpt}: {type(ema_raw)}"
            param_names = {k for k, _ in gen.named_parameters()}
            assert set(shadow.keys()) == param_names, (
                f"EMA shadow keys mismatch in {o.init_ckpt}: "
                f"missing={len(param_names - set(shadow.keys()))} extra={len(set(shadow.keys()) - param_names)}"
            )
            gen_sd.update(shadow)
        gen.load_state_dict(gen_sd, strict=True)
        disc.load_state_dict(ck0["disc"], strict=True)
        if rank == 0:
            print(f"VOCODER_V2_INIT_CKPT (warm EMA gen + disc) {o.init_ckpt}", flush=True)
    if o.init_from:
        sd = safetensors.torch.load_file(o.init_from)
        cleaned = {k.removeprefix("vocos."): v for k, v in sd.items()}
        gen.load_state_dict(cleaned, strict=True)
        if rank == 0:
            print(f"VOCODER_V2_INIT_FROM (override gen weights) {o.init_from}", flush=True)

    if o.dry_run:
        if rank == 0:
            import tempfile
            from pokka.inference.export import convert_torch_vocos_weights

            print(
                f"VOCODER_DRY_RUN_START langs={len(dataset.langs)} profile={o.lang_profile} "
                f"stft_ffts={stft_ffts} phase_ffts={phase_ffts} prefix={o.export_prefix}",
                flush=True,
            )
            vl, _, vw = load_val_panel(o.manifest_dir, filename=o.val_panel_file)
            print(f"VOCODER_DRY_RUN_VAL_PANEL n={len(vw)} shape={tuple(vw.shape)} langs={len(set(vl))}", flush=True)
            wav_cpu, crop_modes = next(iter(loader))
            wav_full = wav_cpu.unsqueeze(1).to(device)
            z_clean = mimi_encode_batch(mimi, wav_full)
            z = apply_calibrated_latent_jitter(
                z_clean,
                std=o.latent_jitter_std,
                prob=max(o.latent_jitter_prob, 1.0) if o.latent_jitter_std > 0 else 0.0,
                ar_rho=o.latent_ar_rho,
                channel_std=channel_std,
                std_min=o.latent_jitter_std_min,
                heavy_prob=o.latent_heavy_prob,
                heavy_std_max=o.latent_heavy_std_max,
                nyquist_std=o.latent_nyquist_std,
                nyquist_prob=o.latent_nyquist_prob,
            )
            y_hat_full = gen(z)
            y_ref, y_hat = slice_aligned_batch(
                wav_full,
                y_hat_full,
                crop_modes,
                train_samples=o.train_frames * 1920,
                warmup_samples=o.warmup_frames * 1920,
                tail_samples=o.tail_frames * 1920,
            )
            y_rs, y_gs, _, _ = disc(y_ref, y_hat.detach())
            loss_d = hinge_disc_loss(y_rs, y_gs)
            loss_d.backward()
            _, y_gs_g, fmap_rs, fmap_gs = disc(y_ref, y_hat)
            loss_g = (
                o.lambda_mel * mel_loss_fn(y_hat, y_ref)
                + o.lambda_stft * stft_loss_fn(y_hat, y_ref)
                + o.lambda_phase * phase_loss_fn(y_hat, y_ref)
                + o.lambda_adv * hinge_gen_loss(y_gs_g)
                + o.lambda_fm * feature_matching_loss(fmap_rs, fmap_gs)
            )
            loss_g.backward()
            assert torch.isfinite(loss_d) and torch.isfinite(loss_g), (loss_d, loss_g)
            with tempfile.TemporaryDirectory() as td:
                tp = Path(td) / f"{o.export_prefix}-dryrun.safetensors"
                export_vocoder_v2_safetensors(gen, tp, ema=None, step=0)
                q8_w, q8_meta = convert_torch_vocos_weights(tp, mode="q8", group_size=64)
                vc = q8_meta["config"]
                assert q8_meta["arch"] == "vocos" and q8_meta["mode"] == "q8"
                assert vc["lookahead_frames"] == 2 and vc["dim"] == 640 and vc["num_layers"] == 10
                assert vc["n_fft"] == 960 and vc["hop_length"] == 240
                assert vc["pre_right_pad"] == 1 and sum(vc["block_right_pads"]) == 6
                assert vc["istft_lookahead_hops"] == 2
                assert "vocos.head.scales" in q8_w and q8_w["vocos.head.weight"].dtype == np.uint32
            print(
                f"VOCODER_DRY_RUN_OK batch={tuple(wav_full.shape)} z={tuple(z.shape)} "
                f"loss_g={loss_g.item():.4f} loss_d={loss_d.item():.4f} "
                f"q8_tensors={len(q8_w)} lookahead={vc['lookahead_frames']}",
                flush=True,
            )
        if distributed:
            dist.destroy_process_group()
        return

    # Pre-encode fixed held-out GT validation panel on rank 0
    val_langs: list[str] = []
    val_wav: torch.Tensor | None = None
    val_z: torch.Tensor | None = None
    val_z_jit: torch.Tensor | None = None
    val_mimi: torch.Tensor | None = None
    mimi_baseline: dict[str, float] = {}
    if rank == 0:
        val_langs, _, val_wav = load_val_panel(o.manifest_dir, filename=o.val_panel_file)
        zs, mis = [], []
        for i in range(0, len(val_wav), 16):
            wb = val_wav[i : i + 16].to(device)
            zb = mimi_encode_batch(mimi, wb)
            mb = mimi_decode_batch(mimi, zb)
            zs.append(zb.cpu())
            mis.append(mb.cpu())
        val_z = torch.cat(zs, dim=0)
        val_mimi = torch.cat(mis, dim=0)
        if o.eval_jitter_std > 0.0:
            cpu_state = torch.random.get_rng_state()
            torch.manual_seed(9001)
            val_z_jit = apply_calibrated_latent_jitter(
                val_z,
                std=o.eval_jitter_std,
                prob=1.0,
                ar_rho=o.eval_jitter_ar_rho,
                channel_std=(channel_std.cpu() if channel_std is not None else None),
            )
            torch.random.set_rng_state(cpu_state)
        m_mels, m_stfts, m_phases, m_r100, gt_r100 = [], [], [], [], []
        for i in range(0, len(val_wav), 16):
            yb = val_wav[i : i + 16].to(device)
            mb = val_mimi[i : i + 16].to(device)
            m_mels.append(float(mel_loss_fn(mb, yb).item()))
            m_stfts.append(float(stft_loss_fn(mb, yb).item()))
            m_phases.append(float(phase_loss_fn(mb, yb).item()))
            for j in range(len(yb)):
                m_r100.append(compute_hop_ripple(mb[j, 0].cpu().numpy(), 24000)["ripple_100hz"])
                gt_r100.append(compute_hop_ripple(yb[j, 0].cpu().numpy(), 24000)["ripple_100hz"])
        mimi_baseline = {
            "mimi_val_mel_vs_gt": float(np.mean(m_mels)),
            "mimi_val_stft_vs_gt": float(np.mean(m_stfts)),
            "mimi_val_phase_vs_gt": float(np.mean(m_phases)),
            "mimi_ripple100": float(np.mean(m_r100)),
            "gt_ripple100": float(np.mean(gt_r100)),
        }
        print(
            f"VAL_BASELINES n={len(val_wav)} "
            f"mimi_mel={mimi_baseline['mimi_val_mel_vs_gt']:.4f} "
            f"mimi_stft={mimi_baseline['mimi_val_stft_vs_gt']:.4f} "
            f"mimi_phase={mimi_baseline['mimi_val_phase_vs_gt']:.4f} "
            f"mimi_r100={mimi_baseline['mimi_ripple100']:.4f} "
            f"gt_r100={mimi_baseline['gt_ripple100']:.4f}",
            flush=True,
        )

    n_gen = sum(p.numel() for p in gen.parameters())
    n_disc = sum(p.numel() for p in disc.parameters())
    if rank == 0:
        print(
            f"VOCODER_V2_INIT dim={o.dim} L={o.num_layers} mult={o.mult} "
            f"pre_k={o.pre_kernel_size} pre_r={o.pre_right_pad} "
            f"k={o.kernel_size} block_r={block_right_pads} istft_r={o.istft_lookahead_hops} "
            f"lookahead_frames={gen.lookahead_frames} "
            f"gen_params={n_gen/1e6:.2f}M disc_params={n_disc/1e6:.2f}M "
            f"world_size={world_size} global_bs={o.local_batch_size * world_size} "
            f"ckpt_dir={ckpt_dir} jitter_std={o.latent_jitter_std} jitter_min={o.latent_jitter_std_min} "
            f"heavy_p={o.latent_heavy_prob} heavy_max={o.latent_heavy_std_max} "
            f"ar_rho={o.latent_ar_rho} nyquist_std={o.latent_nyquist_std} "
            f"disc_warmup={o.disc_warmup_steps} stft_ffts={stft_ffts} phase_ffts={phase_ffts} "
            f"export_prefix={o.export_prefix}",
            flush=True,
        )
        atomic_json(
            run / "config.json",
            {
                "vocoder": gen.config_dict(),
                "args": vars(o),
                "gen_params": n_gen,
                "disc_params": n_disc,
                "world_size": world_size,
                "mimi_baseline": mimi_baseline,
            },
        )

    lr_d_peak = o.lr_disc if o.lr_disc is not None else o.lr
    min_lr_d = o.min_lr * (lr_d_peak / max(o.lr, 1e-12))
    ema = EMA(gen, decay=o.ema_decay)
    opt_g = torch.optim.AdamW(gen.parameters(), lr=o.lr, betas=(0.8, 0.9), weight_decay=0.01)
    opt_d = torch.optim.AdamW(disc.parameters(), lr=lr_d_peak, betas=(0.8, 0.9), weight_decay=0.01)

    start_step = 0
    best_val_score = float("inf")
    ckpt_path = ckpt_dir / "latest.pt"
    if o.resume and ckpt_path.exists():
        ck = torch.load(ckpt_path, map_location="cpu", weights_only=False)
        gen.load_state_dict(ck["gen"])
        disc.load_state_dict(ck["disc"])
        ema.load_state_dict(ck["ema"])
        opt_g.load_state_dict(ck["opt_g"])
        opt_d.load_state_dict(ck["opt_d"])
        start_step = int(ck["step"])
        best_val_score = float(ck.get("best_val_score", ck.get("best_val_mel", float("inf"))))
        if rank == 0:
            print(
                f"VOCODER_V2_RESUMED step={start_step} best_val_score={best_val_score:.4f}",
                flush=True,
            )

    def _run_eval(step_num: int, do_export_samples: bool) -> dict[str, float]:
        sample_dir = ckpt_dir / "val_samples" / f"step-{step_num:06d}" if do_export_samples else None
        ev_ema = evaluate_gt_panel(
            gen,
            ema,
            val_z,
            val_wav,
            val_mimi,
            val_langs,
            mel_loss_fn,
            stft_loss_fn,
            phase_loss_fn,
            device,
            sample_dir=sample_dir,
            tag="ema",
        )
        ev_raw = evaluate_gt_panel(
            gen,
            None,
            val_z,
            val_wav,
            val_mimi,
            val_langs,
            mel_loss_fn,
            stft_loss_fn,
            phase_loss_fn,
            device,
            sample_dir=sample_dir,
            tag="raw",
        )
        ev = {**ev_ema, **ev_raw}
        jit_str = ""
        if val_z_jit is not None:
            ev_jit_ema = evaluate_gt_panel(
                gen,
                ema,
                val_z_jit,
                val_wav,
                val_mimi,
                val_langs,
                mel_loss_fn,
                stft_loss_fn,
                phase_loss_fn,
                device,
                sample_dir=None,
                tag="jit_ema",
            )
            ev.update(ev_jit_ema)
            jit_str = (
                f" jit_mel={ev['val_mel_jit_ema']:.4f} "
                f"jit_stft={ev['val_stft_jit_ema']:.4f} "
                f"jit_phase={ev['val_phase_jit_ema']:.4f}"
            )
        print(
            f"VOCODER_V2_EVAL step={step_num:06d} "
            f"ema_mel={ev['val_mel_ema']:.4f} raw_mel={ev['val_mel_raw']:.4f} "
            f"ema_stft={ev['val_stft_ema']:.4f} ema_phase={ev['val_phase_ema']:.4f} "
            f"r100_ema={ev['val_ripple100_ema']:.4f} r200_ema={ev['val_ripple200_ema']:.4f}"
            f"{jit_str}",
            flush=True,
        )
        with (run / "metrics.jsonl").open("a") as f:
            f.write(json.dumps({"step": step_num, **ev}) + "\n")
        return ev

    if o.eval_step0 and start_step == 0:
        if distributed:
            dist.barrier()
        if rank == 0:
            _run_eval(0, do_export_samples=False)
        if distributed:
            dist.barrier()

    gen_ddp = DDP(gen, device_ids=[device.index]) if distributed else gen
    disc_ddp = DDP(disc, device_ids=[device.index]) if distributed else disc

    stop_requested = False

    def _on_sigusr1(_signum, _frame):
        nonlocal stop_requested
        stop_requested = True

    signal.signal(signal.SIGUSR1, _on_sigusr1)

    def save_ckpt(step: int) -> None:
        if rank != 0:
            return
        tmp = ckpt_dir / "latest.pt.tmp"
        torch.save(
            {
                "step": step,
                "version": "vocos_v2",
                "gen": gen.state_dict(),
                "disc": disc.state_dict(),
                "ema": ema.state_dict(),
                "opt_g": opt_g.state_dict(),
                "opt_d": opt_d.state_dict(),
                "best_val_score": best_val_score,
                "vocoder_config": gen.config_dict(),
            },
            tmp,
        )
        os.replace(tmp, ckpt_path)

    train_samples = o.train_frames * 1920
    warmup_samples = o.warmup_frames * 1920
    tail_samples = o.tail_frames * 1920
    data_iter = iter(loader)

    t0 = time.perf_counter()
    metrics_acc: dict[str, list[float]] = {
        "mel": [],
        "stft": [],
        "phase": [],
        "adv": [],
        "fm": [],
        "disc": [],
    }

    for step in range(start_step, o.steps):
        wav_cpu, crop_modes = next(data_iter)
        wav_full = wav_cpu.unsqueeze(1).to(device, non_blocking=True)

        z_clean = mimi_encode_batch(mimi, wav_full)
        use_mimi_target = (
            o.mimi_target_prob > 0.0
            and ((step * 2654435761) % 1000) / 1000.0 < o.mimi_target_prob
        )
        target_full = mimi_decode_batch(mimi, z_clean) if use_mimi_target else wav_full
        z = apply_calibrated_latent_jitter(
            z_clean,
            std=o.latent_jitter_std,
            prob=o.latent_jitter_prob,
            ar_rho=o.latent_ar_rho,
            channel_std=channel_std,
            std_min=o.latent_jitter_std_min,
            heavy_prob=o.latent_heavy_prob,
            heavy_std_max=o.latent_heavy_std_max,
            nyquist_std=o.latent_nyquist_std,
            nyquist_prob=o.latent_nyquist_prob,
        )

        lr_g = cosine_lr(step, o.lr_warmup, o.steps, o.lr, o.min_lr)
        set_lr(opt_g, lr_g)
        use_disc = step >= o.gan_start_step
        use_gen_gan = step >= (o.gan_start_step + o.disc_warmup_steps)
        if use_disc:
            lr_d = cosine_lr(
                step - o.gan_start_step,
                o.lr_warmup,
                max(1, o.steps - o.gan_start_step),
                lr_d_peak,
                min_lr_d,
            )
            set_lr(opt_d, lr_d)

        with torch.amp.autocast("cuda", dtype=torch.bfloat16, enabled=device.type == "cuda"):
            y_hat_full = gen_ddp(z)

        y_ref, y_hat = slice_aligned_batch(
            target_full,
            y_hat_full,
            crop_modes,
            train_samples=train_samples,
            warmup_samples=warmup_samples,
            tail_samples=tail_samples,
        )

        # 1. Discriminator step
        d_loss_val = 0.0
        if use_disc:
            opt_d.zero_grad(set_to_none=True)
            with torch.amp.autocast("cuda", dtype=torch.bfloat16, enabled=device.type == "cuda"):
                y_rs, y_gs, _, _ = disc_ddp(y_ref, y_hat.detach())
            loss_d = hinge_disc_loss(y_rs, y_gs)
            loss_d.backward()
            torch.nn.utils.clip_grad_norm_(disc_ddp.parameters(), o.grad_clip)
            opt_d.step()
            d_loss_val = float(loss_d.item())

        # 2. Generator step
        opt_g.zero_grad(set_to_none=True)
        loss_mel = mel_loss_fn(y_hat, y_ref)
        loss_stft = stft_loss_fn(y_hat, y_ref)
        loss_phase = phase_loss_fn(y_hat, y_ref)
        loss_g = (
            o.lambda_mel * loss_mel
            + o.lambda_stft * loss_stft
            + o.lambda_phase * loss_phase
        )

        adv_val = 0.0
        fm_val = 0.0
        if use_gen_gan:
            for p in disc.parameters():
                p.requires_grad_(False)
            with torch.amp.autocast("cuda", dtype=torch.bfloat16, enabled=device.type == "cuda"):
                _, y_gs_g, fmap_rs, fmap_gs = disc(y_ref, y_hat)
            loss_adv = hinge_gen_loss(y_gs_g)
            loss_fm = feature_matching_loss(fmap_rs, fmap_gs)
            loss_g = loss_g + o.lambda_adv * loss_adv + o.lambda_fm * loss_fm
            adv_val = float(loss_adv.item())
            fm_val = float(loss_fm.item())

        loss_g.backward()
        if use_gen_gan:
            for p in disc.parameters():
                p.requires_grad_(True)
        torch.nn.utils.clip_grad_norm_(gen_ddp.parameters(), o.grad_clip)
        opt_g.step()
        ema.update(gen)

        metrics_acc["mel"].append(float(loss_mel.item()))
        metrics_acc["stft"].append(float(loss_stft.item()))
        metrics_acc["phase"].append(float(loss_phase.item()))
        metrics_acc["adv"].append(adv_val)
        metrics_acc["fm"].append(fm_val)
        metrics_acc["disc"].append(d_loss_val)

        next_step = step + 1
        if rank == 0 and next_step % o.log_every == 0:
            dt = time.perf_counter() - t0
            sps = o.log_every / max(dt, 1e-6)
            print(
                f"[{o.export_prefix}] step={next_step:06d}/{o.steps} "
                f"mel={np.mean(metrics_acc['mel']):.4f} "
                f"stft={np.mean(metrics_acc['stft']):.4f} "
                f"phase={np.mean(metrics_acc['phase']):.4f} "
                f"adv={np.mean(metrics_acc['adv']):.3f} "
                f"fm={np.mean(metrics_acc['fm']):.3f} "
                f"disc={np.mean(metrics_acc['disc']):.3f} "
                f"lr={lr_g:.2e} {sps:.2f} step/s",
                flush=True,
            )
            for k in metrics_acc:
                metrics_acc[k].clear()
            t0 = time.perf_counter()

        do_eval = next_step % o.eval_every == 0 or next_step == o.steps
        do_export = (
            next_step % o.export_every == 0
            or next_step in (10000, 20000, 40000, 60000, 80000)
            or next_step == o.steps
        )
        if do_eval or do_export:
            if distributed:
                dist.barrier()
            if rank == 0:
                ev = _run_eval(next_step, do_export_samples=do_export)
                use_ema_best = next_step >= 10000 or o.init_ckpt is not None or o.init_from is not None
                if o.best_metric == "dual_mel_stft" and val_z_jit is not None and use_ema_best:
                    score = (
                        0.45 * ev["val_mel_ema"]
                        + 0.45 * ev["val_mel_jit_ema"]
                        + 0.05 * ev["val_stft_ema"]
                        + 0.05 * ev["val_stft_jit_ema"]
                    )
                else:
                    score = ev["val_mel_ema"] if use_ema_best else ev["val_mel_raw"]
                if score < best_val_score:
                    best_val_score = score
                    export_vocoder_v2_safetensors(
                        gen,
                        run / f"{o.export_prefix}-best.safetensors",
                        ema=(ema if use_ema_best else None),
                        step=next_step,
                        val_mel=score,
                        val_phase=(ev["val_phase_ema"] if use_ema_best else ev["val_phase_raw"]),
                        variant=("ema" if use_ema_best else "raw"),
                    )
                if do_export:
                    export_vocoder_v2_safetensors(
                        gen,
                        ckpt_dir / f"{o.export_prefix}-ema-step-{next_step:06d}.safetensors",
                        ema=ema,
                        step=next_step,
                        val_mel=ev["val_mel_ema"],
                        val_phase=ev["val_phase_ema"],
                        variant="ema",
                    )
                    export_vocoder_v2_safetensors(
                        gen,
                        ckpt_dir / f"{o.export_prefix}-raw-step-{next_step:06d}.safetensors",
                        ema=None,
                        step=next_step,
                        val_mel=ev["val_mel_raw"],
                        val_phase=ev["val_phase_raw"],
                        variant="raw",
                    )
                    export_vocoder_v2_safetensors(
                        gen,
                        ckpt_dir / f"{o.export_prefix}-latest-ema.safetensors",
                        ema=ema,
                        step=next_step,
                        val_mel=ev["val_mel_ema"],
                        val_phase=ev["val_phase_ema"],
                        variant="ema",
                    )
            if distributed:
                dist.barrier()

        if next_step % o.ckpt_every == 0 or stop_requested or next_step == o.steps:
            if distributed:
                dist.barrier()
            save_ckpt(next_step)
            if stop_requested and rank == 0:
                export_vocoder_v2_safetensors(
                    gen,
                    ckpt_dir / f"{o.export_prefix}-latest-ema.safetensors",
                    ema=ema,
                    step=next_step,
                    variant="ema",
                )
            if distributed:
                dist.barrier()
            if stop_requested:
                if rank == 0:
                    print(f"VOCODER_V2_PREEMPT_SAVED step={next_step}", flush=True)
                break

    if rank == 0:
        print(f"VOCODER_V2_DONE best_val_score={best_val_score:.4f}", flush=True)
    if distributed:
        dist.destroy_process_group()


if __name__ == "__main__":
    main()
