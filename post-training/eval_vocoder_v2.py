"""Evaluate Vocos v2 (and v1) checkpoints against GT 24 kHz and Mimi FP32 on held-out GT or studio panels.

Supports both v1 (`delay_samples=0, pre_right_pad=0`) and v2 (`lookahead_frames=2`) checkpoints
automatically via metadata `config_json`. Measures UTMOS22 (overall + EN), Multi-Scale Mel L1,
MR-STFT, Anti-Wrapping Phase loss, and 100/200 Hz hop-boundary ripple.
"""

from __future__ import annotations

import argparse
import json
import os
from pathlib import Path

import numpy as np
import safetensors
import safetensors.torch
import torch

from pokka.vocoder.dataset import load_val_panel
from pokka.vocoder.models import (
    AntiWrappingPhaseLoss,
    MultiResolutionSTFTLoss,
    MultiScaleMelLoss,
    build_vocoder_v2,
    compute_hop_ripple,
)

DEFAULT_UTMOS_REPO = Path(
    "/nobackup/autodelete/usr/bgubler7/pokka/eval/torch_cache/hub/tarepan_SpeechMOS_v1.2.0"
)
DEFAULT_TORCH_HOME = Path("/nobackup/autodelete/usr/bgubler7/pokka/eval/torch_cache")


@torch.inference_mode()
def score_wavs(
    wavs: torch.Tensor,
    gt_wavs: torch.Tensor,
    langs: list[str],
    mos_model,
    mel_fn: MultiScaleMelLoss,
    stft_fn: MultiResolutionSTFTLoss,
    phase_fn: AntiWrappingPhaseLoss,
    device: torch.device,
) -> dict[str, float]:
    mel_vals, stft_vals, phase_vals = [], [], []
    r100_vals, r200_vals, rat100_vals = [], [], []
    utmos_all, utmos_en = [], []

    for i in range(0, len(wavs), 16):
        yh = wavs[i : i + 16].to(device)
        yg = gt_wavs[i : i + 16].to(device)
        mel_vals.append(float(mel_fn(yh, yg).item()))
        stft_vals.append(float(stft_fn(yh, yg).item()))
        phase_vals.append(float(phase_fn(yh, yg).item()))
        scores = mos_model(yh[:, 0].float(), sr=24000).detach().cpu().numpy()
        yh_np = yh[:, 0].float().cpu().numpy()
        for j in range(len(yh)):
            sc = float(scores[j])
            utmos_all.append(sc)
            if langs[i + j] == "en":
                utmos_en.append(sc)
            rip = compute_hop_ripple(yh_np[j], 24000)
            r100_vals.append(rip["ripple_100hz"])
            r200_vals.append(rip["ripple_200hz"])
            rat100_vals.append(rip["ratio_100hz"])

    return {
        "utmos_all": round(float(np.mean(utmos_all)), 4),
        "utmos_en": round(float(np.mean(utmos_en)), 4) if utmos_en else 0.0,
        "mel_l1": round(float(np.mean(mel_vals)), 4),
        "mr_stft": round(float(np.mean(stft_vals)), 4),
        "phase": round(float(np.mean(phase_vals)), 4),
        "ripple_100hz": round(float(np.mean(r100_vals)), 5),
        "ripple_200hz": round(float(np.mean(r200_vals)), 5),
        "ratio_100hz": round(float(np.mean(rat100_vals)), 3),
    }


def _load_any_vocos(path: Path, device: torch.device):
    with safetensors.safe_open(str(path), framework="pt") as f:
        meta = f.metadata() or {}
    cfg = json.loads(meta["config_json"])
    delay = int(cfg.pop("delay_samples", 0))
    # Backwards-compat for v1 checkpoints (which omit pre_right_pad / block_right_pads / istft_lookahead_hops)
    if "pre_right_pad" not in cfg:
        cfg["pre_right_pad"] = 0
    if "block_right_pads" not in cfg:
        cfg["block_right_pads"] = [0] * int(cfg.get("num_layers", 8))
    if "istft_lookahead_hops" not in cfg:
        cfg["istft_lookahead_hops"] = 0
    model = build_vocoder_v2(**cfg).to(device).eval()
    sd = safetensors.torch.load_file(str(path))
    model.load_state_dict({k.removeprefix("vocos."): v for k, v in sd.items()}, strict=True)
    return model, delay


def main() -> None:
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--manifest-dir", default="runs/rc-pokka-v5-vocoder/clean_manifest")
    p.add_argument("--val-panel-file", default="val_panel.npz")
    p.add_argument("--model-config", default="training/configs/model_mini_12l.yaml")
    p.add_argument("--mimi-weights", default="rc/assets/mimi.safetensors")
    p.add_argument("--checkpoints", nargs="+", required=True)
    p.add_argument("--utmos-repo", type=Path, default=DEFAULT_UTMOS_REPO)
    p.add_argument("--torch-home", type=Path, default=DEFAULT_TORCH_HOME)
    p.add_argument("--out-json", type=Path, default=None)
    args = p.parse_args()

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    if args.torch_home.exists():
        os.environ["TORCH_HOME"] = str(args.torch_home)
        torch.hub.set_dir(str(args.torch_home / "hub"))

    if args.utmos_repo.exists():
        mos_model = (
            torch.hub.load(str(args.utmos_repo), "utmos22_strong", trust_repo=True, source="local")
            .eval()
            .to(device)
        )
    else:
        mos_model = (
            torch.hub.load("tarepan/SpeechMOS:v1.2.0", "utmos22_strong", trust_repo=True)
            .eval()
            .to(device)
        )

    langs, _, val_wav = load_val_panel(args.manifest_dir, filename=args.val_panel_file)
    mel_fn = MultiScaleMelLoss(sample_rate=24000).to(device)
    stft_fn = MultiResolutionSTFTLoss().to(device)
    phase_fn = AntiWrappingPhaseLoss().to(device)

    from pokka.train_lib.vocoder_train import (
        load_frozen_mimi,
        mimi_decode_batch,
        mimi_encode_batch,
    )

    mimi = load_frozen_mimi(args.model_config, args.mimi_weights, device)
    zs, mis = [], []
    for i in range(0, len(val_wav), 16):
        wb = val_wav[i : i + 16].to(device)
        zb = mimi_encode_batch(mimi, wb)
        zs.append(zb.cpu())
        mis.append(mimi_decode_batch(mimi, zb).cpu())
    val_z = torch.cat(zs, dim=0)
    val_mimi = torch.cat(mis, dim=0)

    results: dict[str, dict[str, float]] = {}
    results["GT_24k"] = score_wavs(val_wav, val_wav, langs, mos_model, mel_fn, stft_fn, phase_fn, device)
    results["Mimi_FP32"] = score_wavs(val_mimi, val_wav, langs, mos_model, mel_fn, stft_fn, phase_fn, device)

    for ckpt in args.checkpoints:
        path = Path(ckpt)
        model, delay = _load_any_vocos(path, device)
        outs = []
        with torch.inference_mode():
            for i in range(0, len(val_z), 16):
                outs.append(model(val_z[i : i + 16].to(device)).cpu())
        wav_hat = torch.cat(outs, dim=0)
        if delay > 0:
            wav_hat_c = wav_hat[:, :, delay:]
            gt_c = val_wav[:, :, :-delay]
        else:
            wav_hat_c = wav_hat
            gt_c = val_wav
        label = f"{path.parent.name}/{path.stem}"
        results[label] = score_wavs(wav_hat_c, gt_c, langs, mos_model, mel_fn, stft_fn, phase_fn, device)

    print(
        f"\n{'MODEL':44s} {'UTMOS':>7s} {'UTMOS_EN':>8s} {'MEL':>7s} {'STFT':>7s} {'PHASE':>7s} {'R100':>8s} {'RAT100':>7s}"
    )
    for k, v in results.items():
        print(
            f"{k:44s} {v['utmos_all']:7.4f} {v['utmos_en']:8.4f} "
            f"{v['mel_l1']:7.4f} {v['mr_stft']:7.4f} {v['phase']:7.4f} "
            f"{v['ripple_100hz']:8.5f} {v['ratio_100hz']:7.3f}"
        )
    if args.out_json is not None:
        args.out_json.parent.mkdir(parents=True, exist_ok=True)
        args.out_json.write_text(json.dumps(results, indent=2) + "\n")


if __name__ == "__main__":
    main()
