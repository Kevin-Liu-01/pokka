#!/usr/bin/env python3
"""Export a slim, browser/edge-ready Pokka v5 bundle for pokka-rs (WASM / WebGPU / CPU).

What it optimizes (zero retraining, bit-close):
  1. Drops `mimi.*` encoder weights (-19.5 MB; preset voices are pre-encoded latents ~8 KB each).
  2. Pre-fuses `flow_net.time_embed[0](0) + time_embed[1](1)` -> `flow_net.t_const` [768] F32.
  3. Pre-fuses all 6+1 `adaLN_modulation.1` weights/biases -> `flow_net.fused_adaln.*` (Q8_64).
  4. Quantizes `flow_net.cond_embed` and `res_blocks.*.mlp.{0,2}` from F32 to Q8_64 (-63 MB!).
  5. Copies `config.json`, `tokenizer-v5.json`, `voices/`, and selected frontend dicts (`assets/`).

Cuts Pokka-Mini v5 12L from ~196 MB down to ~103 MB total with near-zero quality loss!
"""

from __future__ import annotations

import argparse
import json
import shutil
from pathlib import Path

import numpy as np
from safetensors import safe_open
from safetensors.numpy import save_file

from pokka.inference.export import eval_time_embed_np, quantize_affine, quantize_flow_net_q8


def quantize_q8_64(w_f32: np.ndarray) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Quantize 2D `[out, in]` F32 matrix into Q8_64 `(u32, f16 scales, f16 biases)`."""
    wq, scales, biases = quantize_affine(w_f32.astype(np.float32, copy=False), group_size=64, bits=8)
    return (
        wq,
        np.ascontiguousarray(scales.astype(np.float16)),
        np.ascontiguousarray(biases.astype(np.float16)),
    )


def export_web_bundle(src_dir: Path, dst_dir: Path, keep_all_dicts: bool = False) -> None:
    dst_dir.mkdir(parents=True, exist_ok=True)
    cfg = json.loads((src_dir / "config.json").read_text())
    depth = int(cfg["arch"]["flow_depth"])

    raw: dict[str, np.ndarray] = {}
    with safe_open(str(src_dir / "model.safetensors"), framework="numpy") as f:
        for k in f.keys():
            if k.startswith("mimi."):
                continue
            raw[k] = f.get_tensor(k)

    # Pre-fuse + Q8_64 quantize flow_net (idempotent if src bundle already stores Q8_64 flow_net)
    out_tensors: dict[str, np.ndarray] = {
        k: v for k, v in raw.items() if not k.startswith("flow_lm.flow_net.")
    }
    out_tensors.update(quantize_flow_net_q8(raw, flow_depth=depth, group_size=64))

    save_file(out_tensors, str(dst_dir / "model.safetensors"))

    # Copy config, tokenizer, frontend pin, voices, and dicts
    cfg["web_bundle"] = True
    cfg["has_mimi"] = False
    cfg.pop("mimi_encoder_only", None)
    cfg["flow_quantization"] = {"bits": 8, "group_size": 64, "fused_adaln": True}
    (dst_dir / "config.json").write_text(json.dumps(cfg, indent=2))

    tok_name = cfg.get("tokenizer_file", "tokenizer-v5.json")
    shutil.copy2(src_dir / tok_name, dst_dir / tok_name)
    pin_name = cfg.get("frontend_pin_file", "frontend-pin.json")
    if (src_dir / pin_name).is_file():
        shutil.copy2(src_dir / pin_name, dst_dir / pin_name)

    voices_name = cfg.get("voices_dir", "voices")
    if (src_dir / voices_name).is_dir():
        shutil.copytree(src_dir / voices_name, dst_dir / voices_name, dirs_exist_ok=True)

    assets_name = cfg.get("frontend_assets_dir", "assets")
    src_assets = src_dir / assets_name
    if src_assets.is_dir():
        dst_assets = dst_dir / assets_name
        dst_assets.mkdir(exist_ok=True)
        for p_asset in src_assets.glob("*.json.gz"):
            if keep_all_dicts or p_asset.name in ("en_us.json.gz", "en_gb.json.gz", "fr_ipa.json.gz"):
                shutil.copy2(p_asset, dst_assets / p_asset.name)
        en_pos = src_assets / "en_pos.bin.gz"
        if en_pos.is_file():
            shutil.copy2(en_pos, dst_assets / en_pos.name)
        for lic in ("LICENSES.md", "READINGS-LICENSES.txt"):
            if (src_assets / lic).is_file():
                shutil.copy2(src_assets / lic, dst_assets / lic)

    src_mb = (src_dir / "model.safetensors").stat().st_size / 1e6
    dst_mb = (dst_dir / "model.safetensors").stat().st_size / 1e6
    print(f"Exported web bundle -> {dst_dir}")
    print(f"  model.safetensors: {src_mb:.1f} MB -> {dst_mb:.1f} MB ({(1 - dst_mb / src_mb) * 100:.1f}% smaller!)")


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("src_dir", type=Path)
    ap.add_argument("dst_dir", type=Path)
    ap.add_argument("--all-dicts", action="store_true")
    args = ap.parse_args()
    export_web_bundle(args.src_dir, args.dst_dir, keep_all_dicts=args.all_dicts)


if __name__ == "__main__":
    main()
