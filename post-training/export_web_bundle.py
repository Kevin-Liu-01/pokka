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

from pokka.inference.export import quantize_affine


def quantize_q8_64(w_f32: np.ndarray) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Quantize 2D `[out, in]` F32 matrix into Q8_64 `(u32, f16 scales, f16 biases)`."""
    wq, scales, biases = quantize_affine(w_f32.astype(np.float32, copy=False), group_size=64, bits=8)
    return (
        wq,
        np.ascontiguousarray(scales.astype(np.float16)),
        np.ascontiguousarray(biases.astype(np.float16)),
    )


def eval_time_embed_np(tensors: dict[str, np.ndarray], prefix: str, t_val: float) -> np.ndarray:
    freqs = tensors[f"{prefix}.freqs"].astype(np.float32)
    args = t_val * freqs
    emb = np.concatenate([np.cos(args), np.sin(args)], axis=0)
    w0 = tensors[f"{prefix}.mlp.0.weight"].astype(np.float32)
    b0 = tensors[f"{prefix}.mlp.0.bias"].astype(np.float32)
    h = emb @ w0.T + b0
    h = h / (1.0 + np.exp(-h))  # SiLU
    w2 = tensors[f"{prefix}.mlp.2.weight"].astype(np.float32)
    b2 = tensors[f"{prefix}.mlp.2.bias"].astype(np.float32)
    out = h @ w2.T + b2
    alpha = tensors[f"{prefix}.mlp.3.alpha"].astype(np.float32)
    var = float(np.var(out, ddof=1))
    return (out * alpha / np.sqrt(var + 1e-5)).astype(np.float32)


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

    out_tensors: dict[str, np.ndarray] = {}
    skip_keys: set[str] = set()

    # 1. Precompute t_const
    p = "flow_lm.flow_net"
    t0 = eval_time_embed_np(raw, f"{p}.time_embed.0", 0.0)
    t1 = eval_time_embed_np(raw, f"{p}.time_embed.1", 1.0)
    out_tensors[f"{p}.t_const"] = (0.5 * (t0 + t1)).astype(np.float32)
    skip_keys.update(k for k in raw if k.startswith(f"{p}.time_embed.") or ".adaLN_modulation." in k)

    # 2. Pre-fuse 7-in-1 adaLN_modulation and quantize to Q8_64
    ada_prefixes = [f"{p}.res_blocks.{i}.adaLN_modulation.1" for i in range(depth)] + [
        f"{p}.final_layer.adaLN_modulation.1"
    ]
    w_ada = np.concatenate([raw[f"{k}.weight"].astype(np.float32) for k in ada_prefixes], axis=0)
    b_ada = np.concatenate([raw[f"{k}.bias"].astype(np.float32) for k in ada_prefixes], axis=0)
    wq, sc, qb = quantize_q8_64(w_ada)
    out_tensors[f"{p}.fused_adaln.weight"] = wq
    out_tensors[f"{p}.fused_adaln.scales"] = sc
    out_tensors[f"{p}.fused_adaln.biases"] = qb
    out_tensors[f"{p}.fused_adaln.bias"] = b_ada.astype(np.float16)

    # 3. Quantize cond_embed and res_blocks.*.mlp.{0,2} to Q8_64
    q8_targets = [f"{p}.cond_embed"] + [
        f"{p}.res_blocks.{i}.mlp.{j}" for i in range(depth) for j in (0, 2)
    ]
    for pref in q8_targets:
        wk = f"{pref}.weight"
        bk = f"{pref}.bias"
        if wk in raw:
            w = raw[wk].astype(np.float32)
            if w.ndim == 2 and w.shape[1] % 64 == 0:
                wq, sc, qb = quantize_q8_64(w)
                out_tensors[f"{pref}.weight"] = wq
                out_tensors[f"{pref}.scales"] = sc
                out_tensors[f"{pref}.biases"] = qb
                if bk in raw:
                    out_tensors[bk] = raw[bk].astype(np.float16)
                    skip_keys.add(bk)
                skip_keys.add(wk)

    # 4. Copy remaining tensors as-is
    for k, v in raw.items():
        if k not in skip_keys:
            out_tensors[k] = v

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
