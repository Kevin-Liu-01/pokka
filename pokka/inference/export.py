"""Pure-NumPy/PyTorch Pokka bundle exporter (zero MLX dependency).

Exports PyTorch Pokka checkpoints (Flagship 421M, Mini 12L/8L with or without `z_proj`,
Partial or Full RoPE, v4 or v5) and streaming Pokka Vocos checkpoints into self-contained
safetensors bundles compatible with `pokka._native` (Metal, WebGPU, CPU, WASM) and all
existing Pokka 1.0 / 1.1 bundle tooling.
"""

from __future__ import annotations

import json
import re
import shutil
from pathlib import Path
from typing import Any, Sequence

import numpy as np
from safetensors import safe_open
from safetensors.numpy import load_file as load_safetensors_np
from safetensors.numpy import save_file as save_safetensors_np

_MIMI_DECODER_PREFIXES = (
    "mimi.decoder.",
    "mimi.decoder_transformer.",
    "mimi.upsample.",
    "mimi.quantizer.",
)

_FLOW_LM_FP16_PREFIXES = (
    "flow_lm.transformer.",
    "flow_lm.conditioner.",
    "flow_lm.input_linear.",
    "flow_lm.out_norm.",
    "flow_lm.z_proj.",
)

_FLOW_LM_FP16_EXACT = {
    "flow_lm.bos_before_voice",
    "flow_lm.speaker_proj_weight",
}

_MODE_BITS = {"q8": 8, "q6": 6, "q4": 4}


def _load_safetensors(path: str | Path) -> dict[str, np.ndarray]:
    """Load safetensors as NumPy arrays, falling back to PyTorch only for bfloat16 tensors."""
    try:
        return load_safetensors_np(str(path))
    except TypeError:
        import torch
        from safetensors.torch import load_file as load_safetensors_pt

        pt_tensors = load_safetensors_pt(str(path))
        return {
            k: (t.float() if t.dtype == torch.bfloat16 else t).numpy()
            for k, t in pt_tensors.items()
        }


def _store_quantized_weight(
    out: dict[str, np.ndarray],
    prefix: str,
    weight: np.ndarray,
    *,
    group_size: int,
    bits: int,
) -> None:
    wq, scales, biases = quantize_affine(weight, group_size=group_size, bits=bits)
    out[f"{prefix}.weight"] = wq
    out[f"{prefix}.scales"] = scales
    out[f"{prefix}.biases"] = biases


def quantize_affine(
    w: np.ndarray,
    *,
    group_size: int = 64,
    bits: int = 4,
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Group-wise zero-preserving affine quantization matching the Pokka/MLX safetensors layout.

    Args:
        w: 2D weight matrix `[out_dim, in_dim]` in `float16` or `float32`.
        group_size: Number of input channels per group (default 64).
        bits: Quantization bit-width (`4`, `6`, or `8`).

    Returns:
        `(packed_u32, scales, biases)` where `packed_u32` is `uint32` packed LSB-first,
        and `scales`/`biases` preserve `w.dtype` with shape `[out_dim, in_dim // group_size]`.
    """
    if w.ndim != 2:
        raise ValueError(f"Expected 2D weight matrix, got shape {w.shape}")
    if bits not in (4, 6, 8):
        raise ValueError(f"Unsupported quantization bits={bits}; expected 4, 6, or 8")
    out_dim, in_dim = w.shape
    if in_dim % group_size != 0:
        raise ValueError(f"in_dim={in_dim} is not divisible by group_size={group_size}")
    if bits == 6 and in_dim % 16 != 0:
        raise ValueError(f"in_dim={in_dim} must be divisible by 16 for 6-bit packing")

    orig_dtype = w.dtype if w.dtype in (np.float16, np.float32) else np.float32
    n_groups = in_dim // group_size
    n_bins_int = (1 << bits) - 1
    n_bins = np.float32(n_bins_int)
    eps = np.float32(1e-7)

    wg = w.astype(np.float32, copy=False).reshape(out_dim, n_groups, group_size)
    w_min = wg.min(axis=-1)
    w_max = wg.max(axis=-1)

    scale = np.maximum((w_max - w_min) / n_bins, eps)
    side = np.abs(w_min) > np.abs(w_max)
    scale = np.where(side, scale, -scale)
    edge = np.where(side, w_min, w_max)
    ratio = edge / scale
    q0 = np.trunc(ratio + np.copysign(np.float32(0.5), ratio))
    at_zero = q0 == np.float32(0.0)
    safe_q0 = np.where(at_zero, np.float32(1.0), q0)
    scale = np.where(at_zero, scale, edge / safe_q0)
    bias = np.where(at_zero, np.float32(0.0), edge)

    val = (wg - bias[..., None]) / scale[..., None]
    val = np.clip(val, np.float32(0.0), n_bins)
    q = np.floor(val + np.float32(0.5)).astype(np.uint32)
    q = np.minimum(q, np.uint32(n_bins_int))

    if bits in (4, 8):
        per_u32 = 32 // bits
        qr = q.reshape(out_dim, in_dim // per_u32, per_u32)
        shifts = (np.arange(per_u32, dtype=np.uint32) * np.uint32(bits))[None, None, :]
        packed = np.bitwise_or.reduce(qr << shifts, axis=-1).astype(np.uint32)
    else:
        # 16 6-bit values = 96 bits = 3 uint32 words
        qr = q.reshape(out_dim, in_dim // 16, 16)
        packed = np.zeros((out_dim, in_dim // 16, 3), dtype=np.uint32)
        for i in range(16):
            bit_pos = i * 6
            word = bit_pos // 32
            shift = bit_pos % 32
            packed[:, :, word] |= qr[:, :, i] << np.uint32(shift)
            if shift + 6 > 32:
                packed[:, :, word + 1] |= qr[:, :, i] >> np.uint32(32 - shift)
        packed = packed.reshape(out_dim, -1)

    return (
        np.ascontiguousarray(packed, dtype=np.uint32),
        np.ascontiguousarray(scale.astype(orig_dtype)),
        np.ascontiguousarray(bias.astype(orig_dtype)),
    )


def dequantize_affine(
    packed: np.ndarray,
    scales: np.ndarray,
    biases: np.ndarray,
    *,
    group_size: int = 64,
    bits: int = 4,
) -> np.ndarray:
    """Dequantize `(packed_u32, scales, biases)` back into a `[out_dim, in_dim]` float32 matrix."""
    out_dim, n_groups = scales.shape
    in_dim = n_groups * group_size
    mask = np.uint32((1 << bits) - 1)

    if bits in (4, 8):
        per_u32 = 32 // bits
        shifts = (np.arange(per_u32, dtype=np.uint32) * np.uint32(bits))[None, None, :]
        q = ((packed[:, :, None] >> shifts) & mask).reshape(out_dim, n_groups, group_size)
    elif bits == 6:
        p3 = packed.reshape(out_dim, in_dim // 16, 3)
        q_blk = np.zeros((out_dim, in_dim // 16, 16), dtype=np.uint32)
        for i in range(16):
            bit_pos = i * 6
            word = bit_pos // 32
            shift = bit_pos % 32
            val = p3[:, :, word] >> np.uint32(shift)
            if shift + 6 > 32:
                val |= p3[:, :, word + 1] << np.uint32(32 - shift)
            q_blk[:, :, i] = val & mask
        q = q_blk.reshape(out_dim, n_groups, group_size)
    else:
        raise ValueError(f"Unsupported quantization bits={bits}")

    sc = scales.astype(np.float32)[..., None]
    bi = biases.astype(np.float32)[..., None]
    return (q.astype(np.float32) * sc + bi).reshape(out_dim, in_dim)


def eval_time_embed_np(tensors: dict[str, np.ndarray], prefix: str, t_val: float) -> np.ndarray:
    """Evaluate a FlowNet sinusoidal time-embedding MLP at scalar `t_val` in float32."""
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


def _quantize_flow_q8(
    w_f32: np.ndarray,
    *,
    group_size: int = 64,
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    wq, scales, biases = quantize_affine(
        w_f32.astype(np.float32, copy=False),
        group_size=group_size,
        bits=8,
    )
    return (
        wq,
        np.ascontiguousarray(scales.astype(np.float16)),
        np.ascontiguousarray(biases.astype(np.float16)),
    )


def quantize_flow_net_q8(
    tensors: dict[str, np.ndarray],
    *,
    flow_depth: int,
    group_size: int = 64,
) -> dict[str, np.ndarray]:
    """Pre-fuse `time_embed` + `adaLN_modulation` and quantize FlowNet matmuls to Q8_64.

    Idempotent: if `flow_lm.flow_net.fused_adaln.weight` is already present, returns the
    existing `flow_lm.flow_net.*` tensors unchanged.
    """
    p = "flow_lm.flow_net"
    flow_src = {k: v for k, v in tensors.items() if k.startswith(f"{p}.")}
    if f"{p}.fused_adaln.weight" in flow_src:
        return {k: np.ascontiguousarray(v) for k, v in flow_src.items()}

    out: dict[str, np.ndarray] = {}
    skip_keys: set[str] = set()

    # 1. Precompute 1-step LSD time embedding constant: 0.5 * (time_embed[0](0) + time_embed[1](1))
    t0 = eval_time_embed_np(flow_src, f"{p}.time_embed.0", 0.0)
    t1 = eval_time_embed_np(flow_src, f"{p}.time_embed.1", 1.0)
    out[f"{p}.t_const"] = np.ascontiguousarray((0.5 * (t0 + t1)).astype(np.float32))
    skip_keys.update(
        k for k in flow_src if k.startswith(f"{p}.time_embed.") or ".adaLN_modulation." in k
    )

    # 2. Pre-fuse (depth + 1) adaLN_modulation projections and quantize to Q8_64
    ada_prefixes = [f"{p}.res_blocks.{i}.adaLN_modulation.1" for i in range(flow_depth)] + [
        f"{p}.final_layer.adaLN_modulation.1"
    ]
    w_ada = np.concatenate([flow_src[f"{k}.weight"].astype(np.float32) for k in ada_prefixes], axis=0)
    b_ada = np.concatenate([flow_src[f"{k}.bias"].astype(np.float32) for k in ada_prefixes], axis=0)
    if w_ada.ndim == 2 and w_ada.shape[1] % group_size == 0:
        wq, sc, qb = _quantize_flow_q8(w_ada, group_size=group_size)
        out[f"{p}.fused_adaln.weight"] = wq
        out[f"{p}.fused_adaln.scales"] = sc
        out[f"{p}.fused_adaln.biases"] = qb
        out[f"{p}.fused_adaln.bias"] = np.ascontiguousarray(b_ada.astype(np.float16))
    else:
        out[f"{p}.fused_adaln.weight"] = np.ascontiguousarray(w_ada)
        out[f"{p}.fused_adaln.bias"] = np.ascontiguousarray(b_ada)

    # 3. Quantize cond_embed and res_blocks.*.mlp.{0,2} to Q8_64
    q8_targets = [f"{p}.cond_embed"] + [
        f"{p}.res_blocks.{i}.mlp.{j}" for i in range(flow_depth) for j in (0, 2)
    ]
    for pref in q8_targets:
        wk = f"{pref}.weight"
        bk = f"{pref}.bias"
        if wk in flow_src:
            w = flow_src[wk].astype(np.float32)
            if w.ndim == 2 and w.shape[1] % group_size == 0:
                wq, sc, qb = _quantize_flow_q8(w, group_size=group_size)
                out[f"{pref}.weight"] = wq
                out[f"{pref}.scales"] = sc
                out[f"{pref}.biases"] = qb
                if bk in flow_src:
                    out[bk] = np.ascontiguousarray(flow_src[bk].astype(np.float16))
                    skip_keys.add(bk)
                skip_keys.add(wk)

    # 4. Copy remaining small FlowNet tensors (input_proj, final_layer.linear, in_ln) as-is
    for k, v in flow_src.items():
        if k not in skip_keys:
            out[k] = np.ascontiguousarray(v)

    return out


def _seanet_name_map(prefix: str, ratios: list[int], n_res: int, encoder: bool) -> dict[str, str]:
    names = {f"{prefix}.model.0": f"{prefix}.init_conv1d"}
    idx = 1
    for layer in range(len(ratios)):
        dest = f"{prefix}.layers.{layer}"
        if not encoder:
            names[f"{prefix}.model.{idx + 1}"] = f"{dest}.upsample"
            idx += 2
        for r in range(n_res):
            for b in range(2):
                names[f"{prefix}.model.{idx}.block.{2 * b + 1}"] = (
                    f"{dest}.residuals.{r}.block.{b}"
                )
            idx += 1
        if encoder:
            names[f"{prefix}.model.{idx + 1}"] = f"{dest}.downsample"
            idx += 2
    names[f"{prefix}.model.{idx + 1}"] = f"{prefix}.final_conv1d"
    return names


def map_torch_mimi_weights(
    weights: dict[str, np.ndarray],
    *,
    drop_decoder: bool = False,
) -> dict[str, np.ndarray]:
    """Map PyTorch Mimi tensor names & 3D conv layouts into Pokka bundle format."""
    seanet_map = {}
    seanet_map.update(_seanet_name_map("mimi.encoder", [6, 5, 4], 1, encoder=True))
    seanet_map.update(_seanet_name_map("mimi.decoder", [6, 5, 4], 1, encoder=False))
    seanet_items = sorted(seanet_map.items(), key=lambda item: -len(item[0]))

    mapped: dict[str, np.ndarray] = {}
    for k, v in weights.items():
        if not k.startswith("mimi."):
            continue
        if drop_decoder and k.startswith(_MIMI_DECODER_PREFIXES):
            continue
        nk = k
        for src, dst in seanet_items:
            if nk.startswith(src + "."):
                nk = dst + nk[len(src) :]
                break
        nk = re.sub(
            r"(\.(?:encoder|decoder)_transformer\.transformer\.layers\.\d+)\.(linear[12])\.",
            r"\1.gating.\2.",
            nk,
        )
        nk = re.sub(r"\.(conv|convtr)\.(weight|bias)$", r".\1.\1.\2", nk)
        if v.ndim == 3 and nk.endswith(".weight"):
            if ".convtr." in nk:
                v = v.transpose(0, 2, 1) if nk.startswith("mimi.upsample.") else v.transpose(1, 2, 0)
            else:
                v = v.transpose(0, 2, 1)
        mapped[nk] = np.ascontiguousarray(v)
    return mapped


def _compute_lookahead_frames(
    pre_right_pad: int,
    block_right_pads: Sequence[int],
    istft_lookahead_hops: int,
    upsample_factor: int = 8,
) -> int:
    r_blocks = sum(int(r) for r in block_right_pads)
    sub_la = (upsample_factor - 1 + r_blocks + int(istft_lookahead_hops)) // upsample_factor
    return int(pre_right_pad) + int(sub_la)


def load_vocos_config(vocos_path: str | Path) -> tuple[str, dict[str, Any]]:
    """Read `(arch, config)` metadata from a PyTorch Pokka Vocos / WaveNeXt safetensors file."""
    path = Path(vocos_path)
    with safe_open(str(path), framework="numpy") as f:
        meta = f.metadata() or {}
        head_shape = None
        for cand in ("vocos.head.weight", "head.weight"):
            if cand in f.keys():
                head_shape = f.get_slice(cand).get_shape()
                break

    cfg_raw = json.loads(meta["config_json"]) if "config_json" in meta else {}
    arch = cfg_raw.pop("arch", meta.get("arch", None))
    cfg_raw.pop("sample_rate", None)
    cfg_raw.pop("delay_samples", None)
    cfg_raw.pop("lookahead_frames", None)

    if arch is None:
        hop = int(cfg_raw.get("hop_length", 240))
        head_out = int(head_shape[0]) if head_shape is not None else 0
        arch = "wavenext" if head_out == hop else "vocos"

    base_cfg: dict[str, Any] = {
        "in_dim": int(cfg_raw.get("in_dim", 32)),
        "dim": int(cfg_raw.get("dim", 512)),
        "num_layers": int(cfg_raw.get("num_layers", 8)),
        "mult": int(cfg_raw.get("mult", 3)),
        "pre_kernel_size": int(cfg_raw.get("pre_kernel_size", 3)),
        "kernel_size": int(cfg_raw.get("kernel_size", 7)),
        "upsample_factor": int(cfg_raw.get("upsample_factor", 8)),
        "hop_length": int(cfg_raw.get("hop_length", 240)),
        "sample_rate": 24000,
    }

    if arch == "wavenext":
        return arch, {"arch": "wavenext", **base_cfg}

    if arch != "vocos":
        raise ValueError(f"Unsupported vocoder arch: {arch!r}")

    num_layers = base_cfg["num_layers"]
    upsample_factor = base_cfg["upsample_factor"]
    pre_right_pad = int(cfg_raw.get("pre_right_pad", 0))
    block_right_pads_raw = cfg_raw.get("block_right_pads")
    block_right_pads = (
        [0] * num_layers if block_right_pads_raw is None else [int(r) for r in block_right_pads_raw]
    )
    istft_lookahead_hops = int(cfg_raw.get("istft_lookahead_hops", 0))
    has_lookahead = (
        pre_right_pad > 0
        or any(r > 0 for r in block_right_pads)
        or istft_lookahead_hops > 0
    )

    cfg = {
        **base_cfg,
        "n_fft": int(cfg_raw.get("n_fft", 960)),
        "log_mag_min": float(cfg_raw.get("log_mag_min", -12.0)),
        "log_mag_max": float(cfg_raw.get("log_mag_max", 6.0)),
    }
    if has_lookahead:
        cfg.update(
            {
                "pre_right_pad": pre_right_pad,
                "block_right_pads": list(block_right_pads),
                "istft_lookahead_hops": istft_lookahead_hops,
                "lookahead_frames": _compute_lookahead_frames(
                    pre_right_pad,
                    block_right_pads,
                    istft_lookahead_hops,
                    upsample_factor,
                ),
            }
        )
    return arch, cfg


def convert_torch_vocos_weights(
    vocos_path: str | Path,
    *,
    mode: str = "q8",
    group_size: int = 64,
) -> tuple[dict[str, np.ndarray], dict[str, Any]]:
    """Convert a PyTorch Vocos / WaveNeXt checkpoint to bundle tensors (`vocos.*`) and metadata."""
    if mode not in ("fp32", "fp16", "q8"):
        raise ValueError(f"Unsupported vocos mode: {mode!r}")

    arch, vocos_cfg = load_vocos_config(vocos_path)
    raw = _load_safetensors(vocos_path)
    cast_fp16 = mode in ("fp16", "q8")

    out: dict[str, np.ndarray] = {}
    for k, v in raw.items():
        if k.startswith("vocos."):
            k = k[len("vocos.") :]
        if k == "window_norm":
            continue
        if k.endswith(".conv.weight") and v.ndim == 3:
            v = v.transpose(0, 2, 1)
        if cast_fp16 and v.dtype == np.float32:
            v = v.astype(np.float16)

        full_key = f"vocos.{k}"
        if mode == "q8" and k.endswith(".weight") and v.ndim == 2:
            _store_quantized_weight(out, full_key.removesuffix(".weight"), v, group_size=group_size, bits=8)
        else:
            out[full_key] = np.ascontiguousarray(v)

    vocos_meta = {
        "arch": arch,
        "config": vocos_cfg,
        "mode": mode,
        "group_size": int(group_size) if mode == "q8" else None,
    }
    return out, vocos_meta


def infer_arch_from_torch_weights(
    raw: dict[str, np.ndarray],
    *,
    frames_per_step: int | None = None,
    rotary_dim_fraction: float | None = None,
    four_norm: bool | None = None,
    prefix_lm: bool | None = None,
    model_config: str | Path | None = None,
) -> dict[str, Any]:
    """Infer bundle `arch` metadata from a PyTorch Pokka checkpoint (and optional YAML config)."""
    if frames_per_step is None:
        ldim = int(raw["flow_lm.bos_emb"].shape[0])
        if ldim % 32 != 0:
            raise ValueError(f"flow_lm.bos_emb dim {ldim} is not divisible by 32")
        frames_per_step = ldim // 32

    d_model = int(raw["flow_lm.out_norm.weight"].shape[0])
    n_bins = int(raw["flow_lm.conditioner.embed.weight"].shape[0]) - 1
    z_dim = (
        int(raw["flow_lm.z_proj.weight"].shape[0])
        if "flow_lm.z_proj.weight" in raw
        else None
    )
    num_layers = len(
        {k.split(".")[3] for k in raw if k.startswith("flow_lm.transformer.layers.")}
    )
    flow_dim = int(raw["flow_lm.flow_net.cond_embed.weight"].shape[0])
    flow_depth = len(
        {k.split(".")[3] for k in raw if k.startswith("flow_lm.flow_net.res_blocks.")}
    )
    dim_ff = int(raw["flow_lm.transformer.layers.0.linear2.weight"].shape[1])
    head_dim = int(raw["flow_lm.transformer.layers.0.self_attn.q_norm.weight"].shape[0])
    num_heads = d_model // head_dim
    in_proj_out = int(raw["flow_lm.transformer.layers.0.self_attn.in_proj.weight"].shape[0])
    num_kv_heads = (in_proj_out - 2 * d_model) // (2 * head_dim)

    detected_four_norm = "flow_lm.transformer.layers.0.norm1_post.weight" in raw
    if model_config is not None:
        import yaml

        ycfg = yaml.safe_load(Path(model_config).read_text(encoding="utf-8"))
        tcfg = ycfg.get("flow_lm", {}).get("transformer", {})
        if rotary_dim_fraction is None:
            rotary_dim_fraction = float(tcfg.get("rotary_dim_fraction", 1.0))
        if four_norm is None:
            four_norm = bool(tcfg.get("four_norm", detected_four_norm))
        if prefix_lm is None:
            prefix_lm = bool(tcfg.get("prefix_lm", False))

    if four_norm is None:
        four_norm = detected_four_norm
    if rotary_dim_fraction is None:
        rotary_dim_fraction = 1.0
    if prefix_lm is None:
        prefix_lm = bool(four_norm)

    return {
        "frames_per_step": int(frames_per_step),
        "d_model": int(d_model),
        "num_layers": int(num_layers),
        "num_heads": int(num_heads),
        "num_kv_heads": int(num_kv_heads),
        "dim_feedforward": int(dim_ff),
        "flow_dim": int(flow_dim),
        "flow_depth": int(flow_depth),
        "z_dim": int(z_dim) if z_dim is not None else None,
        "n_bins": int(n_bins),
        "rotary_dim_fraction": float(rotary_dim_fraction),
        "four_norm": bool(four_norm),
        "prefix_lm": bool(prefix_lm),
    }


def _copy_voices(
    voices_dir: Path,
    dst_voices: Path,
    voices_filter: list[str] | set[str] | None,
) -> None:
    dst_presets = dst_voices / "presets"
    if dst_voices.exists():
        shutil.rmtree(dst_voices)
    dst_presets.mkdir(parents=True, exist_ok=True)
    allowed = set(voices_filter) if voices_filter is not None else None
    reg_src = voices_dir / "voices.json"
    if reg_src.is_file():
        reg = json.loads(reg_src.read_text(encoding="utf-8"))
        kept_entries = []
        for entry in reg.get("voices", []):
            vid = entry["id"]
            if allowed is not None and vid not in allowed:
                continue
            src_st = voices_dir / entry.get("preset_file", f"presets/{vid}.safetensors")
            if src_st.is_file():
                shutil.copy2(src_st, dst_presets / src_st.name)
                e_clean = {k: v for k, v in entry.items() if k != "previews"}
                e_clean["preset_file"] = f"presets/{src_st.name}"
                kept_entries.append(e_clean)
        kept_ids = {e["id"] for e in kept_entries}
        filtered_reg = {
            "version": reg.get("version"),
            "n_presets": len(kept_entries),
            "default_by_lang": {
                k: v for k, v in reg.get("default_by_lang", {}).items() if v in kept_ids
            },
            "default_by_variety": {
                k: v for k, v in reg.get("default_by_variety", {}).items() if v in kept_ids
            },
            "voices": kept_entries,
        }
        (dst_voices / "voices.json").write_text(
            json.dumps(filtered_reg, indent=2, ensure_ascii=False)
        )
    else:
        src_presets = voices_dir / "presets" if (voices_dir / "presets").is_dir() else voices_dir
        for st_f in sorted(src_presets.glob("*.safetensors")):
            if allowed is None or st_f.stem in allowed:
                shutil.copy2(st_f, dst_presets / st_f.name)
    attr_src = voices_dir / "ATTRIBUTION.md"
    if attr_src.is_file():
        shutil.copy2(attr_src, dst_voices / "ATTRIBUTION.md")


def export_bundle(
    out_dir: str | Path,
    *,
    checkpoint: str | Path | None = None,
    from_bundle: str | Path | None = None,
    mode: str = "q4",
    mimi_fp16: bool = True,
    flow_fp16: bool = False,
    flow_mode: str | None = None,
    group_size: int = 64,
    frames_per_step: int | None = None,
    rotary_dim_fraction: float | None = None,
    four_norm: bool | None = None,
    prefix_lm: bool | None = None,
    model_config: str | Path | None = None,
    tokenizer_path: str | Path | None = None,
    default_cfg: float = 1.0,
    vocos_path: str | Path | None = None,
    vocos_mode: str = "q8",
    vocos_group_size: int = 64,
    drop_mimi_decoder: bool = True,
    frontend_pin_path: str | Path | None = None,
    frontend_assets_dir: str | Path | None = None,
    voices_dir: str | Path | None = None,
    voices_filter: list[str] | set[str] | None = None,
    version: str | None = None,
) -> Path:
    """Export a PyTorch Pokka checkpoint (or update an existing bundle) into a self-contained bundle.

    Produces 100% format-compatible `model.safetensors`, `config.json`, tokenizer, frontend assets,
    and voices with zero MLX dependency.

    When `flow_mode` is omitted for checkpoint exports:
      - `flow_fp16=True` exports dense FP16 `flow_net`
      - quantized `mode` (`q8`/`q6`/`q4`) pre-fuses and quantizes `flow_net` to `Q8_64` (-63 MB)
      - `fp32`/`fp16` keeps dense FP32 `flow_net`
    Pass `flow_mode="fp32"` to explicitly keep unfused FP32 `flow_net` in a quantized bundle.
    """
    if (checkpoint is None) == (from_bundle is None):
        raise ValueError("Specify exactly one of `checkpoint` or `from_bundle`.")
    if mode not in ("fp32", "fp16", "q8", "q6", "q4"):
        raise ValueError(f"Unsupported mode: {mode!r}")
    if flow_mode is not None and flow_mode not in ("q8", "fp32", "fp16"):
        raise ValueError(f"Unsupported flow_mode: {flow_mode!r}")

    out = Path(out_dir)
    out.mkdir(parents=True, exist_ok=True)

    weights: dict[str, np.ndarray] = {}
    vocos_meta: dict[str, Any] | None = None
    eff_flow_quant: dict[str, Any] | None = None

    if from_bundle is not None:
        src = Path(from_bundle)
        src_cfg = json.loads((src / "config.json").read_text(encoding="utf-8"))
        arch = dict(src_cfg["arch"])
        if rotary_dim_fraction is not None:
            arch["rotary_dim_fraction"] = float(rotary_dim_fraction)
        if four_norm is not None:
            arch["four_norm"] = bool(four_norm)
        if prefix_lm is not None:
            arch["prefix_lm"] = bool(prefix_lm)

        src_weights = _load_safetensors(src / "model.safetensors")
        for k, v in src_weights.items():
            if vocos_path is not None and k.startswith("vocos."):
                continue
            if drop_mimi_decoder and k.startswith(_MIMI_DECODER_PREFIXES):
                continue
            if flow_mode is not None and k.startswith("flow_lm.flow_net."):
                continue
            weights[k] = np.ascontiguousarray(v)

        if flow_mode == "q8":
            weights.update(
                quantize_flow_net_q8(
                    src_weights,
                    flow_depth=int(arch["flow_depth"]),
                    group_size=group_size,
                )
            )
            eff_flow_fp16 = False
            eff_flow_quant = {"bits": 8, "group_size": int(group_size), "fused_adaln": True}
        elif flow_mode in ("fp32", "fp16"):
            if "flow_lm.flow_net.fused_adaln.weight" in src_weights:
                raise ValueError(
                    "Cannot convert pre-fused Q8 flow_net back to dense FP32/FP16 from a bundle; "
                    "re-export from the PyTorch checkpoint."
                )
            for k, v in src_weights.items():
                if not k.startswith("flow_lm.flow_net."):
                    continue
                arr = v.astype(np.float16) if (flow_mode == "fp16" and v.dtype == np.float32) else v
                weights[k] = np.ascontiguousarray(arr)
            eff_flow_fp16 = flow_mode == "fp16"
            eff_flow_quant = None
        else:
            eff_flow_fp16 = bool(src_cfg.get("flow_fp16", flow_fp16))
            eff_flow_quant = (
                dict(src_cfg["flow_quantization"])
                if src_cfg.get("flow_quantization") is not None
                else None
            )

        if vocos_path is None:
            vocos_meta = dict(src_cfg["vocos"]) if src_cfg.get("vocos") is not None else None
        else:
            vocos_weights, vocos_meta = convert_torch_vocos_weights(
                vocos_path, mode=vocos_mode, group_size=vocos_group_size
            )
            weights.update(vocos_weights)

        eff_mode = src_cfg.get("quantization_mode", mode)
        eff_quant = src_cfg.get("quantization")
        eff_compute_dtype = src_cfg.get(
            "compute_dtype",
            "float16" if eff_mode in ("fp16", "q8", "q6", "q4") else "float32",
        )
        eff_mimi_fp16 = bool(src_cfg.get("mimi_fp16", mimi_fp16))
        eff_mimi_enc_only = bool(src_cfg.get("mimi_encoder_only", False)) or bool(drop_mimi_decoder)
        if eff_mimi_enc_only and vocos_meta is None:
            raise ValueError("Cannot drop Mimi decoder without an attached Vocos vocoder.")
    else:
        assert checkpoint is not None
        raw = _load_safetensors(checkpoint)
        arch = infer_arch_from_torch_weights(
            raw,
            frames_per_step=frames_per_step,
            rotary_dim_fraction=rotary_dim_fraction,
            four_norm=four_norm,
            prefix_lm=prefix_lm,
            model_config=model_config,
        )

        if vocos_path is not None:
            vocos_weights, vocos_meta = convert_torch_vocos_weights(
                vocos_path, mode=vocos_mode, group_size=vocos_group_size
            )
            weights.update(vocos_weights)
        elif drop_mimi_decoder:
            raise ValueError("Cannot drop Mimi decoder without an attached Vocos vocoder.")

        cast_lm_fp16 = mode in ("fp16", "q8", "q6", "q4")
        bits = _MODE_BITS.get(mode)
        if flow_mode is not None:
            eff_flow_mode = flow_mode
        elif flow_fp16:
            eff_flow_mode = "fp16"
        elif mode in _MODE_BITS:
            eff_flow_mode = "q8"
        else:
            eff_flow_mode = "fp32"

        if eff_flow_mode == "q8":
            weights.update(
                quantize_flow_net_q8(
                    raw,
                    flow_depth=int(arch["flow_depth"]),
                    group_size=group_size,
                )
            )
            eff_flow_fp16 = False
            eff_flow_quant = {"bits": 8, "group_size": int(group_size), "fused_adaln": True}
        else:
            eff_flow_fp16 = eff_flow_mode == "fp16"
            eff_flow_quant = None

        for k, v in raw.items():
            if not k.startswith("flow_lm."):
                continue
            arr = v
            if k.startswith("flow_lm.flow_net."):
                if eff_flow_mode == "q8":
                    continue
                if eff_flow_fp16 and arr.dtype == np.float32:
                    arr = arr.astype(np.float16)
                weights[k] = np.ascontiguousarray(arr)
                continue

            if cast_lm_fp16 and (
                k in _FLOW_LM_FP16_EXACT or k.startswith(_FLOW_LM_FP16_PREFIXES)
            ):
                if arr.dtype == np.float32:
                    arr = arr.astype(np.float16)

            if (
                bits is not None
                and k.startswith("flow_lm.transformer.")
                and k.endswith(".weight")
                and arr.ndim == 2
            ):
                _store_quantized_weight(weights, k.removesuffix(".weight"), arr, group_size=group_size, bits=bits)
            else:
                weights[k] = np.ascontiguousarray(arr)

        mimi_mapped = map_torch_mimi_weights(raw, drop_decoder=drop_mimi_decoder)
        for k, v in mimi_mapped.items():
            if mimi_fp16 and v.dtype == np.float32:
                v = v.astype(np.float16)
            weights[k] = np.ascontiguousarray(v)

        eff_mode = mode
        eff_quant = (
            {
                "scope": "flow_lm.transformer",
                "bits": _MODE_BITS[mode],
                "group_size": int(group_size),
            }
            if mode in _MODE_BITS
            else None
        )
        eff_compute_dtype = "float16" if cast_lm_fp16 else "float32"
        eff_mimi_fp16 = bool(mimi_fp16)
        eff_mimi_enc_only = bool(drop_mimi_decoder)

    save_safetensors_np(weights, str(out / "model.safetensors"))

    tok_name = (
        Path(tokenizer_path).name
        if tokenizer_path is not None
        else ("tokenizer-v5.json" if arch.get("n_bins", 12000) == 12160 else "tokenizer-12k.json")
    )
    if tokenizer_path is not None and Path(tokenizer_path).exists():
        shutil.copy2(tokenizer_path, out / tok_name)

    frontend_pin_file = None
    if frontend_pin_path is not None and Path(frontend_pin_path).exists():
        frontend_pin_file = Path(frontend_pin_path).name
        shutil.copy2(frontend_pin_path, out / frontend_pin_file)

    assets_dirname = None
    if frontend_assets_dir is not None and Path(frontend_assets_dir).is_dir():
        assets_dirname = "assets"
        dst_assets = out / assets_dirname
        dst_assets.mkdir(parents=True, exist_ok=True)
        for src_asset in sorted(Path(frontend_assets_dir).iterdir()):
            if src_asset.is_file():
                shutil.copy2(src_asset, dst_assets / src_asset.name)

    voices_dirname = None
    if voices_dir is not None and Path(voices_dir).is_dir():
        voices_dirname = "voices"
        _copy_voices(Path(voices_dir), out / voices_dirname, voices_filter)

    cfg = {
        "model_type": "pokka",
        "version": version,
        "arch": arch,
        "quantization_mode": eff_mode,
        "mimi_fp16": eff_mimi_fp16,
        "flow_fp16": eff_flow_fp16,
        "mimi_encoder_only": eff_mimi_enc_only,
        "vocos": vocos_meta,
        "quantization": eff_quant,
        "compute_dtype": eff_compute_dtype,
        "defaults": {
            "cfg_coef": float(default_cfg),
            "temp": 0.3,
            "eos_threshold": -4.0,
            "steps_after_eos": 2,
            "min_steps_before_eos": 6,
            "lsd_decode_steps": 1,
            "mimi_chunk_frames": 4 if arch["frames_per_step"] == 1 else 1,
            "sample_rate": 24000,
        },
        "tokenizer_file": tok_name,
        "frontend_pin_file": frontend_pin_file,
    }
    if eff_flow_quant is not None:
        cfg["flow_quantization"] = eff_flow_quant
    if assets_dirname is not None:
        cfg["frontend_assets_dir"] = assets_dirname
    if voices_dirname is not None:
        cfg["voices_dir"] = voices_dirname
    (out / "config.json").write_text(json.dumps(cfg, indent=2))
    return out
