"""Pokka v4 (28-layer GQA/SwiGLU/QK-Norm/Gated-Attn/Value-Residual FlowLM + Mimi) in MLX.

Supports fp32, fp16, q8 (8-bit transformer), and q4 (4-bit transformer) quantization
with compiled batched-CFG streaming generation on Apple Silicon.
"""

from __future__ import annotations

import json
import math
import re
import shutil
import sys
from dataclasses import dataclass
from functools import partial
from pathlib import Path
from typing import Any, Iterator

import mlx.core as mx
import mlx.nn as nn
import numpy as np
from mlx.utils import tree_flatten, tree_unflatten

# Ensure bundled mlx-audio codec/MLP helpers are importable
_MLX_AUDIO_ROOT = Path(__file__).resolve().parent.parent / "external" / "mlx-audio"
if _MLX_AUDIO_ROOT.exists() and str(_MLX_AUDIO_ROOT) not in sys.path:
    sys.path.insert(0, str(_MLX_AUDIO_ROOT))

from mlx_audio.codec.models.mimi.modules.conv import ConvTranspose1d, StreamableConv1d  # noqa: E402
from mlx_audio.tts.models.pocket_tts.config import (  # noqa: E402
    MimiConfig,
    MimiTransformerConfig,
    QuantizerConfig,
    SEANetConfig,
)
from mlx_audio.tts.models.pocket_tts.flow_lm import lsd_decode  # noqa: E402
from mlx_audio.tts.models.pocket_tts.mimi import (  # noqa: E402
    MimiAdapter,
    _reset_kv_cache,
    pad_for_conv1d,
)
from mlx_audio.tts.models.pocket_tts.mlp import SimpleMLPAdaLN  # noqa: E402


class RMSNorm(nn.Module):
    def __init__(self, dim: int, eps: float = 1e-6):
        super().__init__()
        self.eps = eps
        self.weight = mx.ones((dim,), dtype=mx.float32)

    def _w(self, dtype: mx.Dtype) -> mx.array:
        w = self.weight
        if w.dtype == dtype:
            return w
        cached = self.__dict__.get("_w_cache")
        if cached is not None and cached[0] is w and cached[1] == dtype:
            return cached[2]
        wc = w.astype(dtype)
        mx.eval(wc)
        self.__dict__["_w_cache"] = (w, dtype, wc)
        return wc

    def __call__(self, x: mx.array) -> mx.array:
        return mx.fast.rms_norm(x, self._w(x.dtype), self.eps)


def _apply_rope_per_row(x: mx.array, cos: mx.array, sin: mx.array) -> mx.array:
    """Apply traditional (interleaved-pair) full or partial RoPE with per-row cos/sin [B, 1, T, R/2]."""
    b, h, t, d = x.shape
    rope_dims = cos.shape[-1] * 2
    if rope_dims < d:
        xr = x[..., :rope_dims].reshape(b, h, t, rope_dims // 2, 2)
        y0 = xr[..., 0] * cos - xr[..., 1] * sin
        y1 = xr[..., 0] * sin + xr[..., 1] * cos
        y_rot = mx.stack([y0, y1], axis=-1).reshape(b, h, t, rope_dims)
        return mx.concatenate([y_rot, x[..., rope_dims:]], axis=-1)
    xr = x.reshape(b, h, t, d // 2, 2)
    x0 = xr[..., 0]
    x1 = xr[..., 1]
    y0 = x0 * cos - x1 * sin
    y1 = x0 * sin + x1 * cos
    return mx.stack([y0, y1], axis=-1).reshape(b, h, t, d)


class V4Attention(nn.Module):
    def __init__(
        self,
        embed_dim: int = 1024,
        num_heads: int = 16,
        num_kv_heads: int = 4,
        max_period: float = 10000.0,
        qk_norm: bool = True,
        gated_attn: bool = True,
        has_v_residual: bool = False,
        return_v: bool = False,
        rotary_dim_fraction: float = 1.0,
    ):
        super().__init__()
        self.embed_dim = embed_dim
        self.num_heads = num_heads
        self.num_kv_heads = num_kv_heads
        self.head_dim = embed_dim // num_heads
        self.scale = self.head_dim**-0.5
        self.max_period = float(max_period)
        self.gated_attn = gated_attn
        self.return_v = return_v
        self.rotary_dim_fraction = float(rotary_dim_fraction)
        self.rope_dims = (
            self.head_dim
            if self.rotary_dim_fraction == 1.0
            else int(round(self.head_dim * self.rotary_dim_fraction))
        )
        assert 0 < self.rope_dims <= self.head_dim and self.rope_dims % 2 == 0, (
            f"rope_dims={self.rope_dims} must be even and in (0, {self.head_dim}]"
        )

        kv_dim = self.head_dim * num_kv_heads
        in_proj_out = (2 * embed_dim if gated_attn else embed_dim) + 2 * kv_dim
        self.in_proj = nn.Linear(embed_dim, in_proj_out, bias=False)
        self.out_proj = nn.Linear(embed_dim, embed_dim, bias=False)

        self.q_norm = RMSNorm(self.head_dim, eps=1e-6) if qk_norm else None
        self.k_norm = RMSNorm(self.head_dim, eps=1e-6) if qk_norm else None
        self.v_res_logit = (
            mx.full((1, 1, num_kv_heads, 1), -1.1, dtype=mx.float32)
            if has_v_residual
            else None
        )

    def __call__(
        self,
        query: mx.array,
        k_cache: mx.array,
        v_cache: mx.array,
        offset: int,
        mask: mx.array | str | None,
        v0: mx.array | None = None,
    ) -> tuple[mx.array, mx.array, mx.array, mx.array | None]:
        b, t, _ = query.shape
        d = self.head_dim
        projected = self.in_proj(query)

        if self.gated_attn:
            q = projected[..., : self.embed_dim].reshape(b, t, self.num_heads, d)
            gate = projected[..., self.embed_dim : 2 * self.embed_dim]
            kv = projected[..., 2 * self.embed_dim :].reshape(b, t, 2, self.num_kv_heads, d)
        else:
            q = projected[..., : self.embed_dim].reshape(b, t, self.num_heads, d)
            gate = None
            kv = projected[..., self.embed_dim :].reshape(b, t, 2, self.num_kv_heads, d)

        k = kv[:, :, 0]
        v = kv[:, :, 1]
        v_raw = v

        if self.v_res_logit is not None:
            lam = mx.sigmoid(self.v_res_logit).astype(v.dtype)
            v = (1.0 - lam) * v + lam * v0.astype(v.dtype)

        if self.q_norm is not None:
            q = self.q_norm(q)
            k = self.k_norm(k)

        # Transpose to [B, H, T, D] for fused RoPE + SDPA
        q = q.transpose(0, 2, 1, 3)
        k = k.transpose(0, 2, 1, 3)
        v = v.transpose(0, 2, 1, 3)

        q = mx.fast.rope(
            q, dims=self.rope_dims, traditional=True, base=self.max_period, scale=1.0, offset=offset
        )
        k = mx.fast.rope(
            k, dims=self.rope_dims, traditional=True, base=self.max_period, scale=1.0, offset=offset
        )

        # Update pre-allocated KV cache in-place slice
        end = offset + t
        k_cache[:, :, offset:end, :] = k
        v_cache[:, :, offset:end, :] = v

        k_full = k_cache[:, :, :end, :]
        v_full = v_cache[:, :, :end, :]

        out = mx.fast.scaled_dot_product_attention(
            q, k_full, v_full, scale=self.scale, mask=mask
        )
        out = out.transpose(0, 2, 1, 3).reshape(b, t, self.embed_dim)
        if gate is not None:
            out = out * mx.sigmoid(gate)
        out = self.out_proj(out)
        return out, k_cache, v_cache, (v_raw if self.return_v else None)

    def step_batched(
        self,
        query: mx.array,
        k_cache: mx.array,
        v_cache: mx.array,
        slot: mx.array,
        cos: mx.array,
        sin: mx.array,
        mask: mx.array,
        v0: mx.array | None = None,
    ) -> tuple[mx.array, mx.array, mx.array, mx.array | None]:
        """Single-token compiled step for B=2 [cond, uncond] with per-row RoPE and fixed-len KV cache."""
        b, t, _ = query.shape
        d = self.head_dim
        projected = self.in_proj(query)

        if self.gated_attn:
            q = projected[..., : self.embed_dim].reshape(b, t, self.num_heads, d)
            gate = projected[..., self.embed_dim : 2 * self.embed_dim]
            kv = projected[..., 2 * self.embed_dim :].reshape(b, t, 2, self.num_kv_heads, d)
        else:
            q = projected[..., : self.embed_dim].reshape(b, t, self.num_heads, d)
            gate = None
            kv = projected[..., self.embed_dim :].reshape(b, t, 2, self.num_kv_heads, d)

        k = kv[:, :, 0]
        v = kv[:, :, 1]
        v_raw = v

        if self.v_res_logit is not None:
            lam = self._v_res_lam(v.dtype)
            v = (1.0 - lam) * v + lam * v0.astype(v.dtype)

        if self.q_norm is not None:
            q = self.q_norm(q)
            k = self.k_norm(k)

        q = _apply_rope_per_row(q.transpose(0, 2, 1, 3), cos, sin)
        k = _apply_rope_per_row(k.transpose(0, 2, 1, 3), cos, sin)
        v = v.transpose(0, 2, 1, 3)

        k_cache = mx.slice_update(k_cache, k, start_indices=slot, axes=[2])
        v_cache = mx.slice_update(v_cache, v, start_indices=slot, axes=[2])

        out = mx.fast.scaled_dot_product_attention(
            q, k_cache, v_cache, scale=self.scale, mask=mask
        )
        out = out.transpose(0, 2, 1, 3).reshape(b, t, self.embed_dim)
        if gate is not None:
            out = out * mx.sigmoid(gate)
        out = self.out_proj(out)
        return out, k_cache, v_cache, (v_raw if self.return_v else None)

    def _v_res_lam(self, dtype: mx.Dtype) -> mx.array:
        logit = self.v_res_logit
        cached = self.__dict__.get("_lam_cache")
        if cached is not None and cached[0] is logit and cached[1] == dtype:
            return cached[2]
        lam = mx.sigmoid(logit).astype(dtype)
        mx.eval(lam)
        self.__dict__["_lam_cache"] = (logit, dtype, lam)
        return lam

    def step_b1(
        self,
        query: mx.array,
        k_cache: mx.array,
        v_cache: mx.array,
        slot: mx.array,
        mask: mx.array,
        v0: mx.array | None = None,
    ) -> tuple[mx.array, mx.array, mx.array, mx.array | None]:
        """Single-token compiled B=1 step using fused `mx.fast.rope` and cached norm/residual tensors."""
        b, t, _ = query.shape
        d = self.head_dim
        projected = self.in_proj(query)

        if self.gated_attn:
            q = projected[..., : self.embed_dim].reshape(b, t, self.num_heads, d)
            gate = projected[..., self.embed_dim : 2 * self.embed_dim]
            kv = projected[..., 2 * self.embed_dim :].reshape(b, t, 2, self.num_kv_heads, d)
        else:
            q = projected[..., : self.embed_dim].reshape(b, t, self.num_heads, d)
            gate = None
            kv = projected[..., self.embed_dim :].reshape(b, t, 2, self.num_kv_heads, d)

        k = kv[:, :, 0]
        v = kv[:, :, 1]
        v_raw = v

        if self.v_res_logit is not None:
            lam = self._v_res_lam(v.dtype)
            v = (1.0 - lam) * v + lam * v0

        if self.q_norm is not None:
            q = self.q_norm(q)
            k = self.k_norm(k)

        q = mx.fast.rope(
            q.transpose(0, 2, 1, 3),
            dims=self.rope_dims,
            traditional=True,
            base=self.max_period,
            scale=1.0,
            offset=slot,
        )
        k = mx.fast.rope(
            k.transpose(0, 2, 1, 3),
            dims=self.rope_dims,
            traditional=True,
            base=self.max_period,
            scale=1.0,
            offset=slot,
        )
        v = v.transpose(0, 2, 1, 3)

        k_cache = mx.slice_update(k_cache, k, start_indices=slot, axes=[2])
        v_cache = mx.slice_update(v_cache, v, start_indices=slot, axes=[2])

        out = mx.fast.scaled_dot_product_attention(
            q, k_cache, v_cache, scale=self.scale, mask=mask
        )
        out = out.transpose(0, 2, 1, 3).reshape(b, t, self.embed_dim)
        if gate is not None:
            out = out * mx.sigmoid(gate)
        out = self.out_proj(out)
        return out, k_cache, v_cache, (v_raw if self.return_v else None)


class V4TransformerLayer(nn.Module):
    def __init__(
        self,
        d_model: int = 1024,
        num_heads: int = 16,
        num_kv_heads: int = 4,
        dim_feedforward: int = 3072,
        max_period: float = 10000.0,
        qk_norm: bool = True,
        gated_attn: bool = True,
        has_v_residual: bool = False,
        return_v: bool = False,
        rotary_dim_fraction: float = 1.0,
        four_norm: bool = False,
    ):
        super().__init__()
        self.four_norm = four_norm
        self.norm1 = RMSNorm(d_model, eps=1e-6)
        self.norm1_post = RMSNorm(d_model, eps=1e-6) if four_norm else None
        self.self_attn = V4Attention(
            embed_dim=d_model,
            num_heads=num_heads,
            num_kv_heads=num_kv_heads,
            max_period=max_period,
            qk_norm=qk_norm,
            gated_attn=gated_attn,
            has_v_residual=has_v_residual,
            return_v=return_v,
            rotary_dim_fraction=rotary_dim_fraction,
        )
        self.norm2 = RMSNorm(d_model, eps=1e-6)
        self.norm2_post = RMSNorm(d_model, eps=1e-6) if four_norm else None
        self.linear1 = nn.Linear(d_model, 2 * dim_feedforward, bias=False)
        self.linear2 = nn.Linear(dim_feedforward, d_model, bias=False)

    def __call__(
        self,
        x: mx.array,
        k_cache: mx.array,
        v_cache: mx.array,
        offset: int,
        mask: mx.array | str | None,
        v0: mx.array | None = None,
    ) -> tuple[mx.array, mx.array, mx.array, mx.array | None]:
        attn_out, k_cache, v_cache, v_raw = self.self_attn(
            self.norm1(x), k_cache, v_cache, offset, mask, v0=v0
        )
        if self.norm1_post is not None:
            attn_out = self.norm1_post(attn_out)
        x = x + attn_out
        gate, up = mx.split(self.linear1(self.norm2(x)), 2, axis=-1)
        ffn_out = self.linear2(nn.silu(gate) * up)
        if self.norm2_post is not None:
            ffn_out = self.norm2_post(ffn_out)
        x = x + ffn_out
        return x, k_cache, v_cache, v_raw

    def step_batched(
        self,
        x: mx.array,
        k_cache: mx.array,
        v_cache: mx.array,
        slot: mx.array,
        cos: mx.array,
        sin: mx.array,
        mask: mx.array,
        v0: mx.array | None = None,
    ) -> tuple[mx.array, mx.array, mx.array, mx.array | None]:
        attn_out, k_cache, v_cache, v_raw = self.self_attn.step_batched(
            self.norm1(x), k_cache, v_cache, slot, cos, sin, mask, v0=v0
        )
        if self.norm1_post is not None:
            attn_out = self.norm1_post(attn_out)
        x = x + attn_out
        gate, up = mx.split(self.linear1(self.norm2(x)), 2, axis=-1)
        ffn_out = self.linear2(nn.silu(gate) * up)
        if self.norm2_post is not None:
            ffn_out = self.norm2_post(ffn_out)
        x = x + ffn_out
        return x, k_cache, v_cache, v_raw

    def step_b1(
        self,
        x: mx.array,
        k_cache: mx.array,
        v_cache: mx.array,
        slot: mx.array,
        mask: mx.array,
        v0: mx.array | None = None,
    ) -> tuple[mx.array, mx.array, mx.array, mx.array | None]:
        attn_out, k_cache, v_cache, v_raw = self.self_attn.step_b1(
            self.norm1(x), k_cache, v_cache, slot, mask, v0=v0
        )
        if self.norm1_post is not None:
            attn_out = self.norm1_post(attn_out)
        x = x + attn_out
        gate, up = mx.split(self.linear1(self.norm2(x)), 2, axis=-1)
        ffn_out = self.linear2(nn.silu(gate) * up)
        if self.norm2_post is not None:
            ffn_out = self.norm2_post(ffn_out)
        x = x + ffn_out
        return x, k_cache, v_cache, v_raw


class V4Transformer(nn.Module):
    def __init__(
        self,
        d_model: int = 1024,
        num_heads: int = 16,
        num_kv_heads: int = 4,
        num_layers: int = 28,
        dim_feedforward: int = 3072,
        max_period: float = 10000.0,
        qk_norm: bool = True,
        gated_attn: bool = True,
        value_residual: bool = True,
        rotary_dim_fraction: float = 1.0,
        four_norm: bool = False,
    ):
        super().__init__()
        self.d_model = d_model
        self.num_heads = num_heads
        self.num_kv_heads = num_kv_heads
        self.num_layers = num_layers
        self.head_dim = d_model // num_heads
        self.value_residual = value_residual
        self.rotary_dim_fraction = float(rotary_dim_fraction)
        self.four_norm = four_norm
        self.layers = [
            V4TransformerLayer(
                d_model=d_model,
                num_heads=num_heads,
                num_kv_heads=num_kv_heads,
                dim_feedforward=dim_feedforward,
                max_period=max_period,
                qk_norm=qk_norm,
                gated_attn=gated_attn,
                has_v_residual=value_residual and i > 0,
                return_v=value_residual and i == 0,
                rotary_dim_fraction=rotary_dim_fraction,
                four_norm=four_norm,
            )
            for i in range(num_layers)
        ]
        self.rope_dims = self.layers[0].self_attn.rope_dims

    def init_cache(
        self, batch_size: int, max_seq_len: int, dtype: mx.Dtype = mx.float32
    ) -> tuple[list[mx.array], list[mx.array]]:
        shape = (batch_size, self.num_kv_heads, max_seq_len, self.head_dim)
        k_caches = [mx.zeros(shape, dtype=dtype) for _ in range(self.num_layers)]
        v_caches = [mx.zeros(shape, dtype=dtype) for _ in range(self.num_layers)]
        return k_caches, v_caches

    def __call__(
        self,
        x: mx.array,
        k_caches: list[mx.array],
        v_caches: list[mx.array],
        offset: int,
        mask: mx.array | str | None,
    ) -> tuple[mx.array, list[mx.array], list[mx.array]]:
        new_k = []
        new_v = []
        v0 = None
        for i, layer in enumerate(self.layers):
            x, kc, vc, v_raw = layer(
                x, k_caches[i], v_caches[i], offset, mask, v0=v0
            )
            if i == 0:
                v0 = v_raw
            new_k.append(kc)
            new_v.append(vc)
        return x, new_k, new_v

    def step_batched(
        self,
        x: mx.array,
        k_caches: list[mx.array],
        v_caches: list[mx.array],
        slot: mx.array,
        cos: mx.array,
        sin: mx.array,
        mask: mx.array,
    ) -> tuple[mx.array, list[mx.array], list[mx.array]]:
        new_k = []
        new_v = []
        v0 = None
        for i, layer in enumerate(self.layers):
            x, kc, vc, v_raw = layer.step_batched(
                x, k_caches[i], v_caches[i], slot, cos, sin, mask, v0=v0
            )
            if i == 0:
                v0 = v_raw
            new_k.append(kc)
            new_v.append(vc)
        return x, new_k, new_v

    def step_b1(
        self,
        x: mx.array,
        k_caches: list[mx.array],
        v_caches: list[mx.array],
        slot: mx.array,
        mask: mx.array,
    ) -> tuple[mx.array, list[mx.array], list[mx.array]]:
        new_k = []
        new_v = []
        v0 = None
        for i, layer in enumerate(self.layers):
            x, kc, vc, v_raw = layer.step_b1(
                x, k_caches[i], v_caches[i], slot, mask, v0=v0
            )
            if i == 0:
                v0 = v_raw
            new_k.append(kc)
            new_v.append(vc)
        return x, new_k, new_v


class V4Conditioner(nn.Module):
    def __init__(self, n_bins: int = 12000, dim: int = 1024):
        super().__init__()
        self.embed = nn.Embedding(n_bins + 1, dim)

    def __call__(self, token_ids: mx.array) -> mx.array:
        return self.embed(token_ids)


class V4FlowLM(nn.Module):
    def __init__(
        self,
        d_model: int = 1024,
        ldim: int = 32,
        n_bins: int = 12000,
        num_layers: int = 28,
        num_heads: int = 16,
        num_kv_heads: int = 4,
        dim_feedforward: int = 3072,
        flow_dim: int = 768,
        flow_depth: int = 6,
        rotary_dim_fraction: float = 1.0,
        four_norm: bool = False,
    ):
        super().__init__()
        self.dim = d_model
        self.ldim = ldim
        self.conditioner = V4Conditioner(n_bins=n_bins, dim=d_model)
        self.flow_net = SimpleMLPAdaLN(
            in_channels=ldim,
            model_channels=flow_dim,
            out_channels=ldim,
            cond_channels=d_model,
            num_res_blocks=flow_depth,
            num_time_conds=2,
            time_rms_norm="rms_var",
        )
        self.transformer = V4Transformer(
            d_model=d_model,
            num_heads=num_heads,
            num_kv_heads=num_kv_heads,
            num_layers=num_layers,
            dim_feedforward=dim_feedforward,
            rotary_dim_fraction=rotary_dim_fraction,
            four_norm=four_norm,
        )
        self.input_linear = nn.Linear(ldim, d_model, bias=False)
        self.out_norm = RMSNorm(d_model, eps=1e-6)
        self.out_eos = nn.Linear(d_model, 1, bias=True)
        self.bos_before_voice = mx.zeros((1, 1, d_model), dtype=mx.float32)
        self.bos_emb = mx.zeros((ldim,), dtype=mx.float32)
        self.emb_mean = mx.zeros((ldim,), dtype=mx.float32)
        self.emb_std = mx.ones((ldim,), dtype=mx.float32)
        self.speaker_proj_weight = mx.zeros((d_model, ldim), dtype=mx.float32)


class ConvDownsample1dV2(nn.Module):
    """Mimi v2 ConvDownsample1d supporting out_channels != in_channels (512 -> 32)."""

    def __init__(self, stride: int, in_dim: int, out_dim: int, causal: bool = True):
        super().__init__()
        self.conv = StreamableConv1d(
            in_channels=in_dim,
            out_channels=out_dim,
            ksize=2 * stride,
            stride=stride,
            dilation=1,
            groups=1,
            bias=False,
            causal=causal,
            pad_mode="edge",
        )

    def reset_state(self):
        self.conv.reset_state()

    def __call__(self, xs: mx.array) -> mx.array:
        return self.conv(xs)


class MimiEncoderOnlyMLX(nn.Module):
    """Encoder-only Mimi wrapper dropping decoder/upsample/quantizer (~41 MB fp32 / ~20.6 MB fp16)."""

    def __init__(self, mimi: MimiAdapter):
        super().__init__()
        self.encoder = mimi.encoder
        self.encoder_transformer = mimi.encoder_transformer
        self.downsample = mimi.downsample
        self.encoder_cache = mimi.encoder_cache
        self.frame_rate = mimi.frame_rate
        self.encoder_frame_rate = mimi.encoder_frame_rate
        self.sample_rate = mimi.sample_rate
        self.channels = mimi.channels

    @property
    def frame_size(self) -> int:
        return int(self.sample_rate / self.frame_rate)

    def reset_state(self):
        self.encoder.reset_state()
        if self.downsample is not None:
            self.downsample.reset_state()
        for cache in self.encoder_cache:
            _reset_kv_cache(cache)

    def encode_to_latent(self, x: mx.array) -> mx.array:
        if x.ndim != 3:
            raise ValueError("MimiEncoderOnlyMLX.encode_to_latent expects audio of shape [B, C, T].")
        self.reset_state()
        x = pad_for_conv1d(x, self.frame_size, self.frame_size)
        emb = self.encoder(x)
        emb = self.encoder_transformer(emb, cache=self.encoder_cache)[0]
        return self.downsample(emb) if self.downsample is not None else emb


def build_v4_mimi(*, encoder_only: bool = False) -> MimiAdapter | MimiEncoderOnlyMLX:
    """Build MLX Mimi matching rc/multilingual_v4/model.yaml (with 512->32 downsample)."""
    cfg = MimiConfig(
        dtype="float32",
        sample_rate=24000,
        channels=1,
        frame_rate=12.5,
        seanet=SEANetConfig(
            dimension=512,
            channels=1,
            n_filters=64,
            n_residual_layers=1,
            ratios=[6, 5, 4],
            kernel_size=7,
            residual_kernel_size=3,
            last_kernel_size=3,
            dilation_base=2,
            pad_mode="constant",
            compress=2,
        ),
        transformer=MimiTransformerConfig(
            d_model=512,
            num_heads=8,
            num_layers=2,
            layer_scale=0.01,
            context=250,
            dim_feedforward=2048,
            input_dimension=512,
            output_dimensions=(512,),
        ),
        quantizer=QuantizerConfig(
            dimension=32,
            output_dimension=512,
        ),
        encoder_enabled=True,
        gelu="erf",
    )
    mimi = MimiAdapter.from_config(cfg)
    stride = int(mimi.encoder_frame_rate / mimi.frame_rate)  # 16
    mimi.downsample = ConvDownsample1dV2(stride=stride, in_dim=512, out_dim=32, causal=True)
    if encoder_only:
        return MimiEncoderOnlyMLX(mimi)
    return mimi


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


def map_torch_v4_weights(
    weights: dict[str, mx.array], target_keys: set[str] | None = None
) -> dict[str, mx.array]:
    """Convert exported PyTorch Pokka v4 model.safetensors keys & conv layouts to MLX."""
    seanet_map = {}
    seanet_map.update(_seanet_name_map("mimi.encoder", [6, 5, 4], 1, encoder=True))
    seanet_map.update(_seanet_name_map("mimi.decoder", [6, 5, 4], 1, encoder=False))
    seanet_items = sorted(seanet_map.items(), key=lambda item: -len(item[0]))

    mapped: dict[str, mx.array] = {}
    for k, v in weights.items():
        nk = k
        if nk.startswith("mimi."):
            for src, dst in seanet_items:
                if nk.startswith(src + "."):
                    nk = dst + nk[len(src) :]
                    break
            nk = re.sub(
                r"(\.(?:encoder|decoder)_transformer\.transformer\.layers\.\d+)\.(linear[12])\.",
                r"\1.gating.\2.",
                nk,
            )
            if target_keys is None or nk not in target_keys:
                nk = re.sub(r"\.(conv|convtr)\.(weight|bias)$", r".\1.\1.\2", nk)
            # Conv layouts: PyTorch [out, in/g, k] -> MLX [out, k, in/g]
            # ConvTranspose layouts: PyTorch [in, out/g, k] -> MLX [out, k, in/g] (or [out, k, 1] for depthwise upsample)
            if v.ndim == 3 and nk.endswith(".weight"):
                if ".convtr." in nk:
                    v = v.transpose(0, 2, 1) if nk.startswith("mimi.upsample.") else v.transpose(1, 2, 0)
                else:
                    v = v.transpose(0, 2, 1)
        mapped[nk] = v
    return mapped


@dataclass
class QuantSpec:
    mode: str = "fp32"  # fp32 | fp16 | q8 | q4
    bits: int | None = None
    group_size: int = 64
    compute_dtype: str = "float32"


class PokkaV4MLX(nn.Module):
    def __init__(
        self,
        compute_dtype: mx.Dtype = mx.float32,
        *,
        n_bins: int = 12000,
        rotary_dim_fraction: float = 1.0,
        four_norm: bool = False,
        prefix_lm: bool = False,
    ):
        super().__init__()
        self.prefix_lm = prefix_lm
        self.flow_lm = V4FlowLM(
            n_bins=n_bins,
            rotary_dim_fraction=rotary_dim_fraction,
            four_norm=four_norm,
        )
        self.mimi = build_v4_mimi()
        self.compute_dtype = compute_dtype
        self._compiled_batched_steps: dict[int, Any] = {}
        rd = self.flow_lm.transformer.rope_dims
        self._inv_freq = 1.0 / (10000.0 ** (mx.arange(0, rd, 2, dtype=mx.float32) / rd))

    def encode_voice(self, wav_24k: np.ndarray, max_seconds: float = 5.0) -> mx.array:
        """Encode 24kHz mono float32 audio (cropped to max_seconds) to [T_ref, 32] voice latents."""
        wav = np.asarray(wav_24k, dtype=np.float32)
        if wav.ndim > 1:
            wav = wav.mean(axis=-1)
        if max_seconds is not None:
            wav = wav[: round(max_seconds * 24000)]
        x = mx.array(wav)[None, None, :]  # [1, 1, T]
        lat = self.mimi.encode_to_latent(x)  # [1, 32, T_ref]
        lat = lat[0].transpose(1, 0)  # [T_ref, 32]
        mx.eval(lat)
        return lat

    def _get_compiled_batched_step(self, lsd_decode_steps: int):
        fn = self._compiled_batched_steps.get(lsd_decode_steps)
        if fn is not None:
            return fn

        fl = self.flow_lm
        cdtype = self.compute_dtype
        inv_freq = self._inv_freq

        @mx.compile
        def step_fn(prev, k_caches, v_caches, slot, pad_u, cfg_coef, noise):
            x = fl.input_linear(prev.astype(cdtype))  # [1, 1, D]
            x2 = mx.broadcast_to(x, (2, 1, fl.dim))

            # Per-row RoPE positions: cond at `slot`, uncond at `slot - pad_u`
            pos = mx.stack([slot, slot - pad_u]).astype(mx.float32)[:, None, None, None]  # [2, 1, 1, 1]
            angles = pos * inv_freq[None, None, None, :]  # [2, 1, 1, D/2]
            cos = mx.cos(angles).astype(cdtype)
            sin = mx.sin(angles).astype(cdtype)

            cache_len = k_caches[0].shape[2]
            idx = mx.arange(cache_len, dtype=mx.int32)[None, None, None, :]
            valid_c = idx <= slot
            valid_u = (idx >= pad_u) & (idx <= slot)
            valid = mx.concatenate([valid_c, valid_u], axis=0)
            mask = mx.where(
                valid,
                mx.array(0.0, dtype=cdtype),
                mx.array(-mx.inf, dtype=cdtype),
            )

            h, k_caches, v_caches = fl.transformer.step_batched(
                x2, k_caches, v_caches, slot, cos, sin, mask
            )
            h = fl.out_norm(h)[:, -1, :].astype(mx.float32)  # [2, D]
            z = h[1:2] + cfg_coef * (h[0:1] - h[1:2])
            eos_logit = fl.out_eos(z)[0, 0]
            next_lat = lsd_decode(partial(fl.flow_net, z), noise, lsd_decode_steps)
            return next_lat, eos_logit, k_caches, v_caches

        self._compiled_batched_steps[lsd_decode_steps] = step_fn
        return step_fn

    def stream_audio(
        self,
        token_ids: list[int] | np.ndarray,
        voice_latents: mx.array,
        *,
        cfg_coef: float = 2.0,
        temp: float = 0.3,
        eos_threshold: float = -4.0,
        frames_after_eos: int = 2,
        min_frames_before_eos: int = 6,
        max_frames: int = 300,
        lsd_decode_steps: int = 1,
        seed: int = 470,
        batched_cfg: bool = True,
        noise_override: np.ndarray | None = None,
    ) -> Iterator[tuple[np.ndarray, float]]:
        """Yield (pcm_chunk_1920, eos_logit) for each generated 80ms frame."""
        fl = self.flow_lm
        cdtype = self.compute_dtype
        mx.random.seed(seed)

        tok = mx.array(np.asarray(token_ids, dtype=np.int32))[None, :]
        tok_emb = fl.conditioner(tok).astype(cdtype)
        spk_emb = (voice_latents.astype(cdtype) @ fl.speaker_proj_weight.astype(cdtype).T)[None, :, :]
        bos_v = fl.bos_before_voice.astype(cdtype)

        cond_prefix = mx.concatenate([bos_v, spk_emb, tok_emb], axis=1)  # [1, P_c, D]
        p_c = cond_prefix.shape[1]
        use_cfg = cfg_coef != 1.0

        self.mimi.reset_state()
        bos_lat = fl.bos_emb.reshape(1, 1, -1)
        prev = bos_lat
        eos_trigger: int | None = None
        std = temp**0.5

        if use_cfg and batched_cfg:
            # Bucket cache length to 512 (or larger power/multiple) so @mx.compile compiles ONCE!
            needed = p_c + max_frames + 2
            cache_len = 512 if needed <= 512 else ((needed + 255) // 256) * 256

            k_c, v_c = fl.transformer.init_cache(1, cache_len, dtype=cdtype)
            k_u, v_u = fl.transformer.init_cache(1, 4, dtype=cdtype)

            # Step 0 prefill
            x_bos = fl.input_linear(prev.astype(cdtype))
            if self.prefix_lm:
                _, k_c, v_c = fl.transformer(cond_prefix, k_c, v_c, offset=0, mask=None)
                hc, k_c, v_c = fl.transformer(x_bos, k_c, v_c, offset=p_c, mask=None)
                _, k_u, v_u = fl.transformer(bos_v, k_u, v_u, offset=0, mask=None)
                hu, k_u, v_u = fl.transformer(x_bos, k_u, v_u, offset=1, mask=None)
            else:
                in_c = mx.concatenate([cond_prefix, x_bos], axis=1)  # [1, p_c + 1, D]
                in_u = mx.concatenate([bos_v, x_bos], axis=1)        # [1, 2, D]
                hc, k_c, v_c = fl.transformer(in_c, k_c, v_c, offset=0, mask="causal")
                hu, k_u, v_u = fl.transformer(in_u, k_u, v_u, offset=0, mask="causal")
            zc = fl.out_norm(hc)[:, -1, :].astype(mx.float32)
            zu = fl.out_norm(hu)[:, -1, :].astype(mx.float32)
            z = zu + cfg_coef * (zc - zu)

            eos_logit = float(fl.out_eos(z)[0, 0].item())
            if eos_trigger is None and 0 >= min_frames_before_eos and eos_logit > eos_threshold:
                eos_trigger = 0
                if frames_after_eos == 0:
                    return

            if noise_override is not None:
                noise = mx.array(noise_override[0:1], dtype=mx.float32)
            else:
                noise = mx.random.normal(shape=(1, fl.ldim), dtype=mx.float32) * std

            next_lat = lsd_decode(partial(fl.flow_net, z), noise, lsd_decode_steps)
            prev = next_lat[:, None, :]

            denorm = prev * fl.emb_std.reshape(1, 1, -1) + fl.emb_mean.reshape(1, 1, -1)
            q_lat = self.mimi.quantizer(denorm.transpose(0, 2, 1))
            pcm = self.mimi.decode_step(q_lat)

            # Pack cond + right-aligned uncond into one [2, H_kv, cache_len, D] cache
            pad_u_int = p_c - 1
            k_batched = []
            v_batched = []
            for i in range(fl.transformer.num_layers):
                ku_pad = mx.zeros_like(k_c[i])
                vu_pad = mx.zeros_like(v_c[i])
                ku_pad[:, :, pad_u_int : pad_u_int + 2, :] = k_u[i][:, :, :2, :]
                vu_pad[:, :, pad_u_int : pad_u_int + 2, :] = v_u[i][:, :, :2, :]
                k_batched.append(mx.concatenate([k_c[i], ku_pad], axis=0))
                v_batched.append(mx.concatenate([v_c[i], vu_pad], axis=0))

            mx.eval(prev, pcm, k_batched, v_batched)
            yield np.array(pcm[0, 0], dtype=np.float32), eos_logit

            # Compiled B=2 decode loop for steps 1 .. max_frames - 1
            step_fn = self._get_compiled_batched_step(lsd_decode_steps)
            pad_u_arr = mx.array(pad_u_int, dtype=mx.int32)
            cfg_arr = mx.array(cfg_coef, dtype=mx.float32)

            for step in range(1, max_frames):
                if noise_override is not None:
                    noise = mx.array(noise_override[step : step + 1], dtype=mx.float32)
                else:
                    noise = mx.random.normal(shape=(1, fl.ldim), dtype=mx.float32) * std

                slot_arr = mx.array(p_c + step, dtype=mx.int32)
                next_lat, eos_arr, k_batched, v_batched = step_fn(
                    prev, k_batched, v_batched, slot_arr, pad_u_arr, cfg_arr, noise
                )
                prev_next = next_lat[:, None, :]
                denorm = prev_next * fl.emb_std.reshape(1, 1, -1) + fl.emb_mean.reshape(1, 1, -1)
                q_lat = self.mimi.quantizer(denorm.transpose(0, 2, 1))

                # Evaluate EOS + next_lat before deciding whether to decode & emit this frame
                mx.eval(eos_arr, prev_next, q_lat, k_batched, v_batched)
                eos_logit = float(eos_arr.item())

                if eos_trigger is None and step >= min_frames_before_eos and eos_logit > eos_threshold:
                    eos_trigger = step
                    if frames_after_eos == 0:
                        break
                elif eos_trigger is not None and step >= eos_trigger + frames_after_eos:
                    break

                prev = prev_next
                pcm = self.mimi.decode_step(q_lat)
                mx.eval(pcm)
                yield np.array(pcm[0, 0], dtype=np.float32), eos_logit
            return

        # Clean exact dual-cache B=1 path (also used when cfg_coef == 1.0)
        max_len_c = p_c + max_frames + 2
        k_c, v_c = fl.transformer.init_cache(1, max_len_c, dtype=cdtype)
        if use_cfg:
            k_u, v_u = fl.transformer.init_cache(1, 1 + max_frames + 2, dtype=cdtype)

        off_c = 0
        off_u = 0

        for step in range(max_frames):
            x_lat = fl.input_linear(prev.astype(cdtype))
            if step == 0:
                if self.prefix_lm:
                    _, k_c, v_c = fl.transformer(cond_prefix, k_c, v_c, offset=0, mask=None)
                    hc, k_c, v_c = fl.transformer(x_lat, k_c, v_c, offset=p_c, mask=None)
                    off_c = p_c + 1
                else:
                    in_c = mx.concatenate([cond_prefix, x_lat], axis=1)
                    hc, k_c, v_c = fl.transformer(in_c, k_c, v_c, offset=0, mask="causal")
                    off_c = in_c.shape[1]
                zc = fl.out_norm(hc)[:, -1, :].astype(mx.float32)
                if use_cfg:
                    if self.prefix_lm:
                        _, k_u, v_u = fl.transformer(bos_v, k_u, v_u, offset=0, mask=None)
                        hu, k_u, v_u = fl.transformer(x_lat, k_u, v_u, offset=1, mask=None)
                        off_u = 2
                    else:
                        in_u = mx.concatenate([bos_v, x_lat], axis=1)
                        hu, k_u, v_u = fl.transformer(in_u, k_u, v_u, offset=0, mask="causal")
                        off_u = in_u.shape[1]
                    zu = fl.out_norm(hu)[:, -1, :].astype(mx.float32)
                    z = zu + cfg_coef * (zc - zu)
                else:
                    z = zc
            else:
                hc, k_c, v_c = fl.transformer(x_lat, k_c, v_c, offset=off_c, mask=None)
                off_c += 1
                zc = fl.out_norm(hc)[:, -1, :].astype(mx.float32)
                if use_cfg:
                    hu, k_u, v_u = fl.transformer(x_lat, k_u, v_u, offset=off_u, mask=None)
                    off_u += 1
                    zu = fl.out_norm(hu)[:, -1, :].astype(mx.float32)
                    z = zu + cfg_coef * (zc - zu)
                else:
                    z = zc

            eos_logit = float(fl.out_eos(z)[0, 0].item())
            if eos_trigger is None and step >= min_frames_before_eos and eos_logit > eos_threshold:
                eos_trigger = step
                if frames_after_eos == 0:
                    break
            elif eos_trigger is not None and step >= eos_trigger + frames_after_eos:
                break

            if noise_override is not None:
                noise = mx.array(noise_override[step : step + 1], dtype=mx.float32)
            else:
                noise = mx.random.normal(shape=(1, fl.ldim), dtype=mx.float32) * std

            next_lat = lsd_decode(partial(fl.flow_net, z), noise, lsd_decode_steps)
            prev = next_lat[:, None, :]  # [1, 1, 32]

            # Denormalize and decode 1 frame (80 ms = 1920 samples) via streaming Mimi
            denorm = prev * fl.emb_std.reshape(1, 1, -1) + fl.emb_mean.reshape(1, 1, -1)
            q_lat = self.mimi.quantizer(denorm.transpose(0, 2, 1))  # [1, 512, 1]
            pcm = self.mimi.decode_step(q_lat)  # [1, 1, 1920]
            mx.eval(prev, pcm)
            yield np.array(pcm[0, 0], dtype=np.float32), eos_logit

    def generate(
        self,
        token_ids: list[int] | np.ndarray,
        voice_latents: mx.array,
        *,
        batched_cfg: bool = True,
        **kwargs,
    ) -> tuple[np.ndarray, dict[str, Any]]:
        chunks = []
        eos_logits = []
        for chunk, logit in self.stream_audio(
            token_ids, voice_latents, batched_cfg=batched_cfg, **kwargs
        ):
            chunks.append(chunk)
            eos_logits.append(logit)
        wave = np.concatenate(chunks) if chunks else np.empty(0, dtype=np.float32)
        max_frames = kwargs.get("max_frames", 300)
        return wave, {
            "frames": len(chunks),
            "seconds": len(wave) / 24000.0,
            "hit_cap": len(chunks) >= max_frames,
            "eos_logits": eos_logits,
        }


def _refresh_convtr_caches(model: nn.Module) -> None:
    """Refresh ConvTranspose1d._expanded_weight after load_weights()."""
    for _, module in model.named_modules():
        if isinstance(module, ConvTranspose1d):
            module.update_in_place()


def load_from_torch_safetensors(
    safetensors_path: str | Path,
    *,
    mode: str = "fp32",
    group_size: int = 64,
) -> PokkaV4MLX:
    """Load PyTorch Pokka v4 safetensors into MLX and optionally cast/quantize."""
    raw = mx.load(str(safetensors_path))
    compute_dtype = mx.float16 if mode in ("fp16", "q8", "q6", "q4") else mx.float32
    model = PokkaV4MLX(compute_dtype=compute_dtype)

    # Verify exact key match before loading
    expected = set(dict(tree_flatten(model.parameters())).keys())
    mapped = map_torch_v4_weights(raw, target_keys=expected)
    got = set(mapped.keys())
    missing = expected - got
    extra = got - expected
    if missing or extra:
        raise ValueError(f"Weight mismatch: missing={sorted(missing)[:10]}, extra={sorted(extra)[:10]}")

    model.load_weights(list(mapped.items()), strict=True)
    _refresh_convtr_caches(model)

    if mode == "fp16":
        # Keep flow_net and mimi in fp32 for acoustic cleanliness; transformer & conditioner in fp16
        model.flow_lm.transformer.apply(lambda x: x.astype(mx.float16) if x.dtype == mx.float32 else x)
        model.flow_lm.conditioner.apply(lambda x: x.astype(mx.float16) if x.dtype == mx.float32 else x)
        model.flow_lm.input_linear.apply(lambda x: x.astype(mx.float16) if x.dtype == mx.float32 else x)
        model.flow_lm.out_norm.apply(lambda x: x.astype(mx.float16) if x.dtype == mx.float32 else x)
        model.flow_lm.bos_before_voice = model.flow_lm.bos_before_voice.astype(mx.float16)
        model.flow_lm.speaker_proj_weight = model.flow_lm.speaker_proj_weight.astype(mx.float16)
    elif mode in ("q8", "q6", "q4"):
        bits = {"q8": 8, "q6": 6, "q4": 4}[mode]
        # Cast transformer + conditioner to fp16 first, then quantize ONLY transformer linears!
        model.flow_lm.transformer.apply(lambda x: x.astype(mx.float16) if x.dtype == mx.float32 else x)
        model.flow_lm.conditioner.apply(lambda x: x.astype(mx.float16) if x.dtype == mx.float32 else x)
        model.flow_lm.input_linear.apply(lambda x: x.astype(mx.float16) if x.dtype == mx.float32 else x)
        model.flow_lm.out_norm.apply(lambda x: x.astype(mx.float16) if x.dtype == mx.float32 else x)
        model.flow_lm.bos_before_voice = model.flow_lm.bos_before_voice.astype(mx.float16)
        model.flow_lm.speaker_proj_weight = model.flow_lm.speaker_proj_weight.astype(mx.float16)
        nn.quantize(
            model.flow_lm.transformer,
            group_size=group_size,
            bits=bits,
            class_predicate=lambda _, m: isinstance(m, nn.Linear),
        )
    elif mode != "fp32":
        raise ValueError(f"Unsupported mode: {mode!r}")

    mx.eval(model.parameters())
    return model


def save_mlx_package(
    model: PokkaV4MLX,
    out_dir: str | Path,
    *,
    mode: str,
    group_size: int = 64,
    tokenizer_path: str | Path | None = None,
) -> Path:
    """Save a self-contained MLX checkpoint directory (model.safetensors + config.json + tokenizer)."""
    out = Path(out_dir)
    out.mkdir(parents=True, exist_ok=True)
    weights = dict(tree_flatten(model.parameters()))
    mx.save_safetensors(str(out / "model.safetensors"), weights)

    cfg = {
        "model_type": "pokka_v4_mlx",
        "version": "v4-485k",
        "quantization_mode": mode,
        "quantization": (
            {"scope": "flow_lm.transformer", "bits": {"q8": 8, "q6": 6, "q4": 4}[mode], "group_size": group_size}
            if mode in ("q8", "q6", "q4")
            else None
        ),
        "compute_dtype": "float16" if mode in ("fp16", "q8", "q6", "q4") else "float32",
        "defaults": {
            "cfg_coef": 2.0,
            "temp": 0.3,
            "eos_threshold": -4.0,
            "frames_after_eos": 2,
            "min_frames_before_eos": 6,
            "lsd_decode_steps": 1,
            "sample_rate": 24000,
        },
        "tokenizer_file": "tokenizer-12k.json",
    }
    (out / "config.json").write_text(json.dumps(cfg, indent=2))
    if tokenizer_path is not None and Path(tokenizer_path).exists():
        shutil.copy2(tokenizer_path, out / "tokenizer-12k.json")
    return out


def load_mlx_package(pkg_dir: str | Path) -> PokkaV4MLX:
    """Load a saved Pokka v4 MLX package directory."""
    pkg = Path(pkg_dir)
    cfg = json.loads((pkg / "config.json").read_text())
    mode = cfg["quantization_mode"]
    compute_dtype = mx.float16 if cfg.get("compute_dtype") == "float16" else mx.float32
    model = PokkaV4MLX(compute_dtype=compute_dtype)
    q = cfg.get("quantization")
    if q is not None:
        nn.quantize(
            model.flow_lm.transformer,
            group_size=q["group_size"],
            bits=q["bits"],
            class_predicate=lambda _, m: isinstance(m, nn.Linear),
        )
    weights = mx.load(str(pkg / "model.safetensors"))
    model.load_weights(list(weights.items()), strict=True)
    _refresh_convtr_caches(model)
    mx.eval(model.parameters())
    return model
