"""Streaming Causal & Bounded-Lookahead Vocos-iSTFT and Causal WaveNeXt decoders in MLX.

Exact streaming parity with:
- PyTorch v1 `CausalVocosDecoder` & `CausalWaveNeXtDecoder` (`lookahead_frames=0`, bit-exact).
- PyTorch v2 `LookaheadVocosDecoder` (`pre_right_pad`, `block_right_pads`, `istft_lookahead_hops`,
  with compiled zero-overhead steady-state streaming and exact EOS `flush()`).
"""

from __future__ import annotations

import json
import math
from pathlib import Path
from typing import Any, Sequence

import mlx.core as mx
import mlx.nn as nn
import numpy as np


def _compute_lookahead_frames(
    pre_right_pad: int,
    block_right_pads: Sequence[int],
    istft_lookahead_hops: int,
    upsample_factor: int = 8,
) -> int:
    r_blocks = sum(int(r) for r in block_right_pads)
    sub_la = (upsample_factor - 1 + r_blocks + int(istft_lookahead_hops)) // upsample_factor
    return int(pre_right_pad) + int(sub_la)


class CausalConv1dMLX(nn.Module):
    """Causal or bounded-lookahead 1D convolution on channels-last `[B, T, C]` tensors.

    Preserves the exact `self.conv` parameter layout of v1 so all v1 and v2 checkpoints load
    directly with `strict=True`.
    """

    def __init__(
        self,
        in_channels: int,
        out_channels: int,
        kernel_size: int,
        groups: int = 1,
        bias: bool = True,
        right_pad: int = 0,
    ):
        super().__init__()
        assert 0 <= right_pad <= kernel_size - 1
        self.in_channels = in_channels
        self.out_channels = out_channels
        self.kernel_size = kernel_size
        self.groups = groups
        self.right_pad = int(right_pad)
        self.left_pad = int(kernel_size - 1 - right_pad)
        self.pad = kernel_size - 1
        self.conv = nn.Conv1d(
            in_channels,
            out_channels,
            kernel_size=kernel_size,
            groups=groups,
            bias=bias,
        )

    def __call__(self, x: mx.array, cache: mx.array) -> tuple[mx.array, mx.array]:
        """Steady-state (primed) compiled step: `x [B, T, C]`, `cache [B, k-1, C]` -> `(out [B, T, C_out], new_cache)`."""
        if self.pad == 0:
            return self.conv(x), cache
        x_cat = mx.concatenate([cache, x], axis=1)
        out = self.conv(x_cat)
        new_cache = x_cat[:, -self.pad :, :]
        return out, new_cache

    def steady_step_with_residual(
        self, x: mx.array, cache: mx.array
    ) -> tuple[mx.array, mx.array, mx.array]:
        """Steady-state compiled step returning `(dw_out, aligned_residual_in, new_cache)`."""
        if self.pad == 0:
            return self.conv(x), x, cache
        S = x.shape[1]
        x_cat = mx.concatenate([cache, x], axis=1)
        out = self.conv(x_cat)
        res = x if self.right_pad == 0 else x_cat[:, self.left_pad : self.left_pad + S, :]
        new_cache = x_cat[:, -self.pad :, :]
        return out, res, new_cache

    def unprimed_step(
        self, x: mx.array, cache: mx.array, pending: mx.array
    ) -> tuple[mx.array, mx.array, mx.array, mx.array]:
        """General unprimed step handling arbitrary startup chunk lengths."""
        B = x.shape[0]
        buf = mx.concatenate([pending, x], axis=1) if pending.shape[1] > 0 else x
        if self.right_pad == 0:
            if self.left_pad == 0:
                return self.conv(buf), buf, cache, pending
            x_cat = mx.concatenate([cache, buf], axis=1)
            out = self.conv(x_cat)
            new_cache = x_cat[:, -self.left_pad :, :]
            return out, buf, new_cache, pending

        n_buf = buf.shape[1]
        n_out = n_buf - self.right_pad
        if n_out <= 0:
            return (
                mx.zeros((B, 0, self.out_channels), dtype=x.dtype),
                mx.zeros((B, 0, self.in_channels), dtype=x.dtype),
                cache,
                buf,
            )
        x_cat = mx.concatenate([cache, buf], axis=1) if self.left_pad > 0 else buf
        out = self.conv(x_cat)
        aligned_in = buf[:, :n_out, :]
        new_pending = buf[:, n_out:, :]
        new_cache = x_cat[:, n_out : n_out + self.left_pad, :] if self.left_pad > 0 else cache
        return out, aligned_in, new_cache, new_pending

    def flush(
        self, cache: mx.array, pending: mx.array
    ) -> tuple[mx.array, mx.array, mx.array, mx.array]:
        """EOS right zero-pad flush."""
        B = cache.shape[0]
        if self.right_pad == 0 or pending.shape[1] == 0:
            return (
                mx.zeros((B, 0, self.out_channels), dtype=cache.dtype),
                mx.zeros((B, 0, self.in_channels), dtype=cache.dtype),
                cache,
                pending,
            )
        zeros_r = mx.zeros((B, self.right_pad, self.in_channels), dtype=pending.dtype)
        buf = mx.concatenate([pending, zeros_r], axis=1)
        x_cat = mx.concatenate([cache, buf], axis=1) if self.left_pad > 0 else buf
        out = self.conv(x_cat)
        aligned_in = pending
        n_out = pending.shape[1]
        new_cache = x_cat[:, n_out : n_out + self.left_pad, :] if self.left_pad > 0 else cache
        empty_pending = mx.zeros((B, 0, self.in_channels), dtype=pending.dtype)
        return out, aligned_in, new_cache, empty_pending


class CausalConvNeXtBlockMLX(nn.Module):
    def __init__(
        self,
        dim: int,
        intermediate_dim: int,
        kernel_size: int = 7,
        right_pad: int = 0,
    ):
        super().__init__()
        self.right_pad = int(right_pad)
        self.dwconv = CausalConv1dMLX(
            dim, dim, kernel_size=kernel_size, groups=dim, right_pad=right_pad
        )
        self.norm = nn.LayerNorm(dim, eps=1e-6)
        self.pwconv1 = nn.Linear(dim, intermediate_dim)
        self.pwconv2 = nn.Linear(intermediate_dim, dim)
        self.gamma = mx.ones((dim,), dtype=mx.float32)

    def __call__(self, x: mx.array, cache: mx.array) -> tuple[mx.array, mx.array]:
        """Compiled steady-state step (handles both right_pad==0 and primed right_pad>0)."""
        h, res, new_cache = self.dwconv.steady_step_with_residual(x, cache)
        h = self.norm(h)
        h = nn.gelu(self.pwconv1(h))
        h = self.pwconv2(h)
        return res + h * self.gamma, new_cache

    def unprimed_step(
        self, x: mx.array, cache: mx.array, pending: mx.array
    ) -> tuple[mx.array, mx.array, mx.array]:
        if x.shape[1] == 0:
            return x, cache, pending
        h, res, new_cache, new_pending = self.dwconv.unprimed_step(x, cache, pending)
        if h.shape[1] == 0:
            return x[:, :0, :], new_cache, new_pending
        h = self.norm(h)
        h = nn.gelu(self.pwconv1(h))
        h = self.pwconv2(h)
        return res + h * self.gamma, new_cache, new_pending

    def flush(
        self, cache: mx.array, pending: mx.array
    ) -> tuple[mx.array, mx.array, mx.array]:
        h, res, new_cache, new_pending = self.dwconv.flush(cache, pending)
        if h.shape[1] == 0:
            return h, new_cache, new_pending
        h = self.norm(h)
        h = nn.gelu(self.pwconv1(h))
        h = self.pwconv2(h)
        return res + h * self.gamma, new_cache, new_pending


class CausalVocosMLX(nn.Module):
    """Streaming Causal (v1, `lookahead_frames=0`) & Lookahead (v2, `lookahead_frames>0`) Vocos-iSTFT decoder."""

    arch = "vocos"

    def __init__(
        self,
        in_dim: int = 32,
        dim: int = 512,
        num_layers: int = 8,
        mult: int = 3,
        pre_kernel_size: int = 3,
        kernel_size: int = 7,
        upsample_factor: int = 8,
        n_fft: int = 960,
        hop_length: int = 240,
        log_mag_min: float = -12.0,
        log_mag_max: float = 6.0,
        pre_right_pad: int = 0,
        block_right_pads: Sequence[int] | None = None,
        istft_lookahead_hops: int = 0,
        compute_dtype: mx.Dtype = mx.float32,
    ):
        super().__init__()
        assert n_fft == 4 * hop_length
        assert 0 <= istft_lookahead_hops <= 3
        if block_right_pads is None:
            block_right_pads = [0] * num_layers
        block_right_pads = [int(r) for r in block_right_pads]
        assert len(block_right_pads) == num_layers

        self.in_dim = int(in_dim)
        self.dim = int(dim)
        self.num_layers = int(num_layers)
        self.pre_kernel_size = int(pre_kernel_size)
        self.pre_right_pad = int(pre_right_pad)
        self.kernel_size = int(kernel_size)
        self.block_right_pads = block_right_pads
        self.upsample_factor = int(upsample_factor)
        self.n_fft = int(n_fft)
        self.hop_length = int(hop_length)
        self.istft_lookahead_hops = int(istft_lookahead_hops)
        self.log_mag_min = float(log_mag_min)
        self.log_mag_max = float(log_mag_max)
        self.compute_dtype = compute_dtype
        self.lookahead_frames = _compute_lookahead_frames(
            self.pre_right_pad,
            self.block_right_pads,
            self.istft_lookahead_hops,
            self.upsample_factor,
        )
        self.has_lookahead = (
            self.pre_right_pad > 0
            or any(r > 0 for r in self.block_right_pads)
            or self.istft_lookahead_hops > 0
        )

        self.config: dict[str, Any] = {
            "in_dim": self.in_dim,
            "dim": self.dim,
            "num_layers": self.num_layers,
            "mult": int(mult),
            "pre_kernel_size": self.pre_kernel_size,
            "kernel_size": self.kernel_size,
            "upsample_factor": self.upsample_factor,
            "n_fft": self.n_fft,
            "hop_length": self.hop_length,
            "log_mag_min": self.log_mag_min,
            "log_mag_max": self.log_mag_max,
            "sample_rate": 24000,
        }
        if self.has_lookahead:
            self.config.update(
                {
                    "pre_right_pad": self.pre_right_pad,
                    "block_right_pads": list(self.block_right_pads),
                    "istft_lookahead_hops": self.istft_lookahead_hops,
                    "lookahead_frames": self.lookahead_frames,
                }
            )

        self.pre_conv = CausalConv1dMLX(
            self.in_dim,
            self.dim,
            kernel_size=self.pre_kernel_size,
            right_pad=self.pre_right_pad,
        )
        self.pre_norm = nn.LayerNorm(self.dim, eps=1e-6)
        self.up_proj = nn.Linear(self.dim, self.dim * self.upsample_factor)
        self.up_norm = nn.LayerNorm(self.dim, eps=1e-6)
        self.blocks = [
            CausalConvNeXtBlock(
                self.dim,
                self.dim * mult,
                kernel_size=self.kernel_size,
                right_pad=r,
            )
            for r in self.block_right_pads
        ]
        self.final_norm = nn.LayerNorm(self.dim, eps=1e-6)
        self.head = nn.Linear(self.dim, self.n_fft + 2)

        # Periodic Hann window / 1.5 (exact 4-quarter COLA scaling)
        n = np.arange(self.n_fft, dtype=np.float32)
        win = (0.5 - 0.5 * np.cos(2.0 * math.pi * n / self.n_fft)) / 1.5
        self._window_norm = mx.array(win, dtype=mx.float32)

        # Stateful caches for streaming decode
        self._batch_size: int = 1
        self._is_primed: bool = not self.has_lookahead
        self._pre_cache: mx.array | None = None
        self._pre_pending: mx.array | None = None
        self._block_caches: list[mx.array] | None = None
        self._block_pendings: list[mx.array] | None = None
        self._ola_quarters: mx.array | None = None
        self._istft_dropped: int = 0
        self._compiled_backbone: Any = None

    def reset_state(self, batch_size: int = 1) -> None:
        dt = self.compute_dtype
        self._batch_size = batch_size
        self._ola_quarters = mx.zeros((batch_size, 3, 4, self.hop_length), dtype=mx.float32)
        self._istft_dropped = 0
        if not self.has_lookahead:
            self._is_primed = True
            self._pre_cache = mx.zeros(
                (batch_size, self.pre_kernel_size - 1, self.in_dim), dtype=dt
            )
            self._pre_pending = None
            self._block_caches = [
                mx.zeros((batch_size, self.kernel_size - 1, self.dim), dtype=dt)
                for _ in range(self.num_layers)
            ]
            self._block_pendings = None
        else:
            self._is_primed = False
            self._pre_cache = mx.zeros(
                (batch_size, self.pre_conv.left_pad, self.in_dim), dtype=dt
            )
            self._pre_pending = mx.zeros((batch_size, 0, self.in_dim), dtype=dt)
            self._block_caches = [
                mx.zeros((batch_size, blk.dwconv.left_pad, self.dim), dtype=dt)
                for blk in self.blocks
            ]
            self._block_pendings = [
                mx.zeros((batch_size, 0, self.dim), dtype=dt)
                for _ in range(self.num_layers)
            ]

    def _get_compiled_backbone(self):
        if self._compiled_backbone is not None:
            return self._compiled_backbone

        @mx.compile
        def backbone(z, pre_cache, block_caches):
            B, M, _ = z.shape
            h, next_pre = self.pre_conv(z, pre_cache)
            h = self.pre_norm(h)
            h = self.up_proj(h).reshape(B, M * self.upsample_factor, self.dim)
            h = self.up_norm(h)
            next_blocks = []
            for blk, cache in zip(self.blocks, block_caches):
                h, nc = blk(h, cache)
                next_blocks.append(nc)
            h = self.final_norm(h)
            spec_params = self.head(h)
            return spec_params, next_pre, next_blocks

        self._compiled_backbone = backbone
        return backbone

    def _istft_ola(
        self, spec_params: mx.array, ola_quarters: mx.array
    ) -> tuple[mx.array, mx.array]:
        B, S, _ = spec_params.shape
        x = spec_params.astype(mx.float32)
        half = self.n_fft // 2 + 1
        log_mag = mx.clip(x[:, :, :half], self.log_mag_min, self.log_mag_max)
        phase = x[:, :, half:]
        mag = mx.exp(log_mag)
        spec = (mag * mx.cos(phase)) + 1j * (mag * mx.sin(phase))
        frames = mx.fft.irfft(spec, n=self.n_fft, axis=-1) * self._window_norm
        q = frames.reshape(B, S, 4, self.hop_length)
        pad_q = mx.concatenate([ola_quarters, q], axis=1)
        out = (
            pad_q[:, 3 : 3 + S, 0, :]
            + pad_q[:, 2 : 2 + S, 1, :]
            + pad_q[:, 1 : 1 + S, 2, :]
            + pad_q[:, 0 : 0 + S, 3, :]
        ).reshape(B, 1, S * self.hop_length)
        next_ola = pad_q[:, S : S + 3, :, :]
        return out, next_ola

    def _istft_ola_flush_zeros(
        self, n_hops: int, ola_quarters: mx.array
    ) -> tuple[mx.array, mx.array]:
        B = ola_quarters.shape[0]
        if n_hops <= 0:
            return mx.zeros((B, 1, 0), dtype=mx.float32), ola_quarters
        q = mx.zeros((B, n_hops, 4, self.hop_length), dtype=mx.float32)
        pad_q = mx.concatenate([ola_quarters, q], axis=1)
        out = (
            pad_q[:, 3 : 3 + n_hops, 0, :]
            + pad_q[:, 2 : 2 + n_hops, 1, :]
            + pad_q[:, 1 : 1 + n_hops, 2, :]
            + pad_q[:, 0 : 0 + n_hops, 3, :]
        ).reshape(B, 1, n_hops * self.hop_length)
        next_ola = pad_q[:, n_hops : n_hops + 3, :, :]
        return out, next_ola

    def _trim_istft_startup(self, wav: mx.array) -> mx.array:
        rem = self.istft_lookahead_hops - self._istft_dropped
        if rem <= 0 or wav.shape[-1] == 0:
            return wav
        n_hops = wav.shape[-1] // self.hop_length
        to_drop = min(rem, n_hops)
        self._istft_dropped += to_drop
        return wav[:, :, to_drop * self.hop_length :]

    def _maybe_promote_to_primed(self) -> None:
        if self._is_primed or not self.has_lookahead:
            return
        assert self._pre_cache is not None and self._pre_pending is not None
        assert self._block_caches is not None and self._block_pendings is not None
        if self._pre_pending.shape[1] != self.pre_right_pad:
            return
        if self._istft_dropped < self.istft_lookahead_hops:
            return
        for blk, p in zip(self.blocks, self._block_pendings):
            if p.shape[1] != blk.right_pad:
                return
        # Pack (left_cache, right_pending) -> single [B, k-1, C] steady-state cache
        self._pre_cache = (
            mx.concatenate([self._pre_cache, self._pre_pending], axis=1)
            if self.pre_right_pad > 0
            else self._pre_cache
        )
        self._pre_pending = None
        packed_blocks = []
        for blk, c, p in zip(self.blocks, self._block_caches, self._block_pendings):
            packed_blocks.append(mx.concatenate([c, p], axis=1) if blk.right_pad > 0 else c)
        self._block_caches = packed_blocks
        self._block_pendings = None
        self._is_primed = True

    def _unpack_primed_state(self) -> None:
        """Split packed `[B, k-1, C]` steady-state caches back into `(left_cache, right_pending)` for EOS flush."""
        if not self._is_primed or not self.has_lookahead:
            return
        assert self._pre_cache is not None and self._block_caches is not None
        lp = self.pre_conv.left_pad
        self._pre_pending = self._pre_cache[:, lp:, :]
        self._pre_cache = self._pre_cache[:, :lp, :]
        unpacked_c = []
        unpacked_p = []
        for blk, c in zip(self.blocks, self._block_caches):
            blp = blk.dwconv.left_pad
            unpacked_c.append(c[:, :blp, :])
            unpacked_p.append(c[:, blp:, :])
        self._block_caches = unpacked_c
        self._block_pendings = unpacked_p
        self._is_primed = False

    def decode_step(self, z_chunk: mx.array) -> mx.array:
        """Stateful streaming decode: `[B, M, 32]` -> `[B, 1, emitted_samples]` float32 PCM."""
        B = z_chunk.shape[0]
        if self._pre_cache is None or self._batch_size != B:
            self.reset_state(B)

        if self._is_primed:
            backbone = self._get_compiled_backbone()
            spec_params, self._pre_cache, self._block_caches = backbone(
                z_chunk.astype(self.compute_dtype),
                self._pre_cache,
                self._block_caches,
            )
            wav, self._ola_quarters = self._istft_ola(spec_params, self._ola_quarters)
            return wav

        # Unprimed startup path (runs at most once at start of utterance when priming lookahead)
        assert self._pre_pending is not None and self._block_pendings is not None
        h, _, self._pre_cache, self._pre_pending = self.pre_conv.unprimed_step(
            z_chunk.astype(self.compute_dtype), self._pre_cache, self._pre_pending
        )
        if h.shape[1] == 0:
            return mx.zeros((B, 1, 0), dtype=mx.float32)

        h = self.pre_norm(h)
        M_emit = h.shape[1]
        h = self.up_proj(h).reshape(B, M_emit * self.upsample_factor, self.dim)
        h = self.up_norm(h)

        next_c = []
        next_p = []
        for blk, c, p in zip(self.blocks, self._block_caches, self._block_pendings):
            h, nc, np_ = blk.unprimed_step(h, c, p)
            next_c.append(nc)
            next_p.append(np_)
        self._block_caches = next_c
        self._block_pendings = next_p

        if h.shape[1] == 0:
            return mx.zeros((B, 1, 0), dtype=mx.float32)

        spec_params = self.head(self.final_norm(h))
        wav, self._ola_quarters = self._istft_ola(spec_params, self._ola_quarters)
        wav = self._trim_istft_startup(wav)
        self._maybe_promote_to_primed()
        return wav

    def flush(self) -> mx.array:
        """Flush bounded lookahead buffers at EOS. Returns empty `[B, 1, 0]` for v1 (`lookahead=0`)."""
        if not self.has_lookahead:
            return mx.zeros((self._batch_size, 1, 0), dtype=mx.float32)
        if self._pre_cache is None:
            return mx.zeros((1, 1, 0), dtype=mx.float32)
        if self._is_primed:
            self._unpack_primed_state()

        B = self._batch_size
        dt = self.compute_dtype
        assert self._pre_pending is not None and self._block_pendings is not None

        h, _, self._pre_cache, self._pre_pending = self.pre_conv.flush(
            self._pre_cache, self._pre_pending
        )
        if h.shape[1] > 0:
            h = self.pre_norm(h)
            M_emit = h.shape[1]
            h = self.up_proj(h).reshape(B, M_emit * self.upsample_factor, self.dim)
            h = self.up_norm(h)
        else:
            h = mx.zeros((B, 0, self.dim), dtype=dt)

        next_c = []
        next_p = []
        for blk, c, p in zip(self.blocks, self._block_caches, self._block_pendings):
            parts = []
            if h.shape[1] > 0:
                h_s, c, p = blk.unprimed_step(h, c, p)
                if h_s.shape[1] > 0:
                    parts.append(h_s)
            h_f, c, p = blk.flush(c, p)
            if h_f.shape[1] > 0:
                parts.append(h_f)
            h = mx.concatenate(parts, axis=1) if parts else mx.zeros((B, 0, self.dim), dtype=dt)
            next_c.append(c)
            next_p.append(p)
        self._block_caches = next_c
        self._block_pendings = next_p

        wav_parts = []
        if h.shape[1] > 0:
            spec_params = self.head(self.final_norm(h))
            w_main, self._ola_quarters = self._istft_ola(spec_params, self._ola_quarters)
            w_main = self._trim_istft_startup(w_main)
            if w_main.shape[-1] > 0:
                wav_parts.append(w_main)

        if self.istft_lookahead_hops > 0:
            w_tail, self._ola_quarters = self._istft_ola_flush_zeros(
                self.istft_lookahead_hops, self._ola_quarters
            )
            w_tail = self._trim_istft_startup(w_tail)
            if w_tail.shape[-1] > 0:
                wav_parts.append(w_tail)

        return (
            mx.concatenate(wav_parts, axis=-1)
            if wav_parts
            else mx.zeros((B, 1, 0), dtype=mx.float32)
        )

    def decode_offline(self, z: mx.array) -> mx.array:
        self.reset_state(z.shape[0])
        w = self.decode_step(z)
        if not self.has_lookahead:
            return w
        tail = self.flush()
        if w.shape[-1] == 0:
            return tail
        if tail.shape[-1] == 0:
            return w
        return mx.concatenate([w, tail], axis=-1)


class CausalWaveNeXtMLX(nn.Module):
    """Streaming Causal WaveNeXt raw-PCM decoder (`[B, M, 32] -> [B, 1, M * 1920]`)."""

    arch = "wavenext"
    lookahead_frames = 0
    has_lookahead = False

    def __init__(
        self,
        in_dim: int = 32,
        dim: int = 512,
        num_layers: int = 8,
        mult: int = 3,
        pre_kernel_size: int = 3,
        kernel_size: int = 7,
        upsample_factor: int = 8,
        hop_length: int = 240,
        compute_dtype: mx.Dtype = mx.float32,
    ):
        super().__init__()
        self.config = {
            "arch": "wavenext",
            "in_dim": in_dim,
            "dim": dim,
            "num_layers": num_layers,
            "mult": mult,
            "pre_kernel_size": pre_kernel_size,
            "kernel_size": kernel_size,
            "upsample_factor": upsample_factor,
            "hop_length": hop_length,
            "sample_rate": 24000,
        }
        self.in_dim = in_dim
        self.dim = dim
        self.num_layers = num_layers
        self.pre_kernel_size = pre_kernel_size
        self.kernel_size = kernel_size
        self.upsample_factor = upsample_factor
        self.hop_length = hop_length
        self.compute_dtype = compute_dtype

        self.pre_conv = CausalConv1dMLX(in_dim, dim, kernel_size=pre_kernel_size)
        self.pre_norm = nn.LayerNorm(dim, eps=1e-6)
        self.up_proj = nn.Linear(dim, dim * upsample_factor)
        self.up_norm = nn.LayerNorm(dim, eps=1e-6)
        self.blocks = [
            CausalConvNeXtBlock(dim, dim * mult, kernel_size=kernel_size)
            for _ in range(num_layers)
        ]
        self.final_norm = nn.LayerNorm(dim, eps=1e-6)
        self.head = nn.Linear(dim, hop_length)

        self._pre_cache: mx.array | None = None
        self._block_caches: list[mx.array] | None = None
        self._compiled_step: Any = None

    def reset_state(self, batch_size: int = 1) -> None:
        dt = self.compute_dtype
        self._pre_cache = mx.zeros(
            (batch_size, self.pre_kernel_size - 1, self.in_dim), dtype=dt
        )
        self._block_caches = [
            mx.zeros((batch_size, self.kernel_size - 1, self.dim), dtype=dt)
            for _ in range(self.num_layers)
        ]

    def _get_compiled_step(self):
        if self._compiled_step is not None:
            return self._compiled_step

        @mx.compile
        def step_fn(z, pre_cache, block_caches):
            B, M, _ = z.shape
            h, next_pre = self.pre_conv(z, pre_cache)
            h = self.pre_norm(h)
            h = self.up_proj(h).reshape(B, M * self.upsample_factor, self.dim)
            h = self.up_norm(h)
            next_blocks = []
            for blk, cache in zip(self.blocks, block_caches):
                h, nc = blk(h, cache)
                next_blocks.append(nc)
            h = self.final_norm(h)
            pcm = self.head(h).astype(mx.float32)
            wav = pcm.reshape(B, 1, M * self.upsample_factor * self.hop_length)
            return wav, next_pre, next_blocks

        self._compiled_step = step_fn
        return step_fn

    def decode_step(self, z_chunk: mx.array) -> mx.array:
        """Stateful streaming decode: `[B, M, 32]` -> `[B, 1, M * 1920]` float32 PCM."""
        B = z_chunk.shape[0]
        if self._pre_cache is None or self._pre_cache.shape[0] != B:
            self.reset_state(B)
        step_fn = self._get_compiled_step()
        wav, self._pre_cache, self._block_caches = step_fn(
            z_chunk.astype(self.compute_dtype),
            self._pre_cache,
            self._block_caches,
        )
        return wav

    def flush(self) -> mx.array:
        return mx.zeros((1, 1, 0), dtype=mx.float32)

    def decode_offline(self, z: mx.array) -> mx.array:
        self.reset_state(z.shape[0])
        return self.decode_step(z)


def CausalConvNeXtBlock(
    dim: int,
    intermediate_dim: int,
    kernel_size: int = 7,
    right_pad: int = 0,
) -> CausalConvNeXtBlockMLX:
    return CausalConvNeXtBlockMLX(
        dim, intermediate_dim, kernel_size=kernel_size, right_pad=right_pad
    )


def map_torch_vocos_weights(raw: dict[str, mx.array]) -> dict[str, mx.array]:
    """Map PyTorch `vocos.*` state dict into MLX `CausalVocosMLX` / `CausalWaveNeXtMLX` keys."""
    mapped: dict[str, mx.array] = {}
    for k, v in raw.items():
        if k.startswith("vocos."):
            k = k[len("vocos.") :]
        if k == "window_norm":
            continue
        # PyTorch Conv1d weight: [out, in/groups, k] -> MLX Conv1d weight: [out, k, in/groups]
        if k.endswith(".conv.weight") and v.ndim == 3:
            v = v.transpose(0, 2, 1)
        mapped[k] = v
    return mapped


def load_vocos_from_torch_safetensors(
    safetensors_path: str | Path,
    *,
    fp16: bool = False,
    q8: bool = False,
    group_size: int = 64,
) -> CausalVocosMLX | CausalWaveNeXtMLX:
    """Load PyTorch v1 or v2 `vocos*` / `wavenext*` safetensors (with metadata config_json) into MLX."""
    import safetensors

    path = Path(safetensors_path)
    with safetensors.safe_open(str(path), framework="numpy") as f:
        meta = f.metadata() or {}
    cfg = json.loads(meta["config_json"]) if "config_json" in meta else {}
    arch = cfg.pop("arch", meta.get("arch", None))
    cfg.pop("sample_rate", None)
    cfg.pop("delay_samples", None)
    cfg.pop("lookahead_frames", None)

    raw = mx.load(str(path))
    mapped = map_torch_vocos_weights(raw)

    if arch is None:
        hop = int(cfg.get("hop_length", 240))
        head_out = int(mapped["head.weight"].shape[0])
        arch = "wavenext" if head_out == hop else "vocos"

    compute_dtype = mx.float16 if (fp16 or q8) else mx.float32
    if arch == "wavenext":
        for k in ("n_fft", "log_mag_min", "log_mag_max", "pre_right_pad", "block_right_pads", "istft_lookahead_hops"):
            cfg.pop(k, None)
        model: CausalVocosMLX | CausalWaveNeXtMLX = CausalWaveNeXtMLX(
            **cfg, compute_dtype=compute_dtype
        )
    elif arch == "vocos":
        model = CausalVocosMLX(**cfg, compute_dtype=compute_dtype)
    else:
        raise ValueError(f"Unsupported vocoder arch: {arch!r}")

    model.load_weights(list(mapped.items()), strict=True)

    if fp16 or q8:
        model.apply(lambda x: x.astype(mx.float16) if x.dtype == mx.float32 else x)
    if q8:
        nn.quantize(
            model,
            group_size=group_size,
            bits=8,
            class_predicate=lambda _, m: isinstance(m, nn.Linear),
        )
    mx.eval(model.parameters())
    return model


load_vocoder_from_torch_safetensors = load_vocos_from_torch_safetensors
