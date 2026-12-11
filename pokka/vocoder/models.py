"""Bounded-lookahead ConvNeXt1d Vocos-iSTFT v2 decoder, Complex MB-STFT discriminator, and Anti-Wrapping Phase loss.

Architecture (default production config: `dim=640, num_layers=10, mult=3`, `~28.6M` params, `~30.6 MB` Q8):
- `pre_conv`: `k=3` with `(left=1, right=1)` at 12.5 Hz (`1` latent frame lookahead = 8 subframes).
- `10` ConvNeXt1d blocks at 100 Hz (`k=7`):
  - First 6 blocks: `(left=5, right=1)` (`R_blocks = 6` subframes right context).
  - Last 4 blocks: `(left=6, right=0)` (strictly causal refinement).
- Centered 4-quarter COLA iSTFT (`n_fft=960, hop_length=240, istft_lookahead_hops=2`, `480` samples).
- Total lookahead budget: `pre_right_pad + floor((7 + R_blocks + istft_lookahead_hops) / 8)`
  = `1 + floor((7 + 6 + 2) / 8) = 1 + 1 = 2` latent frames (`160 ms` acoustic context,
  `+3.6 ms` compute TTFA on Mini 12L / `+7.2 ms` on 421M).
- Exact bit-for-bit offline == streaming parity (`max_abs_err < 1e-5` in FP32), including
  start-of-utterance, arbitrary chunk sizes (`1`, `1+4`, etc.), and EOS flush.
- Setting `pre_right_pad=0, block_right_pads=[0]*L, istft_lookahead_hops=0` reduces identically
  to strictly causal v1 (`lookahead_frames = 0`).
"""

from __future__ import annotations

import math
from dataclasses import dataclass
from typing import Any, Sequence

import numpy as np
import torch
import torch.nn.functional as F
from torch import nn
from torch.nn.utils.parametrizations import weight_norm


# ---------------------------------------------------------------------------
# Lookahead-aware 1D Convolution & ConvNeXt Block
# ---------------------------------------------------------------------------


class LookaheadConv1d(nn.Module):
    """Asymmetric 1D convolution with `(left_pad, right_pad)` and exact streaming + EOS flush.

    Uses the exact same `self.conv` parameter naming as v1 `CausalConv1d` so checkpoints
    map cleanly into MLX (`*.conv.weight`, `*.conv.bias`).
    """

    def __init__(
        self,
        in_channels: int,
        out_channels: int,
        kernel_size: int,
        right_pad: int = 0,
        groups: int = 1,
        bias: bool = True,
    ):
        super().__init__()
        assert kernel_size >= 1
        assert 0 <= right_pad <= kernel_size - 1, (
            f"right_pad={right_pad} must be in [0, {kernel_size - 1}]"
        )
        self.in_channels = in_channels
        self.out_channels = out_channels
        self.kernel_size = kernel_size
        self.right_pad = int(right_pad)
        self.left_pad = int(kernel_size - 1 - right_pad)
        self.groups = groups
        self.conv = nn.Conv1d(
            in_channels,
            out_channels,
            kernel_size=kernel_size,
            groups=groups,
            bias=bias,
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        if self.left_pad > 0 or self.right_pad > 0:
            x = F.pad(x, (self.left_pad, self.right_pad))
        return self.conv(x)

    def step(
        self,
        x: torch.Tensor,
        cache: torch.Tensor | None,
        pending: torch.Tensor | None,
    ) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
        """Stream a `[B, C, M]` chunk.

        Returns `(out [B, C_out, n_out], aligned_in [B, C_in, n_out], new_cache [B, C_in, left_pad], new_pending [B, C_in, <=right_pad])`.
        `aligned_in` is the exact time-aligned input slice corresponding to `out` (for residual blocks).
        """
        B = x.shape[0]
        if cache is None:
            cache = x.new_zeros((B, self.in_channels, self.left_pad))
        if pending is None:
            pending = x.new_zeros((B, self.in_channels, 0))

        buf = torch.cat([pending, x], dim=-1) if pending.shape[-1] > 0 else x
        if self.right_pad == 0:
            if self.left_pad == 0:
                return self.conv(buf), buf, cache, pending
            x_cat = torch.cat([cache, buf], dim=-1)
            out = self.conv(x_cat)
            new_cache = x_cat[:, :, -self.left_pad :]
            return out, buf, new_cache, pending

        n_buf = buf.shape[-1]
        n_out = n_buf - self.right_pad
        if n_out <= 0:
            return (
                x.new_zeros((B, self.out_channels, 0)),
                x.new_zeros((B, self.in_channels, 0)),
                cache,
                buf,
            )

        x_cat = torch.cat([cache, buf], dim=-1) if self.left_pad > 0 else buf
        out = self.conv(x_cat)
        aligned_in = buf[:, :, :n_out]
        new_pending = buf[:, :, n_out:]
        new_cache = (
            x_cat[:, :, n_out : n_out + self.left_pad]
            if self.left_pad > 0
            else cache
        )
        return out, aligned_in, new_cache, new_pending

    def flush(
        self,
        cache: torch.Tensor | None,
        pending: torch.Tensor | None,
    ) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor | None, torch.Tensor | None]:
        """Flush buffered lookahead samples at EOS using exact right zero-padding."""
        if pending is None or pending.shape[-1] == 0 or self.right_pad == 0:
            if cache is not None:
                B = cache.shape[0]
                return (
                    cache.new_zeros((B, self.out_channels, 0)),
                    cache.new_zeros((B, self.in_channels, 0)),
                    cache,
                    pending,
                )
            return None, None, cache, pending  # type: ignore[return-value]

        B = pending.shape[0]
        if cache is None:
            cache = pending.new_zeros((B, self.in_channels, self.left_pad))
        zeros_r = pending.new_zeros((B, self.in_channels, self.right_pad))
        buf = torch.cat([pending, zeros_r], dim=-1)
        x_cat = torch.cat([cache, buf], dim=-1) if self.left_pad > 0 else buf
        out = self.conv(x_cat)
        aligned_in = pending
        n_out = pending.shape[-1]
        new_cache = (
            x_cat[:, :, n_out : n_out + self.left_pad]
            if self.left_pad > 0
            else cache
        )
        empty_pending = pending.new_zeros((B, self.in_channels, 0))
        return out, aligned_in, new_cache, empty_pending


class LookaheadConvNeXtBlock(nn.Module):
    """ConvNeXt1d block with bounded right-lookahead depthwise conv (`[B, T, C]` interface)."""

    def __init__(
        self,
        dim: int,
        intermediate_dim: int,
        kernel_size: int = 7,
        right_pad: int = 0,
        layer_scale_init_value: float = 0.1,
    ):
        super().__init__()
        self.right_pad = int(right_pad)
        self.dwconv = LookaheadConv1d(
            dim, dim, kernel_size=kernel_size, right_pad=right_pad, groups=dim
        )
        self.norm = nn.LayerNorm(dim, eps=1e-6)
        self.pwconv1 = nn.Linear(dim, intermediate_dim)
        self.act = nn.GELU()
        self.pwconv2 = nn.Linear(intermediate_dim, dim)
        self.gamma = nn.Parameter(
            layer_scale_init_value * torch.ones(dim, dtype=torch.float32)
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        residual = x
        h = self.dwconv(x.transpose(1, 2)).transpose(1, 2)
        h = self.norm(h)
        h = self.pwconv2(self.act(self.pwconv1(h)))
        return residual + h * self.gamma

    def step(
        self,
        x: torch.Tensor,
        cache: torch.Tensor | None,
        pending: torch.Tensor | None,
    ) -> tuple[torch.Tensor, torch.Tensor | None, torch.Tensor | None]:
        if x.shape[1] == 0:
            return x, cache, pending
        h_c, res_c, new_cache, new_pending = self.dwconv.step(
            x.transpose(1, 2), cache, pending
        )
        if h_c.shape[-1] == 0:
            return x[:, :0, :], new_cache, new_pending
        h = self.norm(h_c.transpose(1, 2))
        h = self.pwconv2(self.act(self.pwconv1(h)))
        return res_c.transpose(1, 2) + h * self.gamma, new_cache, new_pending

    def flush(
        self,
        cache: torch.Tensor | None,
        pending: torch.Tensor | None,
    ) -> tuple[torch.Tensor | None, torch.Tensor | None, torch.Tensor | None]:
        h_c, res_c, new_cache, new_pending = self.dwconv.flush(cache, pending)
        if h_c is None or h_c.shape[-1] == 0:
            return None, new_cache, new_pending
        h = self.norm(h_c.transpose(1, 2))
        h = self.pwconv2(self.act(self.pwconv1(h)))
        return res_c.transpose(1, 2) + h * self.gamma, new_cache, new_pending


@dataclass
class LookaheadVocoderState:
    pre_cache: torch.Tensor | None
    pre_pending: torch.Tensor | None
    block_caches: list[torch.Tensor | None]
    block_pendings: list[torch.Tensor | None]
    ola_quarters: torch.Tensor | None = None
    istft_dropped: int = 0


def default_block_right_pads(num_layers: int, total_right_subframes: int = 6) -> list[int]:
    """Place 1-subframe lookahead on the first `total_right_subframes` blocks, 0 on the rest."""
    assert 0 <= total_right_subframes <= num_layers, (
        f"total_right_subframes={total_right_subframes} exceeds num_layers={num_layers}"
    )
    return [1 if i < total_right_subframes else 0 for i in range(num_layers)]


def compute_lookahead_frames(
    pre_right_pad: int,
    block_right_pads: Sequence[int],
    istft_lookahead_hops: int,
    upsample_factor: int = 8,
) -> int:
    """Exact latent-frame lookahead required to emit frame `t` with zero future approximation."""
    r_blocks = sum(int(r) for r in block_right_pads)
    subframe_lookahead = (upsample_factor - 1 + r_blocks + int(istft_lookahead_hops)) // upsample_factor
    return int(pre_right_pad) + int(subframe_lookahead)


class LookaheadVocosDecoder(nn.Module):
    """Pokka v5 Vocos v2: Bounded-lookahead ConvNeXt1d + Centered 4-Quarter COLA iSTFT.

    Default production configuration:
    - `dim=640, num_layers=10, mult=3` (`28.60M` params, `~30.6 MB` MLX Q8)
    - `pre_kernel_size=3, pre_right_pad=1`
    - `kernel_size=7, block_right_pads=[1,1,1,1,1,1,0,0,0,0]` (`R_blocks=6`)
    - `n_fft=960, hop_length=240, istft_lookahead_hops=2` (exact centered Hann OLA)
    - Exact total lookahead = `2` latent frames (`160 ms` acoustic context).
    """

    arch = "vocos"

    def __init__(
        self,
        in_dim: int = 32,
        dim: int = 640,
        num_layers: int = 10,
        mult: int = 3,
        pre_kernel_size: int = 3,
        pre_right_pad: int = 1,
        kernel_size: int = 7,
        block_right_pads: Sequence[int] | None = None,
        upsample_factor: int = 8,
        n_fft: int = 960,
        hop_length: int = 240,
        istft_lookahead_hops: int = 2,
        log_mag_min: float = -12.0,
        log_mag_max: float = 6.0,
    ):
        super().__init__()
        assert upsample_factor * hop_length == 1920, (
            f"Expected 1920 samples per 12.5 Hz frame, got {upsample_factor * hop_length}"
        )
        assert n_fft == 4 * hop_length, "Exact 4-quarter COLA requires n_fft == 4 * hop_length"
        assert 0 <= istft_lookahead_hops <= 3, (
            f"istft_lookahead_hops={istft_lookahead_hops} must be in [0, 3]"
        )
        if block_right_pads is None:
            block_right_pads = default_block_right_pads(num_layers, min(6, num_layers))
        block_right_pads = [int(r) for r in block_right_pads]
        assert len(block_right_pads) == num_layers, (
            f"len(block_right_pads)={len(block_right_pads)} != num_layers={num_layers}"
        )

        self.in_dim = int(in_dim)
        self.dim = int(dim)
        self.num_layers = int(num_layers)
        self.mult = int(mult)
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
        self.lookahead_frames = compute_lookahead_frames(
            self.pre_right_pad,
            self.block_right_pads,
            self.istft_lookahead_hops,
            self.upsample_factor,
        )

        self.pre_conv = LookaheadConv1d(
            self.in_dim,
            self.dim,
            kernel_size=self.pre_kernel_size,
            right_pad=self.pre_right_pad,
        )
        self.pre_norm = nn.LayerNorm(self.dim, eps=1e-6)
        self.up_proj = nn.Linear(self.dim, self.dim * self.upsample_factor)
        self.up_norm = nn.LayerNorm(self.dim, eps=1e-6)

        layer_scale = 1.0 / max(1, self.num_layers)
        self.blocks = nn.ModuleList(
            [
                LookaheadConvNeXtBlock(
                    dim=self.dim,
                    intermediate_dim=self.dim * self.mult,
                    kernel_size=self.kernel_size,
                    right_pad=r,
                    layer_scale_init_value=layer_scale,
                )
                for r in self.block_right_pads
            ]
        )
        self.final_norm = nn.LayerNorm(self.dim, eps=1e-6)
        self.head = nn.Linear(self.dim, self.n_fft + 2)

        win = torch.hann_window(self.n_fft, periodic=True, dtype=torch.float32)
        self.register_buffer("window_norm", win / 1.5, persistent=False)
        self._init_weights()

    def _init_weights(self) -> None:
        for m in self.modules():
            if isinstance(m, (nn.Conv1d, nn.Linear)):
                nn.init.trunc_normal_(m.weight, std=0.02)
                if m.bias is not None:
                    nn.init.zeros_(m.bias)

    def config_dict(self) -> dict[str, Any]:
        return {
            "arch": self.arch,
            "in_dim": self.in_dim,
            "dim": self.dim,
            "num_layers": self.num_layers,
            "mult": self.mult,
            "pre_kernel_size": self.pre_kernel_size,
            "pre_right_pad": self.pre_right_pad,
            "kernel_size": self.kernel_size,
            "block_right_pads": list(self.block_right_pads),
            "upsample_factor": self.upsample_factor,
            "n_fft": self.n_fft,
            "hop_length": self.hop_length,
            "istft_lookahead_hops": self.istft_lookahead_hops,
            "lookahead_frames": self.lookahead_frames,
            "log_mag_min": self.log_mag_min,
            "log_mag_max": self.log_mag_max,
            "sample_rate": 24000,
        }

    def init_state(self) -> LookaheadVocoderState:
        return LookaheadVocoderState(
            pre_cache=None,
            pre_pending=None,
            block_caches=[None] * self.num_layers,
            block_pendings=[None] * self.num_layers,
            ola_quarters=None,
            istft_dropped=0,
        )

    def _istft_ola_raw(
        self,
        spec_params: torch.Tensor,
        ola_quarters: torch.Tensor | None,
    ) -> tuple[torch.Tensor, torch.Tensor]:
        B, S, _ = spec_params.shape
        x = spec_params.float()
        log_mag, phase = x.chunk(2, dim=-1)
        mag = torch.exp(log_mag.clamp(min=self.log_mag_min, max=self.log_mag_max))
        spec = torch.complex(mag * torch.cos(phase), mag * torch.sin(phase))
        frames = torch.fft.irfft(spec, n=self.n_fft, dim=-1)
        frames = frames * self.window_norm.to(frames.device, dtype=torch.float32)

        q = frames.reshape(B, S, 4, self.hop_length)
        if ola_quarters is None:
            ola_quarters = q.new_zeros((B, 3, 4, self.hop_length))
        pad_q = torch.cat([ola_quarters, q], dim=1)
        out = (
            pad_q[:, 3 : 3 + S, 0, :]
            + pad_q[:, 2 : 2 + S, 1, :]
            + pad_q[:, 1 : 1 + S, 2, :]
            + pad_q[:, 0 : 0 + S, 3, :]
        ).reshape(B, 1, S * self.hop_length)
        next_ola = pad_q[:, S : S + 3, :, :]
        return out, next_ola

    def _istft_ola_flush_zeros(
        self,
        n_hops: int,
        ola_quarters: torch.Tensor | None,
        batch_size: int,
        device: torch.device,
    ) -> tuple[torch.Tensor, torch.Tensor]:
        if n_hops <= 0:
            if ola_quarters is None:
                ola_quarters = torch.zeros(
                    (batch_size, 3, 4, self.hop_length), device=device, dtype=torch.float32
                )
            return (
                torch.zeros((batch_size, 1, 0), device=device, dtype=torch.float32),
                ola_quarters,
            )
        q = torch.zeros(
            (batch_size, n_hops, 4, self.hop_length), device=device, dtype=torch.float32
        )
        if ola_quarters is None:
            ola_quarters = q.new_zeros((batch_size, 3, 4, self.hop_length))
        pad_q = torch.cat([ola_quarters, q], dim=1)
        out = (
            pad_q[:, 3 : 3 + n_hops, 0, :]
            + pad_q[:, 2 : 2 + n_hops, 1, :]
            + pad_q[:, 1 : 1 + n_hops, 2, :]
            + pad_q[:, 0 : 0 + n_hops, 3, :]
        ).reshape(batch_size, 1, n_hops * self.hop_length)
        next_ola = pad_q[:, n_hops : n_hops + 3, :, :]
        return out, next_ola

    def _trim_istft_startup(
        self, wav: torch.Tensor, dropped: int
    ) -> tuple[torch.Tensor, int]:
        rem = self.istft_lookahead_hops - dropped
        if rem <= 0 or wav.shape[-1] == 0:
            return wav, dropped
        n_hops = wav.shape[-1] // self.hop_length
        to_drop = min(rem, n_hops)
        return wav[:, :, to_drop * self.hop_length :], dropped + to_drop

    def forward(self, z: torch.Tensor) -> torch.Tensor:
        """Offline full-utterance decode: `[B, T, 32]` -> `[B, 1, T * 1920]` (zero-delay aligned)."""
        B, T, _ = z.shape
        h = self.pre_conv(z.transpose(1, 2)).transpose(1, 2)
        h = self.pre_norm(h)
        h = self.up_proj(h).reshape(B, T * self.upsample_factor, self.dim)
        h = self.up_norm(h)
        for blk in self.blocks:
            h = blk(h)
        spec_params = self.head(self.final_norm(h))
        wav, ola = self._istft_ola_raw(spec_params, None)
        if self.istft_lookahead_hops > 0:
            tail, _ = self._istft_ola_flush_zeros(
                self.istft_lookahead_hops, ola, B, wav.device
            )
            wav = torch.cat([wav, tail], dim=-1)
            wav = wav[:, :, self.istft_lookahead_hops * self.hop_length :]
        return wav

    def decode_step(
        self, z_chunk: torch.Tensor, state: LookaheadVocoderState
    ) -> tuple[torch.Tensor, LookaheadVocoderState]:
        """Stateful streaming decode: `[B, M, 32]` -> `[B, 1, emitted_samples]`."""
        B = z_chunk.shape[0]
        h_c, _, next_pre_cache, next_pre_pending = self.pre_conv.step(
            z_chunk.transpose(1, 2), state.pre_cache, state.pre_pending
        )
        if h_c.shape[-1] == 0:
            return (
                z_chunk.new_zeros((B, 1, 0), dtype=torch.float32),
                LookaheadVocoderState(
                    pre_cache=next_pre_cache,
                    pre_pending=next_pre_pending,
                    block_caches=list(state.block_caches),
                    block_pendings=list(state.block_pendings),
                    ola_quarters=state.ola_quarters,
                    istft_dropped=state.istft_dropped,
                ),
            )

        h = self.pre_norm(h_c.transpose(1, 2))
        M_emit = h.shape[1]
        h = self.up_proj(h).reshape(B, M_emit * self.upsample_factor, self.dim)
        h = self.up_norm(h)

        next_caches: list[torch.Tensor | None] = []
        next_pendings: list[torch.Tensor | None] = []
        for blk, c, p in zip(self.blocks, state.block_caches, state.block_pendings):
            h, nc, np_ = blk.step(h, c, p)
            next_caches.append(nc)
            next_pendings.append(np_)

        if h.shape[1] == 0:
            return (
                z_chunk.new_zeros((B, 1, 0), dtype=torch.float32),
                LookaheadVocoderState(
                    pre_cache=next_pre_cache,
                    pre_pending=next_pre_pending,
                    block_caches=next_caches,
                    block_pendings=next_pendings,
                    ola_quarters=state.ola_quarters,
                    istft_dropped=state.istft_dropped,
                ),
            )

        spec_params = self.head(self.final_norm(h))
        wav, next_ola = self._istft_ola_raw(spec_params, state.ola_quarters)
        wav, next_dropped = self._trim_istft_startup(wav, state.istft_dropped)
        return wav, LookaheadVocoderState(
            pre_cache=next_pre_cache,
            pre_pending=next_pre_pending,
            block_caches=next_caches,
            block_pendings=next_pendings,
            ola_quarters=next_ola,
            istft_dropped=next_dropped,
        )

    def flush(
        self, state: LookaheadVocoderState
    ) -> tuple[torch.Tensor, LookaheadVocoderState]:
        """Flush all bounded lookahead buffers at EOS for bit-exact parity with offline `forward`."""
        ref_t = state.pre_cache if state.pre_cache is not None else state.pre_pending
        if ref_t is None:
            for c in state.block_caches:
                if c is not None:
                    ref_t = c
                    break
        if ref_t is None:
            if state.ola_quarters is not None:
                ref_t = state.ola_quarters
            else:
                return torch.zeros((1, 1, 0), dtype=torch.float32), self.init_state()

        B = ref_t.shape[0]
        device = ref_t.device
        dtype = ref_t.dtype

        # 1. Flush pre_conv lookahead
        h_c, _, next_pre_cache, next_pre_pending = self.pre_conv.flush(
            state.pre_cache, state.pre_pending
        )
        if h_c is not None and h_c.shape[-1] > 0:
            h = self.pre_norm(h_c.transpose(1, 2))
            M_emit = h.shape[1]
            h = self.up_proj(h).reshape(B, M_emit * self.upsample_factor, self.dim)
            h = self.up_norm(h)
        else:
            h = torch.zeros((B, 0, self.dim), device=device, dtype=dtype)

        # 2. Propagate flushed frames through each block, then flush each block's own lookahead
        next_caches: list[torch.Tensor | None] = []
        next_pendings: list[torch.Tensor | None] = []
        for blk, c, p in zip(self.blocks, state.block_caches, state.block_pendings):
            parts = []
            if h.shape[1] > 0:
                h_step, c, p = blk.step(h, c, p)
                if h_step.shape[1] > 0:
                    parts.append(h_step)
            h_flush, c, p = blk.flush(c, p)
            if h_flush is not None and h_flush.shape[1] > 0:
                parts.append(h_flush)
            h = torch.cat(parts, dim=1) if parts else torch.zeros((B, 0, self.dim), device=device, dtype=dtype)
            next_caches.append(c)
            next_pendings.append(p)

        # 3. Head + iSTFT OLA + iSTFT tail zero-flush
        wav_parts = []
        ola = state.ola_quarters
        dropped = state.istft_dropped
        if h.shape[1] > 0:
            spec_params = self.head(self.final_norm(h))
            w_main, ola = self._istft_ola_raw(spec_params, ola)
            w_main, dropped = self._trim_istft_startup(w_main, dropped)
            if w_main.shape[-1] > 0:
                wav_parts.append(w_main)

        if self.istft_lookahead_hops > 0:
            w_tail, ola = self._istft_ola_flush_zeros(
                self.istft_lookahead_hops, ola, B, device
            )
            w_tail, dropped = self._trim_istft_startup(w_tail, dropped)
            if w_tail.shape[-1] > 0:
                wav_parts.append(w_tail)

        wav = (
            torch.cat(wav_parts, dim=-1)
            if wav_parts
            else torch.zeros((B, 1, 0), device=device, dtype=torch.float32)
        )
        return wav, LookaheadVocoderState(
            pre_cache=next_pre_cache,
            pre_pending=next_pre_pending,
            block_caches=next_caches,
            block_pendings=next_pendings,
            ola_quarters=ola,
            istft_dropped=dropped,
        )


def build_vocoder_v2(**kwargs: Any) -> LookaheadVocosDecoder:
    """Instantiate `LookaheadVocosDecoder` from a config dict (ignoring metadata-only keys)."""
    cfg = dict(kwargs)
    for k in ("arch", "sample_rate", "delay_samples", "lookahead_frames"):
        cfg.pop(k, None)
    return LookaheadVocosDecoder(**cfg)


# ---------------------------------------------------------------------------
# Diagnostics: 100 Hz / 200 Hz hop-boundary envelope modulation metric
# ---------------------------------------------------------------------------


def compute_hop_ripple(wav: np.ndarray, sr: int = 24000) -> dict[str, float]:
    """Measure 100 Hz and 200 Hz amplitude-envelope modulation (hop-boundary buzz/clicks)."""
    x = np.asarray(wav, dtype=np.float64).reshape(-1)
    if len(x) < sr // 4:
        return {
            "ripple_100hz": 0.0,
            "ripple_200hz": 0.0,
            "ratio_100hz": 1.0,
            "ratio_200hz": 1.0,
        }
    margin = min(2400, len(x) // 10)
    if len(x) > 2 * margin + 4096:
        x = x[margin:-margin]
    env = np.abs(x)
    env_mean = float(env.mean())
    if env_mean < 1e-8:
        return {
            "ripple_100hz": 0.0,
            "ripple_200hz": 0.0,
            "ratio_100hz": 1.0,
            "ratio_200hz": 1.0,
        }
    env_ac = (env - env_mean) / (env_mean + 1e-12)
    win = np.hanning(len(env_ac))
    spec = np.abs(np.fft.rfft(env_ac * win)) / (win.sum() / 2.0 + 1e-12)
    freqs = np.fft.rfftfreq(len(env_ac), d=1.0 / sr)

    def _band_stats(target_hz: float) -> tuple[float, float]:
        pk_mask = (freqs >= target_hz - 1.0) & (freqs <= target_hz + 1.0)
        bg_mask = (
            (freqs >= target_hz - 20.0)
            & (freqs <= target_hz + 20.0)
            & ((freqs < target_hz - 3.0) | (freqs > target_hz + 3.0))
        )
        pk = float(spec[pk_mask].max()) if pk_mask.any() else 0.0
        bg = float(np.median(spec[bg_mask])) if bg_mask.any() else 1e-9
        return pk, pk / max(bg, 1e-9)

    r100, rat100 = _band_stats(100.0)
    r200, rat200 = _band_stats(200.0)
    return {
        "ripple_100hz": r100,
        "ripple_200hz": r200,
        "ratio_100hz": rat100,
        "ratio_200hz": rat200,
    }


# ---------------------------------------------------------------------------
# Losses: Multi-Scale Mel L1 + MR-STFT + Anti-Wrapping Phase Loss (APNet2/FreeV)
# ---------------------------------------------------------------------------


def _hz_to_mel_slaney(freq: torch.Tensor) -> torch.Tensor:
    f_sp = 200.0 / 3.0
    min_log_hz = 1000.0
    min_log_mel = min_log_hz / f_sp
    logstep = math.log(6.4) / 27.0
    return torch.where(
        freq >= min_log_hz,
        min_log_mel + torch.log(freq.clamp(min=min_log_hz) / min_log_hz) / logstep,
        freq / f_sp,
    )


def _mel_to_hz_slaney(mels: torch.Tensor) -> torch.Tensor:
    f_sp = 200.0 / 3.0
    min_log_hz = 1000.0
    min_log_mel = min_log_hz / f_sp
    logstep = math.log(6.4) / 27.0
    return torch.where(
        mels >= min_log_mel,
        min_log_hz * torch.exp(logstep * (mels - min_log_mel)),
        f_sp * mels,
    )


def build_mel_filterbank(
    sample_rate: int,
    n_fft: int,
    n_mels: int,
    fmin: float = 0.0,
    fmax: float | None = None,
) -> torch.Tensor:
    if fmax is None:
        fmax = sample_rate / 2.0
    n_freqs = n_fft // 2 + 1
    all_freqs = torch.linspace(0.0, sample_rate / 2.0, n_freqs)
    m_min = _hz_to_mel_slaney(torch.tensor(fmin))
    m_max = _hz_to_mel_slaney(torch.tensor(fmax))
    m_pts = torch.linspace(float(m_min), float(m_max), n_mels + 2)
    f_pts = _mel_to_hz_slaney(m_pts)
    f_diff = f_pts[1:] - f_pts[:-1]
    slopes = f_pts.unsqueeze(0) - all_freqs.unsqueeze(1)
    down_slopes = (-slopes[:, :-2]) / f_diff[:-1].unsqueeze(0)
    up_slopes = slopes[:, 2:] / f_diff[1:].unsqueeze(0)
    fb = torch.clamp(torch.minimum(down_slopes, up_slopes), min=0.0)
    enorm = 2.0 / (f_pts[2 : n_mels + 2] - f_pts[:n_mels])
    fb = fb * enorm.unsqueeze(0)
    return fb.transpose(0, 1).contiguous()


class MultiScaleMelLoss(nn.Module):
    """Multi-scale log-Mel L1 reconstruction loss (BigVGAN / Vocos)."""

    def __init__(
        self,
        sample_rate: int = 24000,
        fft_sizes: tuple[int, ...] = (256, 512, 1024, 2048),
        n_mels: tuple[int, ...] = (32, 64, 100, 128),
    ):
        super().__init__()
        self.fft_sizes = fft_sizes
        self.hop_sizes = tuple(n // 4 for n in fft_sizes)
        for i, (n_fft, nm) in enumerate(zip(fft_sizes, n_mels)):
            self.register_buffer(
                f"win_{i}", torch.hann_window(n_fft, periodic=True), persistent=False
            )
            self.register_buffer(
                f"fb_{i}",
                build_mel_filterbank(sample_rate, n_fft, nm, fmin=0.0, fmax=sample_rate / 2.0),
                persistent=False,
            )

    def _log_mel(self, y: torch.Tensor, idx: int) -> torch.Tensor:
        n_fft = self.fft_sizes[idx]
        hop = self.hop_sizes[idx]
        win = getattr(self, f"win_{idx}")
        fb = getattr(self, f"fb_{idx}")
        spec = torch.stft(
            y.float(),
            n_fft=n_fft,
            hop_length=hop,
            win_length=n_fft,
            window=win,
            center=True,
            pad_mode="reflect",
            return_complex=True,
        )
        mag = torch.sqrt(spec.real.square() + spec.imag.square() + 1e-7)
        mel = torch.matmul(fb, mag)
        return torch.log(mel.clamp(min=1e-5))

    def forward(self, y_hat: torch.Tensor, y: torch.Tensor) -> torch.Tensor:
        if y_hat.ndim == 3:
            y_hat = y_hat.squeeze(1)
        if y.ndim == 3:
            y = y.squeeze(1)
        total = y_hat.new_zeros((), dtype=torch.float32)
        for i in range(len(self.fft_sizes)):
            total = total + F.l1_loss(self._log_mel(y_hat, i), self._log_mel(y, i))
        return total / len(self.fft_sizes)


class MultiResolutionSTFTLoss(nn.Module):
    """Multi-resolution spectral convergence + log-magnitude L1 loss."""

    def __init__(self, fft_sizes: tuple[int, ...] = (512, 1024, 2048)):
        super().__init__()
        self.fft_sizes = fft_sizes
        self.hop_sizes = tuple(n // 4 for n in fft_sizes)
        for i, n_fft in enumerate(fft_sizes):
            self.register_buffer(
                f"win_{i}", torch.hann_window(n_fft, periodic=True), persistent=False
            )

    def forward(self, y_hat: torch.Tensor, y: torch.Tensor) -> torch.Tensor:
        if y_hat.ndim == 3:
            y_hat = y_hat.squeeze(1)
        if y.ndim == 3:
            y = y.squeeze(1)
        total = y_hat.new_zeros((), dtype=torch.float32)
        for i, (n_fft, hop) in enumerate(zip(self.fft_sizes, self.hop_sizes)):
            win = getattr(self, f"win_{i}")
            sh = torch.stft(
                y_hat.float(),
                n_fft=n_fft,
                hop_length=hop,
                win_length=n_fft,
                window=win,
                center=True,
                return_complex=True,
            )
            sr = torch.stft(
                y.float(),
                n_fft=n_fft,
                hop_length=hop,
                win_length=n_fft,
                window=win,
                center=True,
                return_complex=True,
            )
            mh = torch.sqrt(sh.real.square() + sh.imag.square() + 1e-7)
            mr = torch.sqrt(sr.real.square() + sr.imag.square() + 1e-7)
            sc = torch.linalg.vector_norm(mr - mh, dim=(1, 2)) / (
                torch.linalg.vector_norm(mr, dim=(1, 2)) + 1e-6
            )
            log_l1 = F.l1_loss(torch.log(mh.clamp(min=1e-5)), torch.log(mr.clamp(min=1e-5)))
            total = total + sc.mean() + log_l1
        return total / len(self.fft_sizes)


class _SafeAtan2(torch.autograd.Function):
    """Exact `atan2(imag, real)` forward with singularity-free gradient in silent STFT bins."""

    @staticmethod
    def forward(ctx, imag: torch.Tensor, real: torch.Tensor, eps: float = 1e-4) -> torch.Tensor:
        ctx.save_for_backward(imag, real)
        ctx.eps = float(eps)
        return torch.atan2(imag, real)

    @staticmethod
    def backward(ctx, grad_output: torch.Tensor):
        imag, real = ctx.saved_tensors
        denom = real.square() + imag.square() + (ctx.eps * ctx.eps)
        grad_imag = grad_output * real / denom
        grad_real = -grad_output * imag / denom
        return grad_imag, grad_real, None


def safe_atan2(imag: torch.Tensor, real: torch.Tensor, eps: float = 1e-4) -> torch.Tensor:
    return _SafeAtan2.apply(imag, real, eps)


def anti_wrapping_distance(x: torch.Tensor) -> torch.Tensor:
    """Anti-wrapping L1 distance `|x - 2*pi * round(x / 2*pi)|` in `[0, pi]`."""
    two_pi = 2.0 * math.pi
    return torch.abs(x - two_pi * torch.round(x / two_pi))


class AntiWrappingPhaseLoss(nn.Module):
    """APNet2 / FreeV anti-wrapping phase loss: Instantaneous Phase + Group Delay + IAF.

    Weighted softly by target STFT magnitude so silent bins do not inject random phase noise,
    and computed via singularity-free `safe_atan2` so silence never produces NaN gradients.
    """

    def __init__(
        self,
        fft_sizes: tuple[int, ...] = (512, 960, 1024),
        hop_sizes: tuple[int, ...] = (128, 240, 256),
        mag_floor: float = 1e-3,
    ):
        super().__init__()
        assert len(fft_sizes) == len(hop_sizes)
        self.fft_sizes = fft_sizes
        self.hop_sizes = hop_sizes
        self.mag_floor = float(mag_floor)
        for i, n_fft in enumerate(fft_sizes):
            self.register_buffer(
                f"win_{i}", torch.hann_window(n_fft, periodic=True), persistent=False
            )

    def forward(self, y_hat: torch.Tensor, y: torch.Tensor) -> torch.Tensor:
        if y_hat.ndim == 3:
            y_hat = y_hat.squeeze(1)
        if y.ndim == 3:
            y = y.squeeze(1)
        total = y_hat.new_zeros((), dtype=torch.float32)
        for i, (n_fft, hop) in enumerate(zip(self.fft_sizes, self.hop_sizes)):
            win = getattr(self, f"win_{i}")
            sh = torch.stft(
                y_hat.float(),
                n_fft=n_fft,
                hop_length=hop,
                win_length=n_fft,
                window=win,
                center=True,
                return_complex=True,
            )
            sr = torch.stft(
                y.float(),
                n_fft=n_fft,
                hop_length=hop,
                win_length=n_fft,
                window=win,
                center=True,
                return_complex=True,
            )
            ph = safe_atan2(sh.imag, sh.real)
            pr = torch.atan2(sr.imag, sr.real)

            # Soft magnitude weight: ~1 on active harmonics/speech, ~0 on silence
            mag_r = torch.sqrt(sr.real.square() + sr.imag.square() + 1e-10)
            w = mag_r / (mag_r + self.mag_floor)

            # 1. Instantaneous phase (IP)
            l_ip = (w * anti_wrapping_distance(ph - pr)).sum() / (w.sum() + 1e-6)

            # 2. Group delay (GD: frequency-axis difference)
            gd_h = ph[:, 1:, :] - ph[:, :-1, :]
            gd_r = pr[:, 1:, :] - pr[:, :-1, :]
            w_gd = torch.minimum(w[:, 1:, :], w[:, :-1, :])
            l_gd = (w_gd * anti_wrapping_distance(gd_h - gd_r)).sum() / (w_gd.sum() + 1e-6)

            # 3. Instantaneous angular frequency (IAF: time-axis difference)
            iaf_h = ph[:, :, 1:] - ph[:, :, :-1]
            iaf_r = pr[:, :, 1:] - pr[:, :, :-1]
            w_iaf = torch.minimum(w[:, :, 1:], w[:, :, :-1])
            l_iaf = (w_iaf * anti_wrapping_distance(iaf_h - iaf_r)).sum() / (w_iaf.sum() + 1e-6)

            total = total + (0.5 * l_ip + l_gd + l_iaf)
        return total / len(self.fft_sizes)


# ---------------------------------------------------------------------------
# Discriminators: MPD (HiFi-GAN) + Complex Multi-Band Multi-Scale STFT (DAC/EnCodec)
# ---------------------------------------------------------------------------


class PeriodDiscriminator(nn.Module):
    def __init__(self, period: int, kernel_size: int = 5, stride: int = 3):
        super().__init__()
        self.period = period
        pad = (kernel_size - 1) // 2
        self.convs = nn.ModuleList(
            [
                weight_norm(nn.Conv2d(1, 32, (kernel_size, 1), (stride, 1), (pad, 0))),
                weight_norm(nn.Conv2d(32, 128, (kernel_size, 1), (stride, 1), (pad, 0))),
                weight_norm(nn.Conv2d(128, 512, (kernel_size, 1), (stride, 1), (pad, 0))),
                weight_norm(nn.Conv2d(512, 1024, (kernel_size, 1), (stride, 1), (pad, 0))),
                weight_norm(nn.Conv2d(1024, 1024, (kernel_size, 1), 1, (2, 0))),
            ]
        )
        self.conv_post = weight_norm(nn.Conv2d(1024, 1, (3, 1), 1, (1, 0)))

    def forward(self, x: torch.Tensor) -> tuple[torch.Tensor, list[torch.Tensor]]:
        B, C, T = x.shape
        if T % self.period != 0:
            n_pad = self.period - (T % self.period)
            x = F.pad(x, (0, n_pad), mode="reflect")
            T = T + n_pad
        x = x.reshape(B, C, T // self.period, self.period)
        fmap: list[torch.Tensor] = []
        for conv in self.convs:
            x = F.leaky_relu(conv(x), 0.1)
            fmap.append(x)
        x = self.conv_post(x)
        fmap.append(x)
        return x.flatten(1), fmap


class MultiPeriodDiscriminator(nn.Module):
    def __init__(self, periods: tuple[int, ...] = (2, 3, 5, 7, 11)):
        super().__init__()
        self.discriminators = nn.ModuleList([PeriodDiscriminator(p) for p in periods])

    def forward(
        self, y: torch.Tensor, y_hat: torch.Tensor
    ) -> tuple[list[torch.Tensor], list[torch.Tensor], list[list[torch.Tensor]], list[list[torch.Tensor]]]:
        y_rs, y_gs, fmap_rs, fmap_gs = [], [], [], []
        for d in self.discriminators:
            yr, fr = d(y)
            yg, fg = d(y_hat)
            y_rs.append(yr)
            y_gs.append(yg)
            fmap_rs.append(fr)
            fmap_gs.append(fg)
        return y_rs, y_gs, fmap_rs, fmap_gs


class ComplexBandSTFTDiscriminator(nn.Module):
    """Single-scale Complex Multi-Band 2D STFT discriminator (real + imag, DAC-style).

    Splits the complex STFT (`[B, 2, T, F]`) into perceptual frequency bands, processes each
    band with a dedicated 2D conv tower, then concatenates along frequency before `conv_post`.
    Direct `[real, imag]` input enforces both phase coherence and crisp high-frequency sibilants.
    """

    def __init__(
        self,
        n_fft: int,
        hop_length: int,
        win_length: int,
        bands: tuple[tuple[float, float], ...] = (
            (0.0, 0.1),
            (0.1, 0.25),
            (0.25, 0.5),
            (0.5, 0.75),
            (0.75, 1.0),
        ),
        channels: int = 32,
    ):
        super().__init__()
        self.n_fft = n_fft
        self.hop_length = hop_length
        self.win_length = win_length
        self.register_buffer(
            "window", torch.hann_window(win_length, periodic=True), persistent=False
        )
        n_bins = n_fft // 2 + 1
        self.band_slices: list[tuple[int, int]] = []
        for lo, hi in bands:
            s0 = int(round(lo * n_bins))
            s1 = int(round(hi * n_bins))
            s1 = max(s0 + 1, min(n_bins, s1))
            self.band_slices.append((s0, s1))

        self.band_convs = nn.ModuleList(
            [
                nn.ModuleList(
                    [
                        weight_norm(nn.Conv2d(2, channels, (3, 9), (1, 1), (1, 4))),
                        weight_norm(nn.Conv2d(channels, channels, (3, 9), (1, 2), (1, 4))),
                        weight_norm(nn.Conv2d(channels, channels, (3, 9), (1, 2), (1, 4))),
                        weight_norm(nn.Conv2d(channels, channels, (3, 9), (1, 2), (1, 4))),
                        weight_norm(nn.Conv2d(channels, channels, (3, 3), (1, 1), (1, 1))),
                    ]
                )
                for _ in self.band_slices
            ]
        )
        self.conv_post = weight_norm(nn.Conv2d(channels, 1, (3, 3), (1, 1), (1, 1)))

    def _complex_spec(self, x: torch.Tensor) -> torch.Tensor:
        spec = torch.stft(
            x.squeeze(1).float(),
            n_fft=self.n_fft,
            hop_length=self.hop_length,
            win_length=self.win_length,
            window=self.window,
            center=True,
            normalized=True,
            return_complex=True,
        )
        # [B, F, T] -> [B, 2, T, F]
        ri = torch.stack([spec.real, spec.imag], dim=1).transpose(2, 3).contiguous()
        return ri.to(x.dtype)

    def forward(self, x: torch.Tensor) -> tuple[torch.Tensor, list[torch.Tensor]]:
        ri = self._complex_spec(x)
        fmap: list[torch.Tensor] = []
        band_outs: list[torch.Tensor] = []
        for (s0, s1), convs in zip(self.band_slices, self.band_convs):
            h = ri[:, :, :, s0:s1]
            for conv in convs:
                h = F.leaky_relu(conv(h), 0.1)
                fmap.append(h)
            band_outs.append(h)
        h_cat = torch.cat(band_outs, dim=-1)
        logits = self.conv_post(h_cat)
        fmap.append(logits)
        return logits.flatten(1), fmap


class MultiScaleComplexSTFTDiscriminator(nn.Module):
    """4-scale Complex Multi-Band STFT Discriminator `(256, 512, 1024, 2048)` at 24 kHz."""

    def __init__(
        self,
        resolutions: tuple[tuple[int, int, int], ...] = (
            (256, 64, 256),
            (512, 128, 512),
            (1024, 256, 1024),
            (2048, 512, 2048),
        ),
        channels: int = 32,
    ):
        super().__init__()
        discs = []
        for n_fft, hop, win in resolutions:
            bands = (
                ((0.0, 0.25), (0.25, 0.5), (0.5, 1.0))
                if n_fft <= 256
                else ((0.0, 0.1), (0.1, 0.25), (0.25, 0.5), (0.5, 0.75), (0.75, 1.0))
            )
            discs.append(
                ComplexBandSTFTDiscriminator(
                    n_fft=n_fft,
                    hop_length=hop,
                    win_length=win,
                    bands=bands,
                    channels=channels,
                )
            )
        self.discriminators = nn.ModuleList(discs)

    def forward(
        self, y: torch.Tensor, y_hat: torch.Tensor
    ) -> tuple[list[torch.Tensor], list[torch.Tensor], list[list[torch.Tensor]], list[list[torch.Tensor]]]:
        y_rs, y_gs, fmap_rs, fmap_gs = [], [], [], []
        for d in self.discriminators:
            yr, fr = d(y)
            yg, fg = d(y_hat)
            y_rs.append(yr)
            y_gs.append(yg)
            fmap_rs.append(fr)
            fmap_gs.append(fg)
        return y_rs, y_gs, fmap_rs, fmap_gs


class VocosV2Discriminator(nn.Module):
    """Combined MPD (5 periods) + Complex Multi-Band STFT (4 scales) discriminator."""

    def __init__(self, stft_channels: int = 32):
        super().__init__()
        self.mpd = MultiPeriodDiscriminator(periods=(2, 3, 5, 7, 11))
        self.mb_stft = MultiScaleComplexSTFTDiscriminator(channels=stft_channels)

    def forward(
        self, y: torch.Tensor, y_hat: torch.Tensor
    ) -> tuple[list[torch.Tensor], list[torch.Tensor], list[list[torch.Tensor]], list[list[torch.Tensor]]]:
        yr1, yg1, fr1, fg1 = self.mpd(y, y_hat)
        yr2, yg2, fr2, fg2 = self.mb_stft(y, y_hat)
        return yr1 + yr2, yg1 + yg2, fr1 + fr2, fg1 + fg2


def hinge_disc_loss(
    y_rs: list[torch.Tensor], y_gs: list[torch.Tensor]
) -> torch.Tensor:
    loss = y_rs[0].new_zeros((), dtype=torch.float32)
    for dr, dg in zip(y_rs, y_gs):
        loss = loss + F.relu(1.0 - dr.float()).mean() + F.relu(1.0 + dg.float()).mean()
    return loss


def hinge_gen_loss(y_gs: list[torch.Tensor]) -> torch.Tensor:
    loss = y_gs[0].new_zeros((), dtype=torch.float32)
    for dg in y_gs:
        loss = loss + F.relu(1.0 - dg.float()).mean()
    return loss


def feature_matching_loss(
    fmap_rs: list[list[torch.Tensor]], fmap_gs: list[list[torch.Tensor]]
) -> torch.Tensor:
    """Layer-normalized feature matching loss so multi-band STFT and MPD contribute equally."""
    loss = fmap_rs[0][0].new_zeros((), dtype=torch.float32)
    for frs, fgs in zip(fmap_rs, fmap_gs):
        sub_loss = fmap_rs[0][0].new_zeros((), dtype=torch.float32)
        for fr, fg in zip(frs, fgs):
            sub_loss = sub_loss + F.l1_loss(fg.float(), fr.detach().float())
        loss = loss + (sub_loss / max(1, len(frs)))
    return loss
