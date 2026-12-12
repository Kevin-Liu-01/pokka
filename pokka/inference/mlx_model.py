"""Pokka-Mini (K>=1 multi-frame OR K=1 v4-distilled with z_proj + buffered chunked Mimi) in MLX.

Supports fp32, fp16, q8, and q4 selective quantization with:
- Optional `z_proj` (`d_model -> z_dim`) for depth+width distilled students using Pokka v4's frozen head
- Compiled batched B=2 CFG decoding (`cfg_coef > 1.0`)
- Compiled single-pass B=1 decoding (`cfg_coef == 1.0`, e.g. v4-distilled or self-CFG-distilled)
- Single-call chunked Mimi decoding (native K-frame OR buffered `mimi_chunk_frames` for K=1, FP32 or FP16)
"""

from __future__ import annotations

import json
import re
import shutil
import sys
import time
from functools import lru_cache, partial
from pathlib import Path
from typing import Any, Callable, Iterator

import mlx.core as mx
import mlx.nn as nn
import numpy as np
from mlx.utils import tree_flatten

_MLX_AUDIO_ROOT = Path(__file__).resolve().parent.parent / "external" / "mlx-audio"
if _MLX_AUDIO_ROOT.exists() and str(_MLX_AUDIO_ROOT) not in sys.path:
    sys.path.insert(0, str(_MLX_AUDIO_ROOT))

from mlx_audio.tts.models.pocket_tts.flow_lm import lsd_decode  # noqa: E402
from mlx_audio.tts.models.pocket_tts.mlp import SimpleMLPAdaLN  # noqa: E402

from pokka.inference.mlx_backbone import (  # noqa: E402
    MimiEncoderOnlyMLX,
    RMSNorm,
    V4Conditioner,
    V4Transformer,
    _refresh_convtr_caches,
    build_v4_mimi,
    map_torch_v4_weights,
)
from pokka.inference.mlx_vocos import (  # noqa: E402
    CausalVocosMLX,
    CausalWaveNeXtMLX,
    load_vocos_from_torch_safetensors,
)

_MIMI_DECODER_PREFIXES = (
    "mimi.decoder.",
    "mimi.decoder_transformer.",
    "mimi.upsample.",
    "mimi.quantizer.",
)

_ABBREV_RE = re.compile(
    r"(?:^|[\s(\[\"“‘])(?:Mr|Mrs|Ms|Dr|Prof|Sr|Jr|St|Mt|vs|etc|Inc|Ltd|Co|No|Fig|Vol|Ch|Sec|pp|p|e\.g|i\.e|U\.S|U\.K|Jan|Feb|Mar|Apr|Aug|Sept|Sep|Oct|Nov|Dec|[A-Z])\.$"
)
_CJK_SENT_RE = re.compile(r"(?<=[。！？؟।۔])(?:[”’」』\"')\]])*\s*")
_LATIN_SENT_RE = re.compile(r"(?<=[.!?])(?:[\"”’')\]])*\s+")
_CLAUSE_RE = re.compile(r"(?:(?<=[;:,—–])\s+|(?<=[、，؛])\s*)")


def _split_sentences(paragraph: str) -> list[str]:
    """Split a single paragraph into natural sentences without breaking abbreviations or decimals."""
    text = paragraph.strip()
    if not text:
        return []
    # First split on CJK/Arabic/Indic sentence terminators (which need no trailing space)
    rough: list[str] = []
    for piece in _CJK_SENT_RE.split(text):
        piece = piece.strip()
        if not piece:
            continue
        # Now split on Latin/Cyrillic sentence punctuation followed by whitespace, protecting abbreviations
        parts = _LATIN_SENT_RE.split(piece)
        cur = ""
        for part in parts:
            if not cur:
                cur = part
            elif _ABBREV_RE.search(cur):
                cur = f"{cur} {part}"
            else:
                rough.append(cur.strip())
                cur = part
        if cur.strip():
            rough.append(cur.strip())
    return rough


def _split_long_unit(
    unit: str,
    encode_fn: Callable[[str], list[int] | np.ndarray],
    max_tokens: int,
) -> list[str]:
    """Split a single over-long sentence at clause boundaries, falling back to word/char splits."""
    if len(encode_fn(unit)) <= max_tokens:
        return [unit]
    clauses = [c.strip() for c in _CLAUSE_RE.split(unit) if c.strip()]
    if len(clauses) > 1:
        packed: list[str] = []
        cur = ""
        for cl in clauses:
            cand = f"{cur} {cl}".strip() if cur else cl
            if cur and len(encode_fn(cand)) > max_tokens:
                packed.append(cur)
                cur = cl
            else:
                cur = cand
        if cur:
            packed.append(cur)
        out: list[str] = []
        for p in packed:
            if len(encode_fn(p)) <= max_tokens:
                out.append(p)
            else:
                out.extend(_split_by_words_or_chars(p, encode_fn, max_tokens))
        return out
    return _split_by_words_or_chars(unit, encode_fn, max_tokens)


def _split_by_words_or_chars(
    text: str,
    encode_fn: Callable[[str], list[int] | np.ndarray],
    max_tokens: int,
) -> list[str]:
    words = text.split()
    if len(words) > 1:
        out: list[str] = []
        cur = ""
        for w in words:
            cand = f"{cur} {w}".strip() if cur else w
            if cur and len(encode_fn(cand)) > max_tokens:
                out.append(cur)
                cur = w
            else:
                cur = cand
        if cur:
            out.append(cur)
        return out
    # Space-less script (CJK / Thai) hard fallback
    out = []
    cur = ""
    for ch in text:
        cand = cur + ch
        if cur and len(encode_fn(cand)) > max_tokens:
            out.append(cur)
            cur = ch
        else:
            cur = cand
    if cur:
        out.append(cur)
    return out


def split_text_for_tts(
    text: str,
    encode_fn: Callable[[str], list[int] | np.ndarray],
    *,
    max_tokens: int = 280,
    split_by_sentence: bool = True,
    min_tokens_per_chunk: int = 25,
) -> list[tuple[str, bool]]:
    """Split arbitrary-length text into natural <=`max_tokens` chunks for skip-free streaming TTS.

    Returns list of `(chunk_text, is_paragraph_end)` pairs. When `split_by_sentence=True`
    (default), keeps one sentence per chunk — only merging short fragments/interjections below
    `min_tokens_per_chunk` (e.g. "Hi.", "Yes.") — so the model avoids short-chunk EOS repetitions,
    stays in its single-sentence training distribution, avoids multi-sentence pause drift/stalls,
    and minimizes TTFA.
    """
    paragraphs = [p.strip() for p in re.split(r"\n\s*\n+|\n+", text) if p.strip()]
    chunks: list[tuple[str, bool]] = []
    for p_idx, para in enumerate(paragraphs):
        is_last_para = p_idx == len(paragraphs) - 1
        units: list[str] = []
        for sent in _split_sentences(para):
            units.extend(_split_long_unit(sent, encode_fn, max_tokens))
        if not units:
            continue
        para_chunks: list[str] = []
        if split_by_sentence:
            cur = ""
            for u in units:
                if not cur:
                    cur = u
                elif len(encode_fn(cur)) < min_tokens_per_chunk:
                    cand = f"{cur} {u}"
                    if len(encode_fn(cand)) <= max_tokens:
                        cur = cand
                    else:
                        para_chunks.append(cur)
                        cur = u
                else:
                    para_chunks.append(cur)
                    cur = u
            if cur:
                if (
                    para_chunks
                    and len(encode_fn(cur)) < min_tokens_per_chunk
                    and len(encode_fn(f"{para_chunks[-1]} {cur}")) <= max_tokens
                ):
                    para_chunks[-1] = f"{para_chunks[-1]} {cur}"
                else:
                    para_chunks.append(cur)
        else:
            cur = ""
            for u in units:
                cand = f"{cur} {u}".strip() if cur else u
                if cur and len(encode_fn(cand)) > max_tokens:
                    para_chunks.append(cur)
                    cur = u
                else:
                    cur = cand
            if cur:
                para_chunks.append(cur)
        for c_idx, c_text in enumerate(para_chunks):
            is_para_end = (c_idx == len(para_chunks) - 1) and not is_last_para
            chunks.append((c_text, is_para_end))
    return chunks


def _trim_chunk_silence(
    pcm: np.ndarray,
    *,
    sample_rate: int = 24000,
    abs_threshold: float = 0.005,
    rel_threshold: float = 0.015,
    lead_pad_ms: float = 30.0,
    trail_pad_ms: float = 50.0,
    hop_ms: float = 10.0,
) -> np.ndarray:
    """Trim dead leading and trailing silence from a synthesized chunk while preserving soft edges."""
    n = len(pcm)
    hop = max(1, round(sample_rate * hop_ms / 1000.0))
    n_frames = n // hop
    if n_frames == 0:
        return pcm
    framed = pcm[: n_frames * hop].reshape(n_frames, hop)
    rms = np.sqrt(np.mean(framed * framed, axis=1))
    peak = float(rms.max())
    thr = max(abs_threshold, peak * rel_threshold)
    active = np.flatnonzero(rms > thr)
    if len(active) == 0:
        return pcm
    lead_pad = round(sample_rate * lead_pad_ms / 1000.0)
    trail_pad = round(sample_rate * trail_pad_ms / 1000.0)
    start = max(0, int(active[0]) * hop - lead_pad)
    end = min(n, (int(active[-1]) + 1) * hop + trail_pad)
    if start >= end:
        return pcm
    return pcm[start:end]


def _apply_edge_fade(pcm: np.ndarray, fade_samples: int) -> np.ndarray:
    """Apply short half-cosine fade at start/end of a chunk to eliminate boundary clicks."""
    n = len(pcm)
    k = min(fade_samples, n // 4)
    if k <= 1:
        return pcm
    out = pcm.copy()
    ramp = 0.5 - 0.5 * np.cos(np.linspace(0.0, np.pi, k, dtype=np.float32))
    out[:k] *= ramp
    out[-k:] *= ramp[::-1]
    return out


def _apply_fade_in(pcm: np.ndarray, fade_samples: int) -> np.ndarray:
    k = min(fade_samples, len(pcm) // 4)
    if k <= 1:
        return pcm
    out = pcm.copy()
    out[:k] *= 0.5 - 0.5 * np.cos(np.linspace(0.0, np.pi, k, dtype=np.float32))
    return out


def _apply_fade_out(pcm: np.ndarray, fade_samples: int) -> np.ndarray:
    k = min(fade_samples, len(pcm) // 4)
    if k <= 1:
        return pcm
    out = pcm.copy()
    out[-k:] *= 0.5 + 0.5 * np.cos(np.linspace(0.0, np.pi, k, dtype=np.float32))
    return out


class MiniFlowLM(nn.Module):
    def __init__(
        self,
        frames_per_step: int = 1,
        d_model: int = 640,
        n_bins: int = 12000,
        num_layers: int = 12,
        num_heads: int = 10,
        num_kv_heads: int = 2,
        dim_feedforward: int = 1920,
        flow_dim: int = 768,
        flow_depth: int = 6,
        z_dim: int | None = None,
        rotary_dim_fraction: float = 1.0,
        four_norm: bool = False,
    ):
        super().__init__()
        self.frames_per_step = frames_per_step
        self.dim = d_model
        self.z_dim = z_dim
        self.ldim = 32 * frames_per_step
        cond_dim = z_dim if z_dim is not None else d_model
        self.conditioner = V4Conditioner(n_bins=n_bins, dim=d_model)
        self.flow_net = SimpleMLPAdaLN(
            in_channels=self.ldim,
            model_channels=flow_dim,
            out_channels=self.ldim,
            cond_channels=cond_dim,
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
        self.input_linear = nn.Linear(self.ldim, d_model, bias=False)
        self.out_norm = RMSNorm(d_model, eps=1e-6)
        self.z_proj = nn.Linear(d_model, z_dim, bias=False) if z_dim is not None else None
        self.out_eos = nn.Linear(cond_dim, 1, bias=True)
        self.bos_before_voice = mx.zeros((1, 1, d_model), dtype=mx.float32)
        self.bos_emb = mx.zeros((self.ldim,), dtype=mx.float32)
        self.emb_mean = mx.zeros((self.ldim,), dtype=mx.float32)
        self.emb_std = mx.ones((self.ldim,), dtype=mx.float32)
        self.speaker_proj_weight = mx.zeros((d_model, 32), dtype=mx.float32)


class PokkaMiniMLX(nn.Module):
    def __init__(
        self,
        frames_per_step: int = 1,
        d_model: int = 640,
        num_layers: int = 12,
        num_heads: int = 10,
        num_kv_heads: int = 2,
        dim_feedforward: int = 1920,
        flow_dim: int = 768,
        flow_depth: int = 6,
        z_dim: int | None = None,
        n_bins: int = 12000,
        rotary_dim_fraction: float = 1.0,
        four_norm: bool = False,
        prefix_lm: bool = False,
        mimi_encoder_only: bool = False,
        compute_dtype: mx.Dtype = mx.float32,
        mimi_dtype: mx.Dtype = mx.float32,
        flow_dtype: mx.Dtype = mx.float32,
    ):
        super().__init__()
        self.frames_per_step = frames_per_step
        self.prefix_lm = bool(prefix_lm)
        self.mimi_encoder_only = bool(mimi_encoder_only)
        self.arch = {
            "frames_per_step": frames_per_step,
            "d_model": d_model,
            "num_layers": num_layers,
            "num_heads": num_heads,
            "num_kv_heads": num_kv_heads,
            "dim_feedforward": dim_feedforward,
            "flow_dim": flow_dim,
            "flow_depth": flow_depth,
            "z_dim": z_dim,
            "n_bins": n_bins,
            "rotary_dim_fraction": float(rotary_dim_fraction),
            "four_norm": bool(four_norm),
            "prefix_lm": bool(prefix_lm),
        }
        self.flow_lm = MiniFlowLM(
            frames_per_step=frames_per_step,
            d_model=d_model,
            n_bins=n_bins,
            num_layers=num_layers,
            num_heads=num_heads,
            num_kv_heads=num_kv_heads,
            dim_feedforward=dim_feedforward,
            flow_dim=flow_dim,
            flow_depth=flow_depth,
            z_dim=z_dim,
            rotary_dim_fraction=rotary_dim_fraction,
            four_norm=four_norm,
        )
        self.mimi = build_v4_mimi(encoder_only=mimi_encoder_only)
        self.vocos: CausalVocosMLX | CausalWaveNeXtMLX | None = None
        self.vocos_meta: dict[str, Any] | None = None
        self.package_dir: Path | None = None
        self.package_config: dict[str, Any] | None = None
        self.compute_dtype = compute_dtype
        self.mimi_dtype = mimi_dtype
        self.flow_dtype = flow_dtype
        self._compiled_b2_steps: dict[int, Any] = {}
        self._compiled_b1_steps: dict[int, Any] = {}
        rd = self.flow_lm.transformer.rope_dims
        self._inv_freq = 1.0 / (10000.0 ** (mx.arange(0, rd, 2, dtype=mx.float32) / rd))

    def encode_voice(self, wav_24k: np.ndarray, max_seconds: float = 5.0) -> mx.array:
        wav = np.asarray(wav_24k, dtype=np.float32)
        if wav.ndim > 1:
            wav = wav.mean(axis=-1)
        if max_seconds is not None:
            wav = wav[: round(max_seconds * 24000)]
        x = mx.array(wav, dtype=self.mimi_dtype)[None, None, :]
        lat = self.mimi.encode_to_latent(x)
        lat = lat[0].transpose(1, 0).astype(mx.float32)
        mx.eval(lat)
        return lat

    def _voices_root(self) -> Path | None:
        if self.package_dir is None:
            return None
        vdir = (self.package_config or {}).get("voices_dir") or "voices"
        p = Path(self.package_dir) / vdir
        return p if p.is_dir() else None

    def _load_voices_registry(self) -> dict[str, Any]:
        root = self._voices_root()
        if root is None:
            return {}
        reg_path = root / "voices.json"
        if not reg_path.is_file():
            return {}
        return json.loads(reg_path.read_text())

    def list_voices(self) -> list[str]:
        """Return bundled voice preset IDs (e.g. ['en-us-f', 'en-gb-m', 'fr', ...])."""
        reg = self._load_voices_registry()
        if reg and "voices" in reg:
            return [str(v["id"]) for v in reg["voices"]]
        root = self._voices_root()
        if root is None:
            return []
        presets_dir = root / "presets" if (root / "presets").is_dir() else root
        return sorted(p.stem for p in presets_dir.glob("*.safetensors"))

    def voice_info(self, voice_id: str) -> dict[str, Any] | None:
        """Return metadata dict for a bundled preset ID, or None if not found."""
        reg = self._load_voices_registry()
        want = voice_id.lower()
        for v in reg.get("voices", []):
            if str(v.get("id", "")).lower() == want:
                return dict(v)
        return None

    def load_voice(self, voice: str | Path, *, variety: str | None = None) -> mx.array:
        """Load a pre-encoded (T, 32) float32 voice latent tensor.

        Accepts:
          - A direct `.safetensors` (key `voice_latents`) or `.npy` file path.
          - A bundled preset ID (e.g. 'en-us-f', 'en-gb-m', 'fr', 'ja-f').
          - A language or variety code (e.g. 'en', 'en-GB', 'es', 'zh'), resolved
            via `voices/voices.json` defaults.
        """
        p = Path(voice)
        if p.is_file():
            return self._read_voice_tensor(p)

        root = self._voices_root()
        if root is None:
            raise FileNotFoundError(
                f"Voice {voice!r} not found as file and no bundled voices/ directory is present."
            )
        reg = self._load_voices_registry()
        by_id = {str(v["id"]).lower(): v for v in reg.get("voices", [])}
        def_var = {k.lower(): v for k, v in reg.get("default_by_variety", {}).items()}
        def_lang = {k.lower(): v for k, v in reg.get("default_by_lang", {}).items()}

        key = str(voice).strip().lower()
        resolved_id: str | None = None
        if key in by_id:
            resolved_id = by_id[key]["id"]
        elif variety and variety.strip().lower() in def_var and key in ("en", "ar", "pt", variety.strip().lower()):
            resolved_id = def_var[variety.strip().lower()]
        elif key in def_var:
            resolved_id = def_var[key]
        elif key in def_lang:
            resolved_id = def_lang[key]

        if resolved_id is not None:
            entry = by_id.get(resolved_id.lower())
            rel = entry.get("preset_file") if entry else f"presets/{resolved_id}.safetensors"
            cand = root / rel
            if cand.is_file():
                return self._read_voice_tensor(cand)

        # Fallback: direct filename lookup inside voices/presets/ or voices/
        for base in (root / "presets", root):
            cand = base / f"{voice}.safetensors"
            if cand.is_file():
                return self._read_voice_tensor(cand)

        raise KeyError(
            f"Unknown voice preset {voice!r} (variety={variety!r}). "
            f"Available bundled voices: {self.list_voices()}"
        )

    @staticmethod
    def _read_voice_tensor(path: Path) -> mx.array:
        if path.suffix == ".npy":
            arr = mx.array(np.load(path).astype(np.float32))
        else:
            tensors = mx.load(str(path))
            if "voice_latents" in tensors:
                arr = tensors["voice_latents"].astype(mx.float32)
            elif len(tensors) == 1:
                arr = next(iter(tensors.values())).astype(mx.float32)
            else:
                raise ValueError(f"Expected 'voice_latents' tensor in {path}, got {list(tensors.keys())}")
        if arr.ndim == 3 and arr.shape[0] == 1:
            arr = arr[0]
        if arr.ndim != 2 or arr.shape[1] != 32:
            raise ValueError(f"Expected voice tensor shape (T, 32), got {tuple(arr.shape)} from {path}")
        mx.eval(arr)
        return arr

    def attach_vocos(
        self,
        vocos_or_path: CausalVocosMLX | CausalWaveNeXtMLX | str | Path,
        *,
        fp16: bool = False,
        q8: bool = False,
        group_size: int = 64,
    ) -> CausalVocosMLX | CausalWaveNeXtMLX:
        if isinstance(vocos_or_path, (CausalVocosMLX, CausalWaveNeXtMLX)):
            self.vocos = vocos_or_path
            mode = (
                "q8"
                if isinstance(self.vocos.head, nn.QuantizedLinear)
                else ("fp16" if self.vocos.compute_dtype == mx.float16 else "fp32")
            )
            gs = int(getattr(self.vocos.head, "group_size", group_size))
        else:
            self.vocos = load_vocos_from_torch_safetensors(
                vocos_or_path, fp16=fp16, q8=q8, group_size=group_size
            )
            mode = "q8" if q8 else ("fp16" if fp16 else "fp32")
            gs = group_size
        self.vocos_meta = {
            "arch": getattr(self.vocos, "arch", "vocos"),
            "config": dict(self.vocos.config),
            "mode": mode,
            "group_size": gs if mode == "q8" else None,
        }
        return self.vocos

    def drop_mimi_decoder(self) -> None:
        """Drop unused Mimi decoder weights when Vocos handles synthesis."""
        if self.vocos is None:
            raise ValueError("Cannot drop Mimi decoder before attaching Vocos.")
        if not isinstance(self.mimi, MimiEncoderOnlyMLX):
            self.mimi = MimiEncoderOnlyMLX(self.mimi)
        self.mimi_encoder_only = True

    def _decode_latents_batch(self, packed_seq: mx.array) -> mx.array:
        """Decode [1, M, K*32] steps into [1, 1, M*K*1920] PCM via Vocos or Mimi."""
        fl = self.flow_lm
        K = self.frames_per_step
        M = packed_seq.shape[1]
        denorm = packed_seq * fl.emb_std.reshape(1, 1, -1) + fl.emb_mean.reshape(1, 1, -1)
        frames = denorm.reshape(1, M * K, 32)
        if self.vocos is not None:
            return self.vocos.decode_step(frames)
        if isinstance(self.mimi, MimiEncoderOnlyMLX):
            raise RuntimeError("Mimi decoder was dropped; attach a Vocos vocoder to decode audio.")
        q_lat = self.mimi.quantizer(frames.transpose(0, 2, 1).astype(self.mimi_dtype))
        return self.mimi.decode_step(q_lat)

    def _get_compiled_b2_step(self, lsd_decode_steps: int):
        fn = self._compiled_b2_steps.get(lsd_decode_steps)
        if fn is not None:
            return fn
        fl = self.flow_lm
        cdtype = self.compute_dtype
        fdtype = self.flow_dtype
        inv_freq = self._inv_freq

        @mx.compile
        def step_fn(prev, k_caches, v_caches, slot, pad_u, cfg_coef, noise):
            x = fl.input_linear(prev.astype(cdtype))
            x2 = mx.broadcast_to(x, (2, 1, fl.dim))

            pos = mx.stack([slot, slot - pad_u]).astype(mx.float32)[:, None, None, None]
            angles = pos * inv_freq[None, None, None, :]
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
            h = fl.out_norm(h)[:, -1, :]
            if fl.z_proj is not None:
                h = fl.z_proj(h)
            h = h.astype(mx.float32)
            z = h[1:2] + cfg_coef * (h[0:1] - h[1:2])
            eos_logit = fl.out_eos(z)[0, 0]
            next_lat = lsd_decode(
                partial(fl.flow_net, z.astype(fdtype)), noise.astype(fdtype), lsd_decode_steps
            ).astype(mx.float32)
            return next_lat, eos_logit, k_caches, v_caches

        self._compiled_b2_steps[lsd_decode_steps] = step_fn
        return step_fn

    def _get_fused_flow_1step(self):
        """Build cached precomputed timestep + fused 7-in-1 adaLN matmul for 1-step LSD flow_net."""
        fl = self.flow_lm
        fn = fl.flow_net
        fdtype = self.flow_dtype
        key = (fn.input_proj.weight, fdtype)
        cached = self.__dict__.get("_fused_flow_1step_cache")
        if cached is not None and cached[0] is key[0] and cached[1] == key[1]:
            return cached[2]

        s0 = mx.zeros((1, 1), dtype=mx.float32)
        t1 = mx.ones((1, 1), dtype=mx.float32)
        t_const = ((fn.time_embed[0](s0) + fn.time_embed[1](t1)) / 2.0).astype(fdtype)
        W_ada = mx.concatenate(
            [b.adaLN_modulation[1].weight for b in fn.res_blocks]
            + [fn.final_layer.adaLN_modulation[1].weight],
            axis=0,
        ).astype(fdtype)
        b_ada = mx.concatenate(
            [b.adaLN_modulation[1].bias for b in fn.res_blocks]
            + [fn.final_layer.adaLN_modulation[1].bias],
            axis=0,
        ).astype(fdtype)
        mx.eval(t_const, W_ada, b_ada)

        blocks = [(b.in_ln, b.mlp[0], b.mlp[2]) for b in fn.res_blocks]
        fin_ln, fin_lin = fn.final_layer.norm_final, fn.final_layer.linear
        in_proj, cond_emb = fn.input_proj, fn.cond_embed
        C = fn.model_channels

        def flow_1step(z: mx.array, noise: mx.array) -> mx.array:
            xf = noise.astype(fdtype)
            hf = in_proj(xf)
            yf = t_const + cond_emb(z.astype(fdtype))
            mods = nn.silu(yf) @ W_ada.T + b_ada
            off = 0
            for ln, l1, l2 in blocks:
                sh = mods[:, off : off + C]
                sc = mods[:, off + C : off + 2 * C]
                gt = mods[:, off + 2 * C : off + 3 * C]
                off += 3 * C
                u = ln(hf) * (1.0 + sc) + sh
                u = l2(nn.silu(l1(u)))
                hf = hf + gt * u
            f_sh = mods[:, off : off + C]
            f_sc = mods[:, off + C : off + 2 * C]
            vel = fin_lin(fin_ln(hf) * (1.0 + f_sc) + f_sh)
            return noise.astype(mx.float32) + vel.astype(mx.float32)

        self.__dict__["_fused_flow_1step_cache"] = (key[0], key[1], flow_1step)
        return flow_1step

    def _get_compiled_b1_step(self, lsd_decode_steps: int, cache_len: int):
        cache_key = (lsd_decode_steps, cache_len)
        fn = self._compiled_b1_steps.get(cache_key)
        if fn is not None:
            return fn
        fl = self.flow_lm
        cdtype = self.compute_dtype
        fdtype = self.flow_dtype
        flow_1step = self._get_fused_flow_1step() if lsd_decode_steps == 1 else None
        idx = mx.arange(cache_len, dtype=mx.int32)[None, None, None, :]
        zero_c = mx.array(0.0, dtype=cdtype)
        ninf_c = mx.array(-mx.inf, dtype=cdtype)

        @mx.compile
        def step_fn(prev, k_caches, v_caches, slot, noise):
            x = fl.input_linear(prev.astype(cdtype))
            mask = mx.where(idx <= slot, zero_c, ninf_c)

            h, k_caches, v_caches = fl.transformer.step_b1(
                x, k_caches, v_caches, slot, mask
            )
            h = fl.out_norm(h)[:, -1, :]
            if fl.z_proj is not None:
                h = fl.z_proj(h)
            z = h.astype(mx.float32)
            eos_logit = fl.out_eos(z)[0, 0]
            if flow_1step is not None:
                next_lat = flow_1step(z, noise)
            else:
                next_lat = lsd_decode(
                    partial(fl.flow_net, z.astype(fdtype)), noise.astype(fdtype), lsd_decode_steps
                ).astype(mx.float32)
            return next_lat, eos_logit, k_caches, v_caches

        self._compiled_b1_steps[cache_key] = step_fn
        return step_fn

    def stream_audio(
        self,
        token_ids: list[int] | np.ndarray,
        voice_latents: mx.array,
        *,
        cfg_coef: float = 1.0,
        temp: float = 0.3,
        eos_threshold: float = -4.0,
        steps_after_eos: int = 2,
        min_steps_before_eos: int = 6,
        max_steps: int = 300,
        lsd_decode_steps: int = 1,
        mimi_chunk_frames: int = 1,
        seed: int = 470,
        profile_out: dict[str, float] | None = None,
        noise_override: np.ndarray | None = None,
    ) -> Iterator[tuple[np.ndarray, float]]:
        """Stream PCM audio.

        When `frames_per_step == 1` and `mimi_chunk_frames > 1` (e.g., 4):
        - Decode the first frame as soon as the vocoder has its required lookahead.
        - Subsequent frames buffer in chunks of `mimi_chunk_frames` and decode in ONE Mimi call.
        - Any leftover buffered frames flush cleanly at EOS.
        """
        fl = self.flow_lm
        cdtype = self.compute_dtype
        fdtype = self.flow_dtype
        mx.random.seed(seed)

        t_start = time.perf_counter()
        tok = mx.array(np.asarray(token_ids, dtype=np.int32))[None, :]
        tok_emb = fl.conditioner(tok).astype(cdtype)
        spk_emb = (voice_latents.astype(cdtype) @ fl.speaker_proj_weight.astype(cdtype).T)[None, :, :]
        bos_v = fl.bos_before_voice.astype(cdtype)

        cond_prefix = mx.concatenate([bos_v, spk_emb, tok_emb], axis=1)
        p_c = cond_prefix.shape[1]
        use_cfg = cfg_coef != 1.0

        if self.vocos is not None:
            self.vocos.reset_state(1)
        else:
            self.mimi.reset_state()
        prev = fl.bos_emb.reshape(1, 1, -1)
        eos_trigger: int | None = None
        std = temp**0.5

        needed = p_c + max_steps + 2
        cache_len = 512 if needed <= 512 else ((needed + 255) // 256) * 256

        flow_ms_total = 0.0
        mimi_ms_total = 0.0
        steps_generated = 0
        lat_buf: list[mx.array] = []
        chunk_sz = max(1, int(mimi_chunk_frames))
        vocos_has_lookahead = bool(
            self.vocos is not None and getattr(self.vocos, "has_lookahead", False)
        )
        prime_frames = (
            int(getattr(self.vocos, "lookahead_frames", 0)) + 1
            if vocos_has_lookahead
            else 1
        )
        first_audio_emitted = False
        ttfa_ms = 0.0

        def flush_buf(last_logit: float):
            nonlocal mimi_ms_total, first_audio_emitted, ttfa_ms
            if not lat_buf:
                return None
            batch = mx.concatenate(lat_buf, axis=1)
            lat_buf.clear()
            t_m = time.perf_counter()
            pcm = self._decode_latents_batch(batch)
            mx.eval(pcm)
            mimi_ms_total += (time.perf_counter() - t_m) * 1000.0
            if pcm.shape[-1] == 0:
                return None
            if not first_audio_emitted:
                ttfa_ms = (time.perf_counter() - t_start) * 1000.0
                first_audio_emitted = True
            return np.array(pcm[0, 0], dtype=np.float32), last_logit

        def flush_vocos_tail(last_logit: float):
            nonlocal mimi_ms_total, first_audio_emitted, ttfa_ms
            if not vocos_has_lookahead or self.vocos is None:
                return None
            t_m = time.perf_counter()
            pcm = self.vocos.flush()
            mx.eval(pcm)
            mimi_ms_total += (time.perf_counter() - t_m) * 1000.0
            if pcm.shape[-1] == 0:
                return None
            if not first_audio_emitted:
                ttfa_ms = (time.perf_counter() - t_start) * 1000.0
                first_audio_emitted = True
            return np.array(pcm[0, 0], dtype=np.float32), last_logit

        if use_cfg:
            k_c, v_c = fl.transformer.init_cache(1, cache_len, dtype=cdtype)
            k_u, v_u = fl.transformer.init_cache(1, 4, dtype=cdtype)

            t_f0 = time.perf_counter()
            x_bos = fl.input_linear(prev.astype(cdtype))
            if self.prefix_lm:
                _, k_c, v_c = fl.transformer(cond_prefix, k_c, v_c, offset=0, mask=None)
                hc, k_c, v_c = fl.transformer(x_bos, k_c, v_c, offset=p_c, mask=None)
                _, k_u, v_u = fl.transformer(bos_v, k_u, v_u, offset=0, mask=None)
                hu, k_u, v_u = fl.transformer(x_bos, k_u, v_u, offset=1, mask=None)
            else:
                in_c = mx.concatenate([cond_prefix, x_bos], axis=1)
                in_u = mx.concatenate([bos_v, x_bos], axis=1)
                hc, k_c, v_c = fl.transformer(in_c, k_c, v_c, offset=0, mask="causal")
                hu, k_u, v_u = fl.transformer(in_u, k_u, v_u, offset=0, mask="causal")
            hc_last = fl.out_norm(hc)[:, -1, :]
            hu_last = fl.out_norm(hu)[:, -1, :]
            if fl.z_proj is not None:
                hc_last = fl.z_proj(hc_last)
                hu_last = fl.z_proj(hu_last)
            zc = hc_last.astype(mx.float32)
            zu = hu_last.astype(mx.float32)
            z = zu + cfg_coef * (zc - zu)

            eos_arr = fl.out_eos(z)[0, 0]
            if noise_override is not None:
                noise = mx.array(noise_override[0:1], dtype=mx.float32)
            else:
                noise = mx.random.normal(shape=(1, fl.ldim), dtype=mx.float32) * std
            next_lat = lsd_decode(
                partial(fl.flow_net, z.astype(fdtype)), noise.astype(fdtype), lsd_decode_steps
            ).astype(mx.float32)
            prev = next_lat[:, None, :]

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
            mx.eval(eos_arr, prev, k_batched, v_batched)
            prefill_flow_ms = (time.perf_counter() - t_f0) * 1000.0
            eos_logit = float(eos_arr.item())

            if 0 >= min_steps_before_eos and eos_logit > eos_threshold:
                eos_trigger = 0
                if steps_after_eos == 0:
                    return

            steps_generated += 1
            if not vocos_has_lookahead:
                t_m0 = time.perf_counter()
                pcm = self._decode_latents_batch(prev)
                mx.eval(pcm)
                mimi_ms_total += (time.perf_counter() - t_m0) * 1000.0
                ttfa_ms = (time.perf_counter() - t_start) * 1000.0
                first_audio_emitted = True
                yield np.array(pcm[0, 0], dtype=np.float32), eos_logit
            else:
                lat_buf.append(prev)
                if len(lat_buf) * self.frames_per_step >= prime_frames:
                    res = flush_buf(eos_logit)
                    if res is not None:
                        yield res

            step_fn = self._get_compiled_b2_step(lsd_decode_steps)
            pad_u_arr = mx.array(pad_u_int, dtype=mx.int32)
            cfg_arr = mx.array(cfg_coef, dtype=mx.float32)

            for step in range(1, max_steps):
                t_f = time.perf_counter()
                if noise_override is not None:
                    noise = mx.array(noise_override[step : step + 1], dtype=mx.float32)
                else:
                    noise = mx.random.normal(shape=(1, fl.ldim), dtype=mx.float32) * std
                slot_arr = mx.array(p_c + step, dtype=mx.int32)
                next_lat, eos_arr, k_batched, v_batched = step_fn(
                    prev, k_batched, v_batched, slot_arr, pad_u_arr, cfg_arr, noise
                )
                prev_next = next_lat[:, None, :]
                mx.eval(eos_arr, prev_next, k_batched, v_batched)
                flow_ms_total += (time.perf_counter() - t_f) * 1000.0
                eos_logit = float(eos_arr.item())

                if eos_trigger is None and step >= min_steps_before_eos and eos_logit > eos_threshold:
                    eos_trigger = step
                    if steps_after_eos == 0:
                        break
                elif eos_trigger is not None and step >= eos_trigger + steps_after_eos:
                    break

                prev = prev_next
                steps_generated += 1
                lat_buf.append(prev)
                ready = (
                    len(lat_buf) >= chunk_sz
                    if first_audio_emitted
                    else len(lat_buf) * self.frames_per_step >= prime_frames
                )
                if ready:
                    res = flush_buf(eos_logit)
                    if res is not None:
                        yield res

            res = flush_buf(eos_logit)
            if res is not None:
                yield res
            tail = flush_vocos_tail(eos_logit)
            if tail is not None:
                yield tail

            if profile_out is not None:
                decode_steps = max(1, steps_generated - 1)
                profile_out.update(
                    {
                        "ttfa_ms": ttfa_ms,
                        "prefill_flow_ms": prefill_flow_ms,
                        "decode_flow_ms_per_step": flow_ms_total / decode_steps,
                        "mimi_ms_per_step": mimi_ms_total / max(1, steps_generated),
                        "steps": steps_generated,
                    }
                )
            return

        # Compiled single-pass B=1 path (cfg_coef == 1.0)
        # Start with a tight 256-slot KV cache when possible and grow by +256 on demand.
        b1_cache_len = ((p_c + 64 + 255) // 256) * 256
        k_c, v_c = fl.transformer.init_cache(1, b1_cache_len, dtype=cdtype)
        t_f0 = time.perf_counter()
        x_bos = fl.input_linear(prev.astype(cdtype))
        if self.prefix_lm:
            _, k_c, v_c = fl.transformer(cond_prefix, k_c, v_c, offset=0, mask=None)
            hc, k_c, v_c = fl.transformer(x_bos, k_c, v_c, offset=p_c, mask=None)
        else:
            in_c = mx.concatenate([cond_prefix, x_bos], axis=1)
            hc, k_c, v_c = fl.transformer(in_c, k_c, v_c, offset=0, mask="causal")
        hc_last = fl.out_norm(hc)[:, -1, :]
        if fl.z_proj is not None:
            hc_last = fl.z_proj(hc_last)
        z = hc_last.astype(mx.float32)
        eos_arr = fl.out_eos(z)[0, 0]
        if noise_override is not None:
            noise = mx.array(noise_override[0:1], dtype=mx.float32)
        else:
            noise = mx.random.normal(shape=(1, fl.ldim), dtype=mx.float32) * std
        if lsd_decode_steps == 1:
            next_lat = self._get_fused_flow_1step()(z, noise)
        else:
            next_lat = lsd_decode(
                partial(fl.flow_net, z.astype(fdtype)), noise.astype(fdtype), lsd_decode_steps
            ).astype(mx.float32)
        prev = next_lat[:, None, :]
        mx.eval(eos_arr, prev, k_c, v_c)
        prefill_flow_ms = (time.perf_counter() - t_f0) * 1000.0
        eos_logit = float(eos_arr.item())

        if 0 >= min_steps_before_eos and eos_logit > eos_threshold:
            eos_trigger = 0
            if steps_after_eos == 0:
                return

        steps_generated += 1
        if not vocos_has_lookahead:
            t_m0 = time.perf_counter()
            pcm = self._decode_latents_batch(prev)
            mx.eval(pcm)
            mimi_ms_total += (time.perf_counter() - t_m0) * 1000.0
            ttfa_ms = (time.perf_counter() - t_start) * 1000.0
            first_audio_emitted = True
            yield np.array(pcm[0, 0], dtype=np.float32), eos_logit
        else:
            lat_buf.append(prev)
            if len(lat_buf) * self.frames_per_step >= prime_frames:
                res = flush_buf(eos_logit)
                if res is not None:
                    yield res

        step_fn = self._get_compiled_b1_step(lsd_decode_steps, b1_cache_len)

        def _enqueue_b1(step_idx: int, prev_in):
            nonlocal b1_cache_len, step_fn, k_c, v_c
            slot_val = p_c + step_idx
            if slot_val >= b1_cache_len:
                grow = 256
                pad_shape = (1, fl.transformer.num_kv_heads, grow, fl.transformer.head_dim)
                k_c = [mx.concatenate([k, mx.zeros(pad_shape, dtype=cdtype)], axis=2) for k in k_c]
                v_c = [mx.concatenate([v, mx.zeros(pad_shape, dtype=cdtype)], axis=2) for v in v_c]
                b1_cache_len += grow
                step_fn = self._get_compiled_b1_step(lsd_decode_steps, b1_cache_len)
            if noise_override is not None:
                n_arr = mx.array(noise_override[step_idx : step_idx + 1], dtype=mx.float32)
            else:
                n_arr = mx.random.normal(shape=(1, fl.ldim), dtype=mx.float32) * std
            slot_arr = mx.array(slot_val, dtype=mx.int32)
            # Release the previous cache references before dispatch so MLX can
            # reuse their buffers for the slice updates.
            n_lat, e_arr, k_c, v_c = step_fn(prev_in, k_c, v_c, slot_arr, n_arr)
            p_out = n_lat[:, None, :]
            mx.async_eval(e_arr, p_out, k_c, v_c)
            return p_out, e_arr

        # 1-step async_eval pipelining: keep the next frame queued on Metal while CPU checks EOS & yields PCM.
        pending = None

        for step in range(1, max_steps):
            # Stop before decoding a discarded frame. Flush with the last emitted logit.
            if eos_trigger is not None and step >= eos_trigger + steps_after_eos:
                break
            t_f = time.perf_counter()
            if pending is None:
                pending = _enqueue_b1(step, prev)
            prev_cur, eos_cur = pending
            pending = None

            can_prefetch = (
                step + 1 < max_steps
                and (noise_override is None or step + 1 < len(noise_override))
                and (eos_trigger is None or step + 1 < eos_trigger + steps_after_eos)
            )
            if can_prefetch:
                pending = _enqueue_b1(step + 1, prev_cur)

            eos_logit = float(eos_cur.item())
            flow_ms_total += (time.perf_counter() - t_f) * 1000.0

            if eos_trigger is None and step >= min_steps_before_eos and eos_logit > eos_threshold:
                eos_trigger = step
                if steps_after_eos == 0:
                    break

            prev = prev_cur
            steps_generated += 1
            lat_buf.append(prev)
            ready = (
                len(lat_buf) >= chunk_sz
                if first_audio_emitted
                else len(lat_buf) * self.frames_per_step >= prime_frames
            )
            if ready:
                res = flush_buf(eos_logit)
                if res is not None:
                    yield res

        res = flush_buf(eos_logit)
        if res is not None:
            yield res
        tail = flush_vocos_tail(eos_logit)
        if tail is not None:
            yield tail

        if profile_out is not None:
            decode_steps = max(1, steps_generated - 1)
            profile_out.update(
                {
                    "ttfa_ms": ttfa_ms,
                    "prefill_flow_ms": prefill_flow_ms,
                    "decode_flow_ms_per_step": flow_ms_total / decode_steps,
                    "mimi_ms_per_step": mimi_ms_total / max(1, steps_generated),
                    "steps": steps_generated,
                }
            )

    def generate(
        self,
        token_ids: list[int] | np.ndarray,
        voice_latents: mx.array,
        **kwargs,
    ) -> tuple[np.ndarray, dict[str, Any]]:
        if "mimi_chunk_frames" not in kwargs:
            kwargs = {**kwargs, "mimi_chunk_frames": 8}
        profile: dict[str, float] = {}
        chunks = []
        eos_logits = []
        for chunk, logit in self.stream_audio(
            token_ids, voice_latents, profile_out=profile, **kwargs
        ):
            chunks.append(chunk)
            eos_logits.append(logit)
        wave = np.concatenate(chunks) if chunks else np.empty(0, dtype=np.float32)
        max_steps = kwargs.get("max_steps", 300)
        steps = int(profile.get("steps", 0))
        return wave, {
            "steps": steps,
            "frames": steps * self.frames_per_step,
            "seconds": len(wave) / 24000.0,
            "hit_cap": steps >= max_steps,
            "eos_logits": eos_logits,
            "profile": profile,
        }

    def stream_text(
        self,
        text: str,
        language: str,
        voice_latents: mx.array,
        *,
        frontend: Any,
        variety: str | None = None,
        max_tokens_per_chunk: int = 280,
        split_by_sentence: bool = True,
        min_tokens_per_chunk: int = 25,
        trim_silence: bool = True,
        pause_seconds: float = 0.22,
        paragraph_pause_seconds: float = 0.45,
        fade_ms: float = 5.0,
        seed: int = 470,
        chunk_info_out: list[dict[str, Any]] | None = None,
        **stream_kwargs,
    ) -> Iterator[np.ndarray]:
        """Stream arbitrary-length text (paragraphs, articles, books) with per-sentence chunking.

        Each sentence stays <= `max_tokens_per_chunk` (default 280 tokens, well inside Pokka v5's
        in-distribution prefix window) with dead leading/trailing silence trimmed per chunk for
        0% skipped words, crisp inter-sentence pacing, and constant low TTFA.
        """
        # Reuse the tokens computed while sizing sentences. Keep them local to
        # this stream so different languages, varieties and frontends stay isolated.
        @lru_cache
        def encode_fn(s: str) -> list[int] | np.ndarray:
            return frontend.encode(language, s, variety=variety)

        plan = split_text_for_tts(
            text,
            encode_fn,
            max_tokens=max_tokens_per_chunk,
            split_by_sentence=split_by_sentence,
            min_tokens_per_chunk=min_tokens_per_chunk,
        )
        fade_samples = max(0, round(fade_ms * 24.0))
        hop = 240  # 10 ms at 24 kHz
        sil_thr = 0.005
        lead_pad = 720   # 30 ms onset cushion
        trail_pad = 1200  # 50 ms release cushion
        if "mimi_chunk_frames" not in stream_kwargs:
            stream_kwargs = {**stream_kwargs, "mimi_chunk_frames": 4}

        for c_idx, (chunk_text, is_para_end) in enumerate(plan):
            tok_ids = encode_fn(chunk_text)
            prof: dict[str, float] = {}
            t_c = time.perf_counter()
            total_samples = 0

            if not trim_silence:
                first_piece = True
                for pcm, _logit in self.stream_audio(
                    tok_ids,
                    voice_latents,
                    seed=seed + c_idx,
                    profile_out=prof,
                    **stream_kwargs,
                ):
                    if first_piece and fade_samples > 0:
                        pcm = _apply_fade_in(pcm, fade_samples)
                        first_piece = False
                    total_samples += len(pcm)
                    yield pcm
            else:
                started = False
                lead_ring = np.empty(0, dtype=np.float32)
                pending_tail = np.empty(0, dtype=np.float32)
                for pcm, _logit in self.stream_audio(
                    tok_ids,
                    voice_latents,
                    seed=seed + c_idx,
                    profile_out=prof,
                    **stream_kwargs,
                ):
                    n_f = len(pcm) // hop
                    if n_f > 0:
                        framed = pcm[: n_f * hop].reshape(n_f, hop)
                        rms = np.sqrt(np.mean(framed * framed, axis=1))
                        active = np.flatnonzero(rms > sil_thr)
                    else:
                        active = np.array([0]) if (len(pcm) > 0 and float(np.sqrt(np.mean(pcm * pcm))) > sil_thr) else np.empty(0, dtype=np.int64)

                    if not started:
                        if len(active) == 0:
                            lead_ring = np.concatenate([lead_ring, pcm])[-lead_pad:] if len(lead_ring) else pcm[-lead_pad:]
                            continue
                        started = True
                        first_pos = int(active[0]) * hop
                        last_end = min(len(pcm), (int(active[-1]) + 1) * hop) if n_f > 0 else len(pcm)
                        combined = np.concatenate([lead_ring, pcm]) if len(lead_ring) else pcm
                        start_idx = max(0, len(lead_ring) + first_pos - lead_pad)
                        end_idx = len(lead_ring) + last_end
                        out_pcm = _apply_fade_in(combined[start_idx:end_idx], fade_samples) if fade_samples > 0 else combined[start_idx:end_idx]
                        lead_ring = np.empty(0, dtype=np.float32)
                        pending_tail = pcm[last_end:]
                        if len(out_pcm):
                            total_samples += len(out_pcm)
                            yield out_pcm
                    else:
                        if len(active) == 0:
                            pending_tail = np.concatenate([pending_tail, pcm]) if len(pending_tail) else pcm
                        else:
                            last_end = min(len(pcm), (int(active[-1]) + 1) * hop) if n_f > 0 else len(pcm)
                            out_pcm = np.concatenate([pending_tail, pcm[:last_end]]) if len(pending_tail) else pcm[:last_end]
                            pending_tail = pcm[last_end:]
                            if len(out_pcm):
                                total_samples += len(out_pcm)
                                yield out_pcm

                if started:
                    if len(pending_tail):
                        tail_out = pending_tail[:trail_pad]
                        if fade_samples > 0:
                            tail_out = _apply_fade_out(tail_out, fade_samples)
                        total_samples += len(tail_out)
                        yield tail_out
                elif len(lead_ring):
                    total_samples += len(lead_ring)
                    yield lead_ring

            if chunk_info_out is not None:
                chunk_info_out.append(
                    {
                        "chunk_index": c_idx,
                        "text": chunk_text,
                        "tokens": len(tok_ids),
                        "seconds": total_samples / 24000.0,
                        "elapsed_s": time.perf_counter() - t_c,
                        "profile": prof,
                    }
                )
            if c_idx < len(plan) - 1:
                gap_s = paragraph_pause_seconds if is_para_end else pause_seconds
                gap_n = round(gap_s * 24000)
                if gap_n > 0:
                    yield np.zeros(gap_n, dtype=np.float32)

    def generate_text(
        self,
        text: str,
        language: str,
        voice_latents: mx.array,
        *,
        frontend: Any,
        variety: str | None = None,
        max_tokens_per_chunk: int = 280,
        split_by_sentence: bool = True,
        min_tokens_per_chunk: int = 25,
        trim_silence: bool = True,
        pause_seconds: float = 0.22,
        paragraph_pause_seconds: float = 0.45,
        fade_ms: float = 5.0,
        seed: int = 470,
        **stream_kwargs,
    ) -> tuple[np.ndarray, dict[str, Any]]:
        """Synthesize arbitrary-length text with per-sentence chunking, edge trimming, and metadata."""
        # Reuse the tokens computed while sizing sentences. Keep them local to
        # this stream so different languages, varieties and frontends stay isolated.
        @lru_cache
        def encode_fn(s: str) -> list[int] | np.ndarray:
            return frontend.encode(language, s, variety=variety)

        plan = split_text_for_tts(
            text,
            encode_fn,
            max_tokens=max_tokens_per_chunk,
            split_by_sentence=split_by_sentence,
            min_tokens_per_chunk=min_tokens_per_chunk,
        )
        fade_samples = max(0, round(fade_ms * 24.0))

        t0 = time.perf_counter()
        all_parts: list[np.ndarray] = []
        chunk_infos: list[dict[str, Any]] = []
        ttfa_ms: float | None = None

        for c_idx, (chunk_text, is_para_end) in enumerate(plan):
            tok_ids = encode_fn(chunk_text)
            t_c = time.perf_counter()
            wav_c, info_c = self.generate(
                tok_ids,
                voice_latents,
                seed=seed + c_idx,
                **stream_kwargs,
            )
            if ttfa_ms is None:
                ttfa_ms = float(info_c["profile"].get("ttfa_ms", 0.0))
            if len(wav_c):
                if trim_silence:
                    wav_c = _trim_chunk_silence(wav_c)
                all_parts.append(_apply_edge_fade(wav_c, fade_samples))
            chunk_infos.append(
                {
                    "chunk_index": c_idx,
                    "text": chunk_text,
                    "tokens": len(tok_ids),
                    "seconds": len(wav_c) / 24000.0,
                    "hit_cap": bool(info_c["hit_cap"]),
                    "elapsed_s": time.perf_counter() - t_c,
                    "profile": info_c["profile"],
                }
            )
            if c_idx < len(plan) - 1:
                gap_s = paragraph_pause_seconds if is_para_end else pause_seconds
                gap_n = round(gap_s * 24000)
                if gap_n > 0:
                    all_parts.append(np.zeros(gap_n, dtype=np.float32))

        wave = np.concatenate(all_parts) if all_parts else np.empty(0, dtype=np.float32)
        total_elapsed = time.perf_counter() - t0
        return wave, {
            "seconds": len(wave) / 24000.0,
            "elapsed_s": total_elapsed,
            "rt": (len(wave) / 24000.0) / max(1e-6, total_elapsed),
            "ttfa_ms": ttfa_ms or 0.0,
            "num_chunks": len(chunk_infos),
            "chunks": chunk_infos,
        }


def load_mini_from_torch_safetensors(
    safetensors_path: str | Path,
    *,
    frames_per_step: int | None = None,
    mode: str = "fp32",
    mimi_fp16: bool = False,
    flow_fp16: bool = False,
    group_size: int = 64,
    rotary_dim_fraction: float | None = None,
    four_norm: bool | None = None,
    prefix_lm: bool | None = None,
    model_config: str | Path | None = None,
    drop_mimi_decoder: bool = False,
) -> PokkaMiniMLX:
    """Load PyTorch Pokka v4/v5 or Pokka-Mini safetensors into MLX and optionally cast/quantize."""
    raw = mx.load(str(safetensors_path))
    if frames_per_step is None:
        ldim = int(raw["flow_lm.bos_emb"].shape[0])
        assert ldim % 32 == 0, ldim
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

        ycfg = yaml.safe_load(Path(model_config).read_text())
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
        rotary_dim_fraction = 0.5 if four_norm else 1.0
    if prefix_lm is None:
        prefix_lm = bool(four_norm)

    compute_dtype = mx.float16 if mode in ("fp16", "q8", "q6", "q4") else mx.float32
    mimi_dtype = mx.float16 if mimi_fp16 else mx.float32
    flow_dtype = mx.float16 if flow_fp16 else mx.float32
    model = PokkaMiniMLX(
        frames_per_step=frames_per_step,
        d_model=d_model,
        num_layers=num_layers,
        num_heads=num_heads,
        num_kv_heads=num_kv_heads,
        dim_feedforward=dim_ff,
        flow_dim=flow_dim,
        flow_depth=flow_depth,
        z_dim=z_dim,
        n_bins=n_bins,
        rotary_dim_fraction=rotary_dim_fraction,
        four_norm=four_norm,
        prefix_lm=prefix_lm,
        mimi_encoder_only=drop_mimi_decoder,
        compute_dtype=compute_dtype,
        mimi_dtype=mimi_dtype,
        flow_dtype=flow_dtype,
    )

    expected = set(dict(tree_flatten(model.parameters())).keys())
    mapped = map_torch_v4_weights(raw, target_keys=expected)
    if drop_mimi_decoder:
        mapped = {k: v for k, v in mapped.items() if not k.startswith(_MIMI_DECODER_PREFIXES)}
    got = set(mapped.keys())
    missing = expected - got
    extra = got - expected
    if missing or extra:
        raise ValueError(
            f"Weight mismatch: missing={sorted(missing)[:10]}, extra={sorted(extra)[:10]}"
        )
    model.load_weights(list(mapped.items()), strict=True)
    _refresh_convtr_caches(model)

    if mimi_fp16:
        model.mimi.apply(lambda x: x.astype(mx.float16) if x.dtype == mx.float32 else x)
        _refresh_convtr_caches(model)

    if flow_fp16:
        model.flow_lm.flow_net.apply(lambda x: x.astype(mx.float16) if x.dtype == mx.float32 else x)

    if mode in ("fp16", "q8", "q6", "q4"):
        model.flow_lm.transformer.apply(lambda x: x.astype(mx.float16) if x.dtype == mx.float32 else x)
        model.flow_lm.conditioner.apply(lambda x: x.astype(mx.float16) if x.dtype == mx.float32 else x)
        model.flow_lm.input_linear.apply(lambda x: x.astype(mx.float16) if x.dtype == mx.float32 else x)
        model.flow_lm.out_norm.apply(lambda x: x.astype(mx.float16) if x.dtype == mx.float32 else x)
        if model.flow_lm.z_proj is not None:
            model.flow_lm.z_proj.apply(lambda x: x.astype(mx.float16) if x.dtype == mx.float32 else x)
        model.flow_lm.bos_before_voice = model.flow_lm.bos_before_voice.astype(mx.float16)
        model.flow_lm.speaker_proj_weight = model.flow_lm.speaker_proj_weight.astype(mx.float16)
        if mode in ("q8", "q6", "q4"):
            bits = {"q8": 8, "q6": 6, "q4": 4}[mode]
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


def _infer_vocos_meta(model: PokkaMiniMLX) -> dict[str, Any] | None:
    if model.vocos is None:
        return None
    if model.vocos_meta is not None:
        return dict(model.vocos_meta)
    v = model.vocos
    is_q = isinstance(v.head, nn.QuantizedLinear)
    mode = "q8" if is_q else ("fp16" if v.compute_dtype == mx.float16 else "fp32")
    return {
        "arch": getattr(v, "arch", "vocos"),
        "config": dict(v.config),
        "mode": mode,
        "group_size": int(getattr(v.head, "group_size", 64)) if is_q else None,
    }


def _build_vocos_from_meta(vocos_meta: dict[str, Any]) -> CausalVocosMLX | CausalWaveNeXtMLX:
    arch = vocos_meta.get("arch", "vocos")
    cfg = dict(vocos_meta.get("config", {}))
    cfg.pop("arch", None)
    cfg.pop("sample_rate", None)
    cfg.pop("delay_samples", None)
    cfg.pop("lookahead_frames", None)
    mode = vocos_meta.get("mode", "fp32")
    compute_dtype = mx.float16 if mode in ("fp16", "q8") else mx.float32
    if arch == "wavenext":
        for k in (
            "n_fft",
            "log_mag_min",
            "log_mag_max",
            "pre_right_pad",
            "block_right_pads",
            "istft_lookahead_hops",
        ):
            cfg.pop(k, None)
        vocos: CausalVocosMLX | CausalWaveNeXtMLX = CausalWaveNeXtMLX(
            **cfg, compute_dtype=compute_dtype
        )
    elif arch == "vocos":
        vocos = CausalVocosMLX(**cfg, compute_dtype=compute_dtype)
    else:
        raise ValueError(f"Unsupported bundled vocoder arch: {arch!r}")
    if mode in ("fp16", "q8"):
        vocos.apply(lambda x: x.astype(mx.float16) if x.dtype == mx.float32 else x)
    if mode == "q8":
        nn.quantize(
            vocos,
            group_size=int(vocos_meta.get("group_size") or 64),
            bits=8,
            class_predicate=lambda _, m: isinstance(m, nn.Linear),
        )
    return vocos


def save_mini_mlx_package(
    model: PokkaMiniMLX,
    out_dir: str | Path,
    *,
    mode: str,
    mimi_fp16: bool = False,
    flow_fp16: bool = False,
    group_size: int = 64,
    tokenizer_path: str | Path | None = None,
    default_cfg: float = 1.0,
    vocos_path: str | Path | None = None,
    vocos_mode: str = "q8",
    vocos_group_size: int = 64,
    drop_mimi_decoder: bool = False,
    frontend_pin_path: str | Path | None = None,
    frontend_assets_dir: str | Path | None = None,
    voices_dir: str | Path | None = None,
    voices_filter: list[str] | set[str] | None = None,
    version: str | None = None,
) -> Path:
    """Save a self-contained Pokka v4/v5/Mini MLX bundle (weights + config + optional Vocos + frontend)."""
    out = Path(out_dir)
    out.mkdir(parents=True, exist_ok=True)

    if vocos_path is not None:
        model.attach_vocos(
            vocos_path,
            fp16=(vocos_mode == "fp16"),
            q8=(vocos_mode == "q8"),
            group_size=vocos_group_size,
        )

    if drop_mimi_decoder:
        model.drop_mimi_decoder()

    weights = dict(tree_flatten(model.parameters()))
    if model.mimi_encoder_only:
        weights = {k: v for k, v in weights.items() if not k.startswith(_MIMI_DECODER_PREFIXES)}
    mx.save_safetensors(str(out / "model.safetensors"), weights)

    tok_name = (
        Path(tokenizer_path).name
        if tokenizer_path is not None
        else ("tokenizer-v5.json" if model.arch.get("n_bins", 12000) == 12160 else "tokenizer-12k.json")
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
        for src in sorted(Path(frontend_assets_dir).iterdir()):
            if src.is_file():
                shutil.copy2(src, dst_assets / src.name)

    voices_dirname = None
    if voices_dir is not None and Path(voices_dir).is_dir():
        vsrc = Path(voices_dir)
        voices_dirname = "voices"
        dst_voices = out / voices_dirname
        dst_presets = dst_voices / "presets"
        if dst_voices.exists():
            shutil.rmtree(dst_voices)
        dst_presets.mkdir(parents=True, exist_ok=True)
        allowed = set(voices_filter) if voices_filter is not None else None
        reg_src = vsrc / "voices.json"
        if reg_src.is_file():
            reg = json.loads(reg_src.read_text())
            kept_entries = []
            for entry in reg.get("voices", []):
                vid = entry["id"]
                if allowed is not None and vid not in allowed:
                    continue
                src_st = vsrc / entry.get("preset_file", f"presets/{vid}.safetensors")
                if src_st.is_file():
                    shutil.copy2(src_st, dst_presets / src_st.name)
                    e_clean = {k: v for k, v in entry.items() if k != "previews"}
                    e_clean["preset_file"] = f"presets/{src_st.name}"
                    kept_entries.append(e_clean)
            kept_ids = {e["id"] for e in kept_entries}
            filtered_reg = {
                "version": reg.get("version"),
                "n_presets": len(kept_entries),
                "default_by_lang": {k: v for k, v in reg.get("default_by_lang", {}).items() if v in kept_ids},
                "default_by_variety": {k: v for k, v in reg.get("default_by_variety", {}).items() if v in kept_ids},
                "voices": kept_entries,
            }
            (dst_voices / "voices.json").write_text(json.dumps(filtered_reg, indent=2, ensure_ascii=False))
        else:
            src_presets = vsrc / "presets" if (vsrc / "presets").is_dir() else vsrc
            for st_f in sorted(src_presets.glob("*.safetensors")):
                if allowed is None or st_f.stem in allowed:
                    shutil.copy2(st_f, dst_presets / st_f.name)
        attr_src = vsrc / "ATTRIBUTION.md"
        if attr_src.is_file():
            shutil.copy2(attr_src, dst_voices / "ATTRIBUTION.md")

    vocos_meta = _infer_vocos_meta(model)
    cfg = {
        "model_type": "pokka_mini_mlx",
        "version": version,
        "arch": model.arch,
        "quantization_mode": mode,
        "mimi_fp16": mimi_fp16,
        "flow_fp16": flow_fp16,
        "mimi_encoder_only": model.mimi_encoder_only,
        "vocos": vocos_meta,
        "quantization": (
            {
                "scope": "flow_lm.transformer",
                "bits": {"q8": 8, "q6": 6, "q4": 4}[mode],
                "group_size": group_size,
            }
            if mode in ("q8", "q6", "q4")
            else None
        ),
        "compute_dtype": "float16" if mode in ("fp16", "q8", "q6", "q4") else "float32",
        "defaults": {
            "cfg_coef": default_cfg,
            "temp": 0.3,
            "eos_threshold": -4.0,
            "steps_after_eos": 2,
            "min_steps_before_eos": 6,
            "lsd_decode_steps": 1,
            "mimi_chunk_frames": 4 if model.frames_per_step == 1 else 1,
            "sample_rate": 24000,
        },
        "tokenizer_file": tok_name,
        "frontend_pin_file": frontend_pin_file,
        "frontend_assets_dir": assets_dirname,
        "voices_dir": voices_dirname,
    }
    (out / "config.json").write_text(json.dumps(cfg, indent=2))
    model.package_dir = out
    model.package_config = cfg
    return out


def load_mini_mlx_package(pkg_dir: str | Path) -> PokkaMiniMLX:
    pkg = Path(pkg_dir)
    cfg = json.loads((pkg / "config.json").read_text())
    arch = dict(cfg["arch"])
    compute_dtype = mx.float16 if cfg.get("compute_dtype") == "float16" else mx.float32
    mimi_dtype = mx.float16 if cfg.get("mimi_fp16") else mx.float32
    flow_dtype = mx.float16 if cfg.get("flow_fp16") else mx.float32
    mimi_encoder_only = bool(cfg.get("mimi_encoder_only", False))
    model = PokkaMiniMLX(
        **arch,
        mimi_encoder_only=mimi_encoder_only,
        compute_dtype=compute_dtype,
        mimi_dtype=mimi_dtype,
        flow_dtype=flow_dtype,
    )
    if cfg.get("mimi_fp16"):
        model.mimi.apply(lambda x: x.astype(mx.float16) if x.dtype == mx.float32 else x)
    if cfg.get("flow_fp16"):
        model.flow_lm.flow_net.apply(lambda x: x.astype(mx.float16) if x.dtype == mx.float32 else x)
    q = cfg.get("quantization")
    if q is not None:
        nn.quantize(
            model.flow_lm.transformer,
            group_size=q["group_size"],
            bits=q["bits"],
            class_predicate=lambda _, m: isinstance(m, nn.Linear),
        )
    vocos_meta = cfg.get("vocos")
    if vocos_meta is not None:
        model.vocos = _build_vocos_from_meta(vocos_meta)
        model.vocos_meta = dict(vocos_meta)

    weights = mx.load(str(pkg / "model.safetensors"))
    model.load_weights(list(weights.items()), strict=True)
    _refresh_convtr_caches(model)
    mx.eval(model.parameters())
    model.package_dir = pkg
    model.package_config = cfg
    return model
