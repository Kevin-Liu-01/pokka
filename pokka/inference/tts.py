"""High-level PokkaTTS inference wrapper for Apple Silicon MLX bundles."""

from __future__ import annotations

from pathlib import Path
from typing import Any, Iterator

import mlx.core as mx
import numpy as np

from pokka.frontend import PokkaV5Frontend
from pokka.inference.mlx_model import PokkaMiniMLX, load_mini_mlx_package

_HF_SUBFOLDERS = {
    "pokka": "pokka-mlx-q4",
    "default": "pokka-mlx-q4",
    "flagship": "pokka-mlx-q4",
    "421m": "pokka-mlx-q4",
    "mini": "pokka-mini-mlx-q4",
    "pokka-mini": "pokka-mini-mlx-q4",
    "mini-12l": "pokka-mini-mlx-q4",
    "12l": "pokka-mini-mlx-q4",
}

_LEGACY_LOCAL_SUBFOLDERS = {
    "pokka-mlx-q4": "pokka-v5-421m-mlx-q4",
    "pokka-mini-mlx-q4": "pokka-mini-v5-12l-mlx-q4",
}


class PokkaTTS:
    """Self-contained Pokka TTS engine combining MLX model, Pokka Vocos, voices, and frontend."""

    SAMPLE_RATE = 24000

    def __init__(self, model: PokkaMiniMLX, frontend: PokkaV5Frontend):
        self.model = model
        self.frontend = frontend
        self._denoiser: Any = None
        self._denoiser_repo: str | None = None

    @classmethod
    def from_pretrained(
        cls,
        path_or_repo: str | Path = "bgub/pokka",
        *,
        variant: str = "pokka",
        revision: str | None = None,
        token: str | bool | None = None,
    ) -> "PokkaTTS":
        """Load a Pokka MLX bundle from a local directory or HuggingFace repo ID.

        Args:
            path_or_repo: Local path to an exported MLX bundle directory, or a HuggingFace
                repo ID such as ``"bgub/pokka"``.
            variant: Bundle variant when downloading from a unified HuggingFace repo
                (``"pokka"`` / ``"flagship"`` for 25-language Pokka, ``"mini"`` for
                15-language Pokka Mini, or an explicit subfolder name).
            revision: Optional HuggingFace git revision.
            token: Optional HuggingFace auth token (needed for private repos).
        """
        local = Path(path_or_repo)
        if local.exists():
            pkg_dir = local
            if not (pkg_dir / "config.json").exists():
                sub = _HF_SUBFOLDERS.get(variant, variant)
                legacy_sub = _LEGACY_LOCAL_SUBFOLDERS.get(sub)
                if (pkg_dir / sub / "config.json").exists():
                    pkg_dir = pkg_dir / sub
                elif legacy_sub and (pkg_dir / legacy_sub / "config.json").exists():
                    pkg_dir = pkg_dir / legacy_sub
        else:
            from huggingface_hub import snapshot_download

            sub = _HF_SUBFOLDERS.get(variant, variant)
            snap = Path(
                snapshot_download(
                    repo_id=str(path_or_repo),
                    allow_patterns=[f"{sub}/*"],
                    revision=revision,
                    token=token,
                )
            )
            pkg_dir = snap / sub

        model = load_mini_mlx_package(pkg_dir)
        tok_path = pkg_dir / "tokenizer-v5.json"
        assets_dir = pkg_dir / "assets"
        pin_path = pkg_dir / "frontend-pin.json"
        if tok_path.exists() and assets_dir.exists():
            frontend = PokkaV5Frontend(
                tokenizer_path=tok_path,
                assets_dir=assets_dir,
                pin_path=pin_path if pin_path.exists() else None,
            )
        else:
            frontend = PokkaV5Frontend()
        return cls(model=model, frontend=frontend)

    def list_voices(self) -> list[str]:
        return self.model.list_voices()

    def voice_info(self, voice_id: str) -> dict[str, Any] | None:
        return self.model.voice_info(voice_id)

    def load_voice(self, voice: str | Path, *, variety: str | None = None) -> mx.array:
        return self.model.load_voice(voice, variety=variety)

    def _get_denoiser(self, repo_id: str) -> Any:
        if self._denoiser is None or self._denoiser_repo != repo_id:
            from mlx_audio.sts.utils import load_model as load_sts_model

            self._denoiser = load_sts_model(repo_id)
            self._denoiser_repo = repo_id
        return self._denoiser

    def encode_voice(
        self,
        wav_24k: np.ndarray | str | Path,
        max_seconds: float = 5.0,
        *,
        sample_rate: int = 24000,
        denoise: bool = False,
        denoiser_repo: str = "mlx-community/DeepFilterNet-mlx",
    ) -> mx.array:
        """Encode a reference audio clip (array or file path) into a Pokka voice latent.

        Args:
            wav_24k: Mono/stereo float waveform or path to an audio file.
            max_seconds: Maximum duration (seconds) to encode (default 5.0).
            sample_rate: Sample rate of ``wav_24k`` when passing a NumPy array (default 24000).
            denoise: If True, run lightweight speech enhancement (``DeepFilterNet-mlx``,
                ~70 ms on M4 Pro) on the reference clip before Mimi encoding. Significantly
                improves output naturalness when cloning noisy microphone recordings.
            denoiser_repo: HuggingFace repo ID or local path for the MLX denoiser.
        """
        from scipy.signal import resample_poly

        if isinstance(wav_24k, (str, Path)):
            import soundfile as sf

            wav, sr = sf.read(wav_24k, dtype="float32")
        else:
            wav = np.asarray(wav_24k, dtype=np.float32)
            sr = int(sample_rate)

        if wav.ndim > 1:
            wav = wav.mean(axis=-1)

        # Trim before denoising/resampling (keep a tiny margin for filter warm-up)
        max_in = int(round((max_seconds + 0.25) * sr))
        if len(wav) > max_in:
            wav = wav[:max_in]

        if denoise:
            df = self._get_denoiser(denoiser_repo)
            df_sr = int(df.config.sample_rate)
            wav_df = resample_poly(wav, df_sr, sr).astype(np.float32) if sr != df_sr else wav
            wav = np.asarray(df.enhance_array(wav_df), dtype=np.float32)
            sr = df_sr

        if sr != self.SAMPLE_RATE:
            wav = resample_poly(wav, self.SAMPLE_RATE, sr).astype(np.float32)

        return self.model.encode_voice(wav, max_seconds=max_seconds)

    def _resolve_voice(
        self,
        voice: str | Path | mx.array | None,
        lang: str,
        variety: str | None,
    ) -> mx.array:
        if isinstance(voice, mx.array):
            return voice
        if voice is None:
            return self.model.load_voice(lang, variety=variety)
        return self.model.load_voice(voice, variety=variety)

    def generate(
        self,
        text: str,
        lang: str = "en",
        *,
        voice: str | Path | mx.array | None = None,
        variety: str | None = None,
        temp: float = 0.25,
        **kwargs,
    ) -> tuple[np.ndarray, dict[str, Any]]:
        """Synthesize arbitrary-length text into a 24 kHz float32 waveform."""
        v = self._resolve_voice(voice, lang, variety)
        return self.model.generate_text(
            text,
            lang,
            v,
            frontend=self.frontend,
            variety=variety,
            temp=temp,
            **kwargs,
        )

    def stream(
        self,
        text: str,
        lang: str = "en",
        *,
        voice: str | Path | mx.array | None = None,
        variety: str | None = None,
        temp: float = 0.25,
        **kwargs,
    ) -> Iterator[np.ndarray]:
        """Stream 24 kHz float32 audio chunks for arbitrary-length text."""
        v = self._resolve_voice(voice, lang, variety)
        return self.model.stream_text(
            text,
            lang,
            v,
            frontend=self.frontend,
            variety=variety,
            temp=temp,
            **kwargs,
        )
