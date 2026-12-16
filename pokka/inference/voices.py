"""Preset registry and voice file handling for Pokka inference."""

import json
from collections.abc import Callable
from pathlib import Path
from typing import Any

import numpy as np


def read_voice_tensor(path: Path, load_safetensors: Callable) -> Any:
    """Read a single voice with the backend's native safetensors loader."""
    if path.suffix == ".npy":
        data = np.load(path)
    else:
        tensors = load_safetensors(str(path))
        if "voice_latents" in tensors:
            data = tensors["voice_latents"]
        elif len(tensors) == 1:
            data = next(iter(tensors.values()))
        else:
            raise ValueError(f"Expected 'voice_latents' tensor in {path}, got {list(tensors)}")
    if data.ndim == 3 and data.shape[0] == 1:
        data = data[0]
    if data.ndim != 2 or data.shape[1] != 32:
        raise ValueError(f"Expected voice tensor shape (T, 32), got {tuple(data.shape)} from {path}")
    return data


class VoicePresets:
    package_dir: Path | None
    package_config: dict[str, Any] | None

    def _voices_root(self) -> Path | None:
        if self.package_dir is None:
            return None
        vdir = (self.package_config or {}).get("voices_dir") or "voices"
        p = Path(self.package_dir) / vdir
        return p if p.is_dir() else None

    @staticmethod
    def _load_voices_registry(root: Path | None) -> dict[str, Any]:
        if root is None:
            return {}
        reg_path = root / "voices.json"
        if not reg_path.is_file():
            return {}
        return json.loads(reg_path.read_text(encoding="utf-8"))

    def list_voices(self) -> list[str]:
        """Return bundled voice preset IDs (e.g. ['en-us-f', 'en-gb-m', 'fr', ...])."""
        root = self._voices_root()
        reg = self._load_voices_registry(root)
        if "voices" in reg:
            return [str(v["id"]) for v in reg["voices"]]
        if root is None:
            return []
        presets_dir = root / "presets" if (root / "presets").is_dir() else root
        return sorted(p.stem for p in presets_dir.glob("*.safetensors"))

    def voice_info(self, voice_id: str) -> dict[str, Any] | None:
        """Return metadata dict for a bundled preset ID, or None if not found."""
        reg = self._load_voices_registry(self._voices_root())
        want = voice_id.lower()
        for v in reg.get("voices", []):
            if str(v.get("id", "")).lower() == want:
                return dict(v)
        return None

    def load_voice(self, voice: str | Path, *, variety: str | None = None) -> Any:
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
        reg = self._load_voices_registry(root)
        by_id = {str(v["id"]).lower(): v for v in reg.get("voices", [])}
        def_var = {k.lower(): v for k, v in reg.get("default_by_variety", {}).items()}
        def_lang = {k.lower(): v for k, v in reg.get("default_by_lang", {}).items()}

        key = str(voice).strip().lower()
        accent = variety.strip().lower() if variety else None
        if key in by_id:
            resolved_id = by_id[key]["id"]
        elif accent is not None and accent in def_var and key in ("en", "ar", "pt", accent):
            resolved_id = def_var[accent]
        else:
            resolved_id = def_var.get(key, def_lang.get(key))

        if resolved_id is not None:
            entry = by_id.get(resolved_id.lower())
            rel = (entry or {}).get("preset_file") or f"presets/{resolved_id}.safetensors"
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
