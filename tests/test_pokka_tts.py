"""Tests for top-level `pokka` package exports and `PokkaTTS` high-level API."""

from __future__ import annotations

from pathlib import Path

import numpy as np
import pytest

import pokka
from pokka import LANGUAGES, VARIETIES, PokkaTTS, PokkaV5Frontend


def test_top_level_exports_and_default_frontend() -> None:
    assert len(LANGUAGES) == 25
    assert len(VARIETIES) == 10
    fe = PokkaV5Frontend()
    ids = fe.encode("en", "Dr. Smith paid $1,482.50 in 2026.", variety="en-US")
    assert len(ids) > 5
    assert hasattr(pokka, "PokkaTTS")
    assert hasattr(pokka, "load_mini_mlx_package")


def test_pokka_tts_from_pretrained_local_bundle() -> None:
    bundle = Path("outputs/pokka-mini-v5-12l-mlx-q4")
    if not bundle.exists():
        pytest.skip("Local Mini 12L MLX bundle not present")

    tts = PokkaTTS.from_pretrained(bundle)
    voices = tts.list_voices()
    assert len(voices) == 30
    assert "en-gb-m" in voices

    wav, info = tts.generate(
        "Hello from Pokka v5.",
        lang="en",
        voice="en-gb-m",
        variety="en-GB",
        temp=0.25,
    )
    assert isinstance(wav, np.ndarray)
    assert wav.dtype == np.float32
    assert len(wav) > 2400
    assert info["seconds"] > 0.1
    assert info["rt"] > 1.0


def test_pokka_tts_encode_voice_with_denoise(tmp_path: Path) -> None:
    bundle = Path("outputs/pokka-mini-v5-12l-mlx-q4")
    ref_clip = Path("outputs/v4-benchmark-smoke/seed-references/en/prompt-wavs/common_voice_en_573135.wav")
    if not bundle.exists() or not ref_clip.exists():
        pytest.skip("Local Mini 12L bundle or sample reference clip not present")

    tts = PokkaTTS.from_pretrained(bundle)
    v_raw = tts.encode_voice(ref_clip, max_seconds=5.0, denoise=False)
    v_den = tts.encode_voice(ref_clip, max_seconds=5.0, denoise=True)
    assert tts._denoiser is not None
    assert v_raw.shape == v_den.shape
    assert v_den.ndim == 2 and v_den.shape[1] == 32
    assert float(np.max(np.abs(np.asarray(v_raw) - np.asarray(v_den)))) > 1e-3
    assert np.isfinite(np.asarray(v_den)).all()

