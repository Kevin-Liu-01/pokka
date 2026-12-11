"""Integration & parity tests for the pure-Rust `pokka_rs` runtime (CPU SIMD + Rust v5 frontend)."""

from pathlib import Path

import numpy as np
import pytest

pokka_rs = pytest.importorskip("pokka_rs")

BUNDLE_DIR = Path("outputs/pokka-mini-v5-12l-mlx-q4")
WEB_BUNDLE_DIR = Path("outputs/pokka-mini-v5-12l-web")


@pytest.mark.skipif(not BUNDLE_DIR.is_dir(), reason="Local Mini-12L bundle not present")
def test_pokka_rs_frontend_exact_parity_with_python():
    from pokka.frontend import PokkaV5Frontend

    py_fe = PokkaV5Frontend()
    eng = pokka_rs.PokkaEngine(str(BUNDLE_DIR), q8_flow=True, load_frontend=True)

    cases = [
        ("en", "en-US", "Good morning! Your meeting with Dr. Chen starts at nine."),
        ("en", "en-GB", "The colonel's schedule in Worcestershire includes twenty-five guests."),
        ("en", "en-US", "The bass player wound the lead rope around the bow."),
        ("en", "en-US", "Total cost is $1,482.50, up 12.5% from 2024."),
        ("en", "en-US", "Your meeting with Dr. Chen starts at 9:00, and the total estimate is $1,482.50."),
        ("en", "en-US", "Let's meet at 9:00 AM, 2:30 PM, 12:05 pm, or 14:45."),
        ("en", "en-US", "It takes 10-15 minutes, around 3:15 a.m. in 2026."),
        ("en", "en-US", "Running locally in WebAssembly and WebGPU on CPU/GPU at 50x speed."),
        ("fr", None, "Aujourd'hui, l'assistant parle français avec une voix naturelle."),
        ("ru", None, "Сегодня прекрасная погода в Москве."),
        ("de", None, "Guten Morgen! Das Wetter ist heute wunderbar."),
        ("es", None, "Hola, bienvenidos a la demostración de síntesis de voz."),
        ("ko", None, "안녕하세요, 반갑습니다."),
    ]
    for lang, variety, text in cases:
        py_ids = py_fe.encode(lang, text, variety=variety)
        rs_ids = eng.encode(text, lang=lang, variety=variety)
        assert rs_ids == py_ids, f"Mismatch for {lang}/{variety}: {text}"


@pytest.mark.skipif(not BUNDLE_DIR.is_dir(), reason="Local Mini-12L bundle not present")
def test_pokka_rs_generate_end_to_end():
    eng = pokka_rs.PokkaEngine(str(BUNDLE_DIR), q8_flow=True, load_frontend=True)
    assert len(eng.list_voices()) >= 15
    wav, stats = eng.generate(
        "Good morning! Your meeting with Dr. Chen starts at nine.",
        lang="en",
        variety="en-US",
    )
    assert wav.dtype == np.float32
    assert wav.ndim == 1 and len(wav) > 24000
    assert np.isfinite(wav).all()
    assert 0.01 < float(np.sqrt(np.mean(wav**2))) < 0.5
    assert stats["speed_xrt"] > 2.0


@pytest.mark.skipif(not WEB_BUNDLE_DIR.is_dir(), reason="Slim web bundle not present")
def test_pokka_rs_slim_web_bundle():
    eng = pokka_rs.PokkaEngine(str(WEB_BUNDLE_DIR), q8_flow=False, load_frontend=True)
    wav, stats = eng.generate("Hello from the compact web bundle.", lang="en", variety="en-US")
    assert wav.dtype == np.float32 and len(wav) > 12000
    assert np.isfinite(wav).all()
    assert stats["speed_xrt"] > 2.0
