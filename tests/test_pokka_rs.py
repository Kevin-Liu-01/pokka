"""Integration & parity tests for the pure-Rust `pokka_rs` runtime (CPU SIMD + Rust v5 frontend)."""

from pathlib import Path

import numpy as np
import pytest

from pokka import _native as pokka_rs

BUNDLE_DIR = Path("outputs/hf-release-pokka-1.0/pokka-mini-q8")
WEB_BUNDLE_DIR = Path("outputs/hf-release-pokka-1.0/pokka-mini-web")


@pytest.mark.skipif(not BUNDLE_DIR.is_dir(), reason="Local Mini-12L bundle not present")
def test_pokka_rs_frontend_exact_parity_with_python():
    from pokka.frontend import PokkaV5Frontend
    from pokka.frontend.normalizer import normalize_text

    py_fe = PokkaV5Frontend(
        tokenizer_path=BUNDLE_DIR / "tokenizer-v5.json",
        assets_dir=BUNDLE_DIR / "assets",
        verify_pin=False,
    )
    eng = pokka_rs.PokkaEngine(str(BUNDLE_DIR), q8_flow=True, load_frontend=True)
    en_us_lex, _ = py_fe._get_en_dict("en-US")
    en_gb_lex, _ = py_fe._get_en_dict("en-GB")

    cases = [
        ("en", "en-US", "Good morning! Your meeting with Dr. Chen starts at nine."),
        ("en", "en-GB", "The colonel's schedule in Worcestershire includes twenty-five guests."),
        ("en", "en-US", "The bass player wound the lead rope around the bow."),
        ("en", "en-US", "Total cost is $1,482.50, up 12.5% from 2024."),
        ("en", "en-US", "Call 555-123-4567 at 9:00, 9:00 AM, 2:30 pm, 12:05 a.m., or 8 PM."),
        ("en", "en-US", "Cost is $1,482.50, -$5.20, +$1.01, $2.5 million, £42.50, €100, and ¥5000."),
        ("en", "en-GB", "Temperature dropped to -12.5°C and -$5.20, down -3.5%."),
        ("en", "en-AU", "It's -4°C, +3.5%, 1st, 2nd, 3rd, 12th, 21st, 40th."),
        ("en", "en-US", "In the 1990s and 2000s, audio ran at 24 kHz, 100 km/h, 45°, 1 ms, 50 ms, 16 GB."),
        ("en", "en-US", "Speed is measured in km/h, mph, m/s, and kg/m3."),
        ("en", "en-US", "Dr. Chen, Prof. Smith, and St. Patrick met at 42 Main St., Oak Ave., Park Blvd., and Hill Rd."),
        ("en", "en-US", "See Fig. 3, Vol. 2, No. 5, Ph.D., Inc., Corp., Ltd., Jr., Sr., vs., etc., e.g., i.e., approx. 10."),
        ("en", "en-US", "The U.S.A. and F.B.I. use NASA, NATO, AI, API, CPU/GPU, 4K, 5G, MP3, CO2, H2O, FP16, BF16, INT8, Q3, 3D."),
        ("en", "en-US", "STOP RIGHT NOW AND LISTEN TO THE US NEWS ABOUT NASA."),
        ("en", "en-US", "Add 1/2 cup and 3/4 teaspoon from 1776, 1805, 1900, 1999, 2000, 2008, 2026."),
        ("en", "en-US", "Dr. Chen scheduled the follow-up at 3:45 PM on Oct. 14, 2026 in Suite 402B."),
        ("en", "en-US", "Ranges like 10-15 and +42 or 1234567890123456."),
        ("fr", None, "Aujourd'hui, l'assistant parle français avec une voix naturelle."),
        ("fr", None, "Rendez-vous à 14h30 ou 1h05 ou 0h, salle n° 12."),
        ("fr", None, "Le prix est 42,50 €, €100, 15,75 $, -3,5%, 1er, 1ère, 2ème, 5ème, 9ème."),
        ("fr", None, "M. Dupont, Mme Martin, Dr. Moreau, Prof. Blanc et St. Michel prennent le TGV de la SNCF à 300 km/h."),
        ("fr", None, "Les nombres 70, 71, 80, 85, 91, 99, 200, 205, 1000, 2000, 1000000 et 37,5."),
        ("zh", None, "2020-2025年和2026年增长了37.5%，编号042122，共有1050人，Taipei 101大楼。"),
        ("ru", None, "Сегодня прекрасная погода в Москве."),
        ("ru", None, "Скорость 120 км/ч и 90 km/h в Москве."),
        ("de", None, "Steigerung um 15,2% bei 130 km/h."),
        ("es", None, "Subió un 12,5% a 120 km/h."),
        ("it", None, "Aumento del 8,5% a 110 km/h."),
        ("pt", None, "Crescimento de 9,5% a 100 km/h."),
        ("ko", None, "안녕하세요, 반갑습니다."),
    ]
    for lang, variety, text in cases:
        lex = en_gb_lex if variety in ("en-GB", "en-AU") else (en_us_lex if lang == "en" else None)
        py_norm = normalize_text(text, lang, en_known_words=lex, variety=variety)
        rs_norm = eng.normalize(text, lang=lang, variety=variety)
        assert rs_norm == py_norm, f"Normalizer mismatch [{lang}/{variety}]:\n  PY: {py_norm}\n  RS: {rs_norm}"
        py_ids = py_fe.encode_batch(lang, [text], variety=variety, allow_overrides=True)[0]
        rs_ids = eng.encode(text, lang=lang, variety=variety)
        assert rs_ids == py_ids, f"Token mismatch [{lang}/{variety}]: {text}"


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
