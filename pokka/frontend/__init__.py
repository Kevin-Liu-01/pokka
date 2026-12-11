"""Unified Pokka v5 text normalization and phonetic/stress frontend."""

from pokka.frontend.cjk import (
    ARABIC_OPTIONAL_DIACRITICS_RE,
    CONTROLS,
    JAMO,
    ONSETS,
    PINYIN,
    RIMES,
    RUNS,
    has_arabic_diacritics,
    strip_arabic_diacritics,
)
from pokka.frontend.frontend import PokkaV5Frontend
from pokka.frontend.normalizer import NORMALIZER_VERSION, clean_text, normalize_text

__all__ = [
    "ARABIC_OPTIONAL_DIACRITICS_RE",
    "CONTROLS",
    "JAMO",
    "NORMALIZER_VERSION",
    "ONSETS",
    "PINYIN",
    "PokkaV5Frontend",
    "RIMES",
    "RUNS",
    "clean_text",
    "has_arabic_diacritics",
    "normalize_text",
    "strip_arabic_diacritics",
]
