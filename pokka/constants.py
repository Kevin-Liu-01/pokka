"""Shared constants for Pokka v5 (25 languages, 10 varieties, 12,160-token vocab)."""

from __future__ import annotations

import os
from pathlib import Path

# Canonical 25-language order (indices 0..14 match Shared-15; 15..24 are Flagship-only).
LANGUAGES = [
    "en", "cs", "es", "ar", "ru",
    "fr", "pt", "de", "it", "zh",
    "ja", "ko", "hi", "tr", "id",
    "pl", "nl", "vi", "fa", "uk",
    "yue", "sv", "ur", "th", "bn",
]
LANG_TO_IDX = {lang: i for i, lang in enumerate(LANGUAGES)}
LANG_TOKENS = [f"<|lang:{lang}|>" for lang in LANGUAGES]

# Canonical 10 varieties (indices 1..7 are PT/AR dialects; 8..10 are EN accents).
V4_VARIETIES = [
    "pt-BR",
    "pt-PT",
    "ar-MSA",
    "ar-EG",
    "ar-LEV",
    "ar-GLF",
    "ar-MAG",
]
EN_VARIETIES = [
    "en-US",
    "en-GB",
    "en-AU",
]
VARIETIES = list(V4_VARIETIES) + list(EN_VARIETIES)
VARIETY_TO_IDX = {v: i + 1 for i, v in enumerate(VARIETIES)}  # 0 = unspecified/generic
VARIETY_TOKENS = [f"<|var:{v}|>" for v in VARIETIES]
VARIETY_TO_LANG = {v: v.split("-", 1)[0] for v in VARIETIES}

# Languages with phonetic / lexical-stress / diacritic routing in PokkaV5Frontend.
CJK_LANGUAGES = frozenset(("zh", "yue", "ja", "ko"))
PHONETIC_LANGUAGES = ("en", "fr", "zh", "yue", "ja", "ko")

# Mimi codec provenance pin.
CODEC_HASH = "29335a056899c615a95664894c691222d4eb3b2c060009bacbaf0f676cb8ce2b"

# Balanced v5 language sampling shares across 25 languages.
_EN_SHARE = 0.065
_CS_SHARE = 0.055
_OTHER_LANG_SHARE = (1.0 - _EN_SHARE - _CS_SHARE) / (len(LANGUAGES) - 2)
LANGUAGE_SHARES = [
    _EN_SHARE if lang == "en"
    else _CS_SHARE if lang == "cs"
    else _OTHER_LANG_SHARE
    for lang in LANGUAGES
]


def compute_temperature_shares(
    hours_by_lang: dict[str, float],
    alpha: float = 0.6,
    en_boost: float = 1.15,
    cs_boost: float = 1.05,
) -> list[float]:
    """Compute temperature-smoothed sampling shares p_i proportional to hours_i ** alpha."""
    raw = []
    for lang in LANGUAGES:
        h = max(1e-6, float(hours_by_lang[lang]))
        w = h ** alpha
        if lang == "en":
            w *= en_boost
        elif lang == "cs":
            w *= cs_boost
        raw.append(w)
    total = sum(raw)
    return [w / total for w in raw]


# V5 tokenizer & frontend asset paths (resolved relative to installed `pokka` package).
V5_VOCAB_SIZE = 12160
V5_DIR = Path(__file__).resolve().parent / "frontend"
V5_ASSETS_DIR = V5_DIR / "assets"
V5_TOKENIZER_PATH = V5_DIR / "tokenizer-v5.json"
V5_FRONTEND_PIN_PATH = V5_DIR / "frontend-pin.json"

# Default dataset roots (overridable via env vars or CLI `--data-root`).
V4_VOCAB_SIZE = 12000
V4_TOKENIZER_PATH = Path("rc/multilingual_v4/tokenizer-12k.json")
V4_ROOT = Path(os.environ.get("POKKA_V4_ROOT", "data/multilingual25-v4"))
V5_ROOT = Path(os.environ.get("POKKA_V5_ROOT", "data/multilingual25-v5"))

# Bundled permissive dictionary asset filenames inside V5_ASSETS_DIR.
ASSET_FILES = {
    "en_us": "en_us.json.gz",
    "en_gb": "en_gb.json.gz",
    "fr_ipa": "fr_ipa.json.gz",
    "ru_stress": "ru_stress.json.gz",
    "zh_phrases": "zh_phrases.json.gz",
}

__all__ = [
    "ASSET_FILES",
    "CJK_LANGUAGES",
    "CODEC_HASH",
    "EN_VARIETIES",
    "LANG_TO_IDX",
    "LANG_TOKENS",
    "LANGUAGES",
    "LANGUAGE_SHARES",
    "PHONETIC_LANGUAGES",
    "V4_ROOT",
    "V4_TOKENIZER_PATH",
    "V4_VARIETIES",
    "V4_VOCAB_SIZE",
    "V5_ASSETS_DIR",
    "V5_DIR",
    "V5_FRONTEND_PIN_PATH",
    "V5_ROOT",
    "V5_TOKENIZER_PATH",
    "V5_VOCAB_SIZE",
    "VARIETIES",
    "VARIETY_TO_IDX",
    "VARIETY_TO_LANG",
    "VARIETY_TOKENS",
    "compute_temperature_shares",
]
