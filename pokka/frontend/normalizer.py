"""Shared Rust normalizer and compatibility helpers for training scripts."""

from pokka._native import (
    NORMALIZER_VERSION,
    clean_text,
    en_decimal_to_words,
    en_digits_to_words,
    en_int_to_words,
    en_ordinal_to_words,
    en_year_to_words,
    fr_decimal_to_words,
    fr_int_to_words,
    fr_ordinal_to_words,
    normalize_text,
    zh_int_to_words,
)


def normalize_en(text, known_words=None, *, variety=None):
    return normalize_text(text, "en", en_known_words=known_words, variety=variety)


def normalize_fr(text):
    return normalize_text(text, "fr")


def normalize_zh(text):
    return normalize_text(text, "zh")


def normalize_yue(text):
    return normalize_text(text, "yue")


__all__ = [
    "NORMALIZER_VERSION",
    "clean_text",
    "en_decimal_to_words",
    "en_digits_to_words",
    "en_int_to_words",
    "en_ordinal_to_words",
    "en_year_to_words",
    "fr_decimal_to_words",
    "fr_int_to_words",
    "fr_ordinal_to_words",
    "normalize_en",
    "normalize_fr",
    "normalize_text",
    "normalize_yue",
    "normalize_zh",
    "zh_int_to_words",
]
