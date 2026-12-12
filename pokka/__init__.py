"""Pokka v5 — compact, fast, streaming 25-language TTS."""

from pokka.constants import LANGUAGES, VARIETIES, V5_VOCAB_SIZE
from pokka.frontend import PokkaV5Frontend, clean_text, normalize_text

__all__ = [
    "LANGUAGES",
    "VARIETIES",
    "V5_VOCAB_SIZE",
    "PokkaV5Frontend",
    "clean_text",
    "normalize_text",
]

try:
    from pokka.inference import (
        PokkaMiniMLX,
        PokkaTTS,
        load_mini_from_torch_safetensors,
        load_mini_mlx_package,
        load_vocos_from_torch_safetensors,
        save_mini_mlx_package,
        split_text_for_tts,
    )

    __all__ += [
        "PokkaMiniMLX",
        "PokkaTTS",
        "load_mini_from_torch_safetensors",
        "load_mini_mlx_package",
        "load_vocos_from_torch_safetensors",
        "save_mini_mlx_package",
        "split_text_for_tts",
    ]
except ModuleNotFoundError as exc:
    if exc.name not in ("mlx", "mlx.core", "mlx.nn"):
        raise
