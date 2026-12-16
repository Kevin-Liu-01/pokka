"""Compatibility imports for users of the original standalone Rust extension."""

from pokka._native import (
    Frontend,
    PokkaEngine,
    Trimmer,
    __version__,
    split_text_for_tts,
)

__all__ = ["Frontend", "PokkaEngine", "Trimmer", "__version__", "split_text_for_tts"]
