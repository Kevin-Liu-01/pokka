"""Compatibility wrapper forwarding to `post-training/export_bundle.py` (pure NumPy/PyTorch)."""

from __future__ import annotations

import importlib.util
import warnings
from pathlib import Path


def main() -> None:
    warnings.warn(
        "post-training/export_mlx_bundle.py is deprecated; use post-training/export_bundle.py instead.",
        DeprecationWarning,
        stacklevel=2,
    )
    target = Path(__file__).with_name("export_bundle.py")
    spec = importlib.util.spec_from_file_location("export_bundle", target)
    assert spec is not None and spec.loader is not None
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    mod.main()


if __name__ == "__main__":
    main()
