"""Shared pytest fixtures for local test runs without cluster-only assets."""

from __future__ import annotations

from pathlib import Path

import pytest

REPO_ROOT = Path(__file__).resolve().parent.parent


@pytest.fixture(scope="session")
def mimi_weights_path(tmp_path_factory: pytest.TempPathFactory) -> str:
    """Return `rc/assets/mimi.safetensors` when present, else a deterministic dummy checkpoint."""
    real_path = REPO_ROOT / "rc" / "assets" / "mimi.safetensors"
    if real_path.is_file():
        return str(real_path)
    import safetensors.torch
    from pocket_tts.models.mimi import build_mimi
    from pocket_tts.utils.config import load_config

    cfg = load_config(REPO_ROOT / "training" / "configs" / "model_421m.yaml")
    mimi = build_mimi(cfg.mimi)
    out = tmp_path_factory.mktemp("mimi") / "mimi.safetensors"
    safetensors.torch.save_file({f"mimi.{k}": v.contiguous() for k, v in mimi.state_dict().items()}, str(out))
    return str(out)
