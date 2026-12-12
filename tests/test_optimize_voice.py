"""Unit tests for Pokka v5 soft-prompt voice optimization utilities."""

from __future__ import annotations

import numpy as np
import torch

from pokka.train_lib.optimize_voice import _collate_clips


def test_collate_clips_preserves_positive_eos_tail_for_longest_clip() -> None:
    """Every clip, including the longest (and equal-length batches), must have a False tail frame."""
    c1 = (np.ones((20, 32), dtype=np.float16), np.array([1, 2, 3], dtype=np.int32))
    c2 = (np.ones((35, 32), dtype=np.float16), np.array([4, 5], dtype=np.int32))
    lat, mask, texts = _collate_clips([c1, c2], torch.device("cpu"))
    assert lat.shape == (2, 36, 32)
    assert mask.shape == (2, 36)
    assert mask[0, :20].all() and not mask[0, 20:].any()
    assert mask[1, :35].all() and not mask[1, 35]
    assert len(texts) == 2

    # Equal-length batch must also retain a False tail frame on all items
    lat_eq, mask_eq, _ = _collate_clips([c1, c1], torch.device("cpu"))
    assert lat_eq.shape == (2, 21, 32)
    assert mask_eq[:, :20].all()
    assert not mask_eq[:, 20].any()
