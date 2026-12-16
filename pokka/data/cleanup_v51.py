"""Training-only v5 experiments. No changes to cache arrays, speaker pools or RNG state."""

import copy
import hashlib
import json
from pathlib import Path

import numpy as np

from pokka.data.cache import Sampler
from pokka.data.cleanup_v51_manifest import check_root, target_ids, voice_rows


def load_exclusion_ids(path: str | Path, a: dict, languages: list[str]) -> frozenset[int]:
    """Load verified exclusion row indices from `.jsonl` (audit exclusions) or `.json` (pinned targets)."""
    p = Path(path)
    if p.suffix == ".json":
        return target_ids(p, a, languages)

    n = len(a["split"])
    has_db_id = "db_id" in a
    ids: set[int] = set()
    for line_no, raw in enumerate(p.read_text().splitlines(), 1):
        line = raw.strip()
        if not line:
            continue
        row = json.loads(line)
        i = int(row["i"])
        if i in ids:
            raise ValueError(f"Duplicate excluded row id {i} at {p}:{line_no}")
        if not (0 <= i < n and int(a["split"][i]) == 0):
            raise ValueError(f"Excluded row {i} out of range or not in train split at {p}:{line_no}")
        if has_db_id and "db_id" in row and int(a["db_id"][i]) != int(row["db_id"]):
            raise ValueError(
                f"Excluded row {i} db_id mismatch: cache={a['db_id'][i]} vs file={row['db_id']}"
            )
        if "lang" in row and languages[int(a["language"][i])] != row["lang"]:
            raise ValueError(
                f"Excluded row {i} lang mismatch: cache={languages[int(a['language'][i])]} vs file={row['lang']}"
            )
        if "frames" in row and int(a["frames"][i]) != int(row["frames"]):
            raise ValueError(
                f"Excluded row {i} frames mismatch: cache={a['frames'][i]} vs file={row['frames']}"
            )
        ids.add(i)
    if not ids:
        raise ValueError(f"No exclusion rows found in {p}")
    return frozenset(ids)


def apply_exclusions(cache, exclude_path: str | Path) -> frozenset[int]:
    """Zero out sampling weights for verified bad rows in `cache` without modifying cache files on disk."""
    excluded = load_exclusion_ids(exclude_path, cache.a, cache.meta["languages"])
    cache.weights[list(excluded)] = 0.0
    return excluded


def activity(db):
    """0 = quiet, 1 = uncertain, 2 = clear energy. One symbol per 80 ms Mimi frame."""
    windows = np.asarray(db).reshape(-1, 4)
    if not np.isfinite(windows).all():
        raise ValueError("Non-finite voice energy")
    return "".join(
        "2" if peak >= -40 else "1" if peak >= -50 else "0"
        for peak in windows.max(axis=1)
    )


def retry(mask, i, start, length):
    """Move only wholly quiet crops. Keep original if no clear same-length alternative."""
    if not mask or not length or mask.count("0", start, start + length) != length:
        return start
    choices = [
        s for s in range(len(mask) - length + 1) if mask.count("2", s, s + length) >= 2
    ]
    if not choices:
        return start
    key = f"v51/{i}/{start}/{length}".encode()
    return choices[
        int.from_bytes(hashlib.blake2b(key, digest_size=8).digest(), "little")
        % len(choices)
    ]


class CleanupSampler(Sampler):
    def __init__(
        self,
        cache,
        seed=470,
        split=0,
        *args,
        exclude=None,
        excluded_ids=None,
        voices=None,
        **kwargs,
    ):
        self.excluded = frozenset()
        self.masks = {}
        view = cache
        if split == 0 and (exclude is not None or excluded_ids is not None or voices is not None):
            if exclude is not None or voices is not None:
                check_root(cache.root)
            if exclude is not None:
                path = Path(exclude)
                loader = load_exclusion_ids if path.suffix == ".jsonl" else target_ids
                self.excluded = loader(path, cache.a, cache.meta["languages"])
            elif excluded_ids is not None:
                self.excluded = frozenset(int(i) for i in excluded_ids)
            if self.excluded:
                # Sampler builds its primary groups once. The real split remains intact for references.
                view = copy.copy(cache)
                split_ids = cache.a["split"].copy()
                split_ids[list(self.excluded)] = 1
                view.a = {**cache.a, "split": split_ids}
            if voices is not None:
                path, sha = voices
                self.masks = voice_rows(Path(path), sha, cache.a)
        super().__init__(view, seed, split, *args, **kwargs)
        self.c = cache
        if self.excluded and not self.groups:
            raise ValueError("No eligible targets remain")

    def _stitch_pair(self, *args, **kwargs):
        result = super()._stitch_pair(*args, **kwargs)
        # Drop the stitch, never the primary, when the second target is excluded.
        return None if result is not None and result[0] in self.excluded else result

    def _pick_voice_crops(self, refs):
        crops = super()._pick_voice_crops(refs)
        if self.masks and self.voice_crop_min > 0:
            for k, r in enumerate(refs):
                i = int(r)
                if i in self.masks:
                    start, length = crops[k]
                    crops[k] = (retry(self.masks[i], i, start, length), length)
        return crops
