"""Shared mmap safetensors shard reader, length-bucketed sampler base, and atomic JSON."""

from __future__ import annotations

import copy
import json
import math
import mmap
import os
import struct
from pathlib import Path

import numpy as np
import torch
from safetensors.numpy import load_file

MAX_BUCKETS_COST = 4096

# 16k-1 frame boundaries so (max_frames + 1) lands cleanly on 16-aligned T with zero overshoot.
FRAME_BUCKETS = np.array(
    [31, 47, 63, 79, 95, 111, 127, 143, 159, 191, 223, 255, 319, 383, 575],
    dtype=np.int32,
)

_ST_DTYPES = {
    "BOOL": np.bool_,
    "U8": np.uint8,
    "I8": np.int8,
    "I16": np.int16,
    "U16": np.uint16,
    "F16": np.float16,
    "I32": np.int32,
    "U32": np.uint32,
    "F32": np.float32,
    "I64": np.int64,
    "U64": np.uint64,
    "F64": np.float64,
}


def atomic_json(path: Path, data: dict) -> None:
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_suffix(path.suffix + ".partial")
    tmp.write_text(json.dumps(data, indent=2, ensure_ascii=False) + "\n")
    tmp.replace(path)


class MmapShard:
    """Read-only mmap view of a safetensors shard sharing OS page cache across DDP ranks."""

    __slots__ = ("_mm", "_arrays")

    def __init__(self, path: str | Path):
        fd = os.open(path, os.O_RDONLY)
        try:
            size = os.fstat(fd).st_size
            mm = mmap.mmap(fd, size, access=mmap.ACCESS_READ)
        finally:
            os.close(fd)
        header_len = struct.unpack("<Q", mm[:8])[0]
        header = json.loads(mm[8 : 8 + header_len])
        data_base = 8 + header_len
        arrays = {}
        for key, meta in header.items():
            if key == "__metadata__":
                continue
            dtype = _ST_DTYPES[meta["dtype"]]
            start, end = meta["data_offsets"]
            nbytes = end - start
            count = nbytes // np.dtype(dtype).itemsize
            arr = np.frombuffer(mm, dtype=dtype, count=count, offset=data_base + start)
            arrays[key] = arr.reshape(meta["shape"])
        self._mm = mm
        self._arrays = arrays

    def __getitem__(self, key: str) -> np.ndarray:
        return self._arrays[key]

    def close(self) -> None:
        self._arrays.clear()
        self._mm.close()


def _load_shard(path: str, use_mmap: bool):
    if use_mmap:
        return MmapShard(path)
    return load_file(path)


def reference_disjoint(a, target: int, ref: int) -> bool:
    if a["origin"][target] != a["origin"][ref]:
        return True
    x, y = a["start"][target], a["start"][ref]
    return bool(
        np.isfinite(x)
        and np.isfinite(y)
        and (x + a["duration"][target] <= y or y + a["voice_frames"][ref] / 12.5 <= x)
    )


def to_device(batch, device):
    z, mask, texts, v, counts = batch
    return (
        z.to(device, non_blocking=True),
        mask.to(device, non_blocking=True),
        texts,
        v.to(device, non_blocking=True),
        counts,
    )


class BaseSampler:
    """Length-bucketed sampler with synchronized bucket RNG across DDP ranks."""

    def __init__(
        self,
        cache,
        seed: int = 470,
        split: int = 0,
        language: int | None = None,
        dialect: int | None = None,
        rank: int = 0,
    ):
        self.c = cache
        self.bucket_rng = np.random.default_rng(seed)
        self.clip_rng = np.random.default_rng(seed + 100003 * (rank + 1))
        a = cache.a
        mask = a["split"] == split
        if language is not None:
            mask &= a["language"] == language
        if dialect is not None:
            mask &= a["dialect"] == dialect
        self.groups = []
        mass = []
        for b in range(len(FRAME_BUCKETS)):
            ids = np.flatnonzero(mask & (cache.bucket == b))
            if not len(ids):
                continue
            w = cache.weights[ids] if split == 0 else np.ones(len(ids), dtype=np.float64)
            cdf = np.cumsum(w)
            self.groups.append((b, ids, cdf))
            mass.append(cdf[-1])
        self.mass = np.cumsum(mass)

    def state_dict(self):
        return {
            "bucket_rng": copy.deepcopy(self.bucket_rng.bit_generator.state),
            "clip_rng": copy.deepcopy(self.clip_rng.bit_generator.state),
        }

    def load_state_dict(self, state):
        self.bucket_rng.bit_generator.state = copy.deepcopy(state["bucket_rng"])
        self.clip_rng.bit_generator.state = copy.deepcopy(state["clip_rng"])

    def plan(self, n: int = 32):
        g = int(np.searchsorted(self.mass, self.bucket_rng.random() * self.mass[-1]))
        bucket, ids, cdf = self.groups[g]
        chosen = ids[np.searchsorted(cdf, self.clip_rng.random(n) * cdf[-1])]
        refs = []
        a = self.c.a
        for i in chosen:
            pool = self.c.voices.get((int(a["split"][i]), int(a["voice_key"][i])))
            ref = -1
            if pool is not None and len(pool) > 1:
                for _ in range(64):
                    candidate = int(pool[self.clip_rng.integers(len(pool))])
                    if candidate != i and reference_disjoint(a, i, candidate):
                        ref = candidate
                        break
                if ref >= 0:
                    assert a["split"][ref] == a["split"][i]
                    assert a["voice_key"][ref] == a["voice_key"][i]
            refs.append(ref)
        return chosen, np.array(refs), int(FRAME_BUCKETS[bucket]) + 1
