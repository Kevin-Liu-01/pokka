"""High-throughput clean 24 kHz GT-audio dataset for Lookahead Vocos v2 training.

Reuses the v1 clean manifest (`runs/rc-pokka-v5-vocoder/clean_manifest`) for Stage 1
multilingual training AND supports studio-filtered manifests for Stage 2 studio polish.

Every sample yields `(wav_crop [total_frames * 1920], crop_mode [int])`:
- `crop_mode == 0` (mid-utterance, default 65%):
    `wav[s0 : s0 + total_samples]`; loss supervises `[warmup_frames : warmup_frames + train_frames]`,
    so BOTH left warmup context (`warmup_frames`) AND right lookahead (`tail_frames`) are real audio.
- `crop_mode == 1` (start-of-utterance, default 20%):
    `wav[0 : total_samples]`; loss supervises `[0 : train_frames]` directly from zero-init state
    with real right lookahead.
- `crop_mode == 2` (end-of-utterance / EOS flush, default 15%):
    `wav[-total_samples :]`; loss supervises `[warmup_frames + tail_frames : total_frames]`
    directly through the right zero-padded EOS flush boundary with real left context.

All three crop modes produce identical static tensor shapes (`[B, 1, total_frames * 1920]` forward,
`[B, 1, train_frames * 1920]` loss).
"""

from __future__ import annotations

import io
import json
from collections import OrderedDict
from pathlib import Path
from typing import Any

import numpy as np
import soundfile as sf
import torch
from torch.utils.data import IterableDataset, get_worker_info

CROP_MID = 0
CROP_START = 1
CROP_END = 2

CORE_11_NON_EN = {"de", "fr", "es", "it", "pt", "ru", "ar", "zh", "ja", "ko", "hi"}
STUDIO_CLEAN_NON_EN = {"es", "pt", "nl", "ar", "hi", "pl", "de", "fr", "it", "ru", "uk", "vi"}


def compute_language_weights(
    languages: dict[str, Any], profile: str = "balanced"
) -> tuple[list[str], np.ndarray]:
    """Compute language sampling distribution (`balanced` for Stage 1, `studio` for Stage 2)."""
    langs = sorted(languages.keys())
    raw = np.zeros(len(langs), dtype=np.float64)
    if profile == "studio_v3":
        studio_other = [l for l in langs if l in STUDIO_CLEAN_NON_EN]
        rest = [l for l in langs if l != "en" and l not in STUDIO_CLEAN_NON_EN]
        for i, l in enumerate(langs):
            if l == "en":
                raw[i] = 0.42
            elif l in STUDIO_CLEAN_NON_EN:
                raw[i] = (0.46 if rest else 0.58) / max(1, len(studio_other))
            else:
                raw[i] = 0.12 / max(1, len(rest))
    elif profile == "studio":
        studio_other = [l for l in langs if l in STUDIO_CLEAN_NON_EN]
        rest = [l for l in langs if l != "en" and l not in STUDIO_CLEAN_NON_EN]
        for i, l in enumerate(langs):
            if l == "en":
                raw[i] = 0.50
            elif l in STUDIO_CLEAN_NON_EN:
                raw[i] = (0.45 if rest else 0.50) / max(1, len(studio_other))
            else:
                raw[i] = 0.05 / max(1, len(rest))
    else:
        core_other = [l for l in langs if l in CORE_11_NON_EN]
        extra = [l for l in langs if l != "en" and l not in CORE_11_NON_EN]
        for i, l in enumerate(langs):
            if l == "en":
                raw[i] = 0.25
            elif l in CORE_11_NON_EN:
                raw[i] = (0.55 if extra else 0.75) / max(1, len(core_other))
            else:
                raw[i] = 0.20 / max(1, len(extra))

    raw /= raw.sum()
    return langs, raw


class _ParquetReservoir:
    """Per-worker shuffled buffer backed by random row-group reads."""

    def __init__(self, entries: list[dict[str, Any]], rng: np.random.Generator):
        self.flat_groups: list[tuple[str, int, list[int]]] = []
        for ent in entries:
            p = ent["path"]
            for g in ent["groups"]:
                self.flat_groups.append((p, int(g["rg"]), list(g["rows"])))
        self.rng = rng
        self.buf: list[bytes] = []

    def _refill(self) -> None:
        import pyarrow.parquet as pq

        for _ in range(8):
            idx = int(self.rng.integers(0, len(self.flat_groups)))
            path, rg, rows = self.flat_groups[idx]
            try:
                pf = pq.ParquetFile(path)
                col = pf.read_row_group(rg, columns=["audio"])["audio"]
                blobs = [col[r].as_py()["bytes"] for r in rows]
                if blobs:
                    perm = self.rng.permutation(len(blobs))
                    for k in perm:
                        self.buf.append(blobs[int(k)])
                    return
            except Exception:
                continue

    def next_blob(self) -> bytes:
        if not self.buf:
            self._refill()
        return self.buf.pop()


class _TarShardReader:
    """Per-worker O(1) indexed tar reader with bounded open-fd LRU cache."""

    def __init__(self, npz_path: Path, rng: np.random.Generator, max_fds: int = 16):
        data = np.load(npz_path, allow_pickle=True)
        self.files = list(data["files"])
        self.file_idx = data["file_idx"]
        self.offset = data["offset"]
        self.size = data["size"]
        self.n = len(self.file_idx)
        self.rng = rng
        self.max_fds = max_fds
        self._fds: OrderedDict[int, Any] = OrderedDict()

    def _get_fd(self, fid: int):
        f = self._fds.get(fid)
        if f is not None:
            self._fds.move_to_end(fid)
            return f
        if len(self._fds) >= self.max_fds:
            _, old = self._fds.popitem(last=False)
            old.close()
        f = open(self.files[fid], "rb")
        self._fds[fid] = f
        return f

    def next_blob(self) -> bytes:
        idx = int(self.rng.integers(0, self.n))
        fid = int(self.file_idx[idx])
        off = int(self.offset[idx])
        sz = int(self.size[idx])
        f = self._get_fd(fid)
        f.seek(off)
        return f.read(sz)


class LookaheadGTVocoderDataset(IterableDataset):
    """Infinite stream of clean 24 kHz mono -23 LUFS crops with mid/start/end boundary coverage."""

    def __init__(
        self,
        manifest_dir: str | Path,
        train_frames: int = 30,
        warmup_frames: int = 4,
        tail_frames: int = 2,
        start_prob: float = 0.20,
        end_prob: float = 0.15,
        lang_profile: str = "balanced",
        seed: int = 470,
        rank: int = 0,
    ):
        super().__init__()
        assert start_prob >= 0.0 and end_prob >= 0.0 and start_prob + end_prob <= 1.0
        self.manifest_dir = Path(manifest_dir)
        self.meta = json.loads((self.manifest_dir / "manifest.json").read_text())
        self.train_frames = int(train_frames)
        self.warmup_frames = int(warmup_frames)
        self.tail_frames = int(tail_frames)
        self.total_frames = self.train_frames + self.warmup_frames + self.tail_frames
        self.crop_samples = self.total_frames * 1920
        self.start_prob = float(start_prob)
        self.end_prob = float(end_prob)
        self.seed = int(seed)
        self.rank = int(rank)
        self.langs, self.probs = compute_language_weights(
            self.meta["languages"], profile=lang_profile
        )
        self.cdf = np.cumsum(self.probs)
        self.cdf[-1] = 1.0

    def __iter__(self):
        wi = get_worker_info()
        wid = wi.id if wi is not None else 0
        rng = np.random.default_rng(self.seed + 100003 * (self.rank + 1) + 997 * (wid + 1))

        readers: dict[str, Any] = {}
        for lang, info in self.meta["languages"].items():
            idx_path = self.manifest_dir / info["train_index"]
            if info["kind"] == "parquet":
                entries = json.loads(idx_path.read_text())
                readers[lang] = _ParquetReservoir(entries, rng)
            else:
                readers[lang] = _TarShardReader(idx_path, rng)

        crop_n = self.crop_samples
        min_samples = self.train_frames * 1920
        while True:
            lang_idx = int(np.searchsorted(self.cdf, rng.random()))
            lang = self.langs[min(lang_idx, len(self.langs) - 1)]
            reader = readers[lang]
            try:
                blob = reader.next_blob()
                wav, sr = sf.read(io.BytesIO(blob), dtype="float32")
            except Exception:
                continue
            if sr != 24000 or wav.ndim != 1 or len(wav) < min_samples or not np.isfinite(wav).all():
                continue

            u = float(rng.random())
            if len(wav) < crop_n:
                crop = np.zeros(crop_n, dtype=np.float32)
                crop[: len(wav)] = wav
                crop_mode = CROP_START
            elif u < self.start_prob:
                crop = np.ascontiguousarray(wav[:crop_n], dtype=np.float32)
                crop_mode = CROP_START
            elif u < self.start_prob + self.end_prob:
                crop = np.ascontiguousarray(wav[-crop_n:], dtype=np.float32)
                crop_mode = CROP_END
            else:
                s0 = int(rng.integers(0, len(wav) - crop_n + 1))
                crop = np.ascontiguousarray(wav[s0 : s0 + crop_n], dtype=np.float32)
                crop_mode = CROP_MID

            yield torch.from_numpy(crop), crop_mode


def load_val_panel(
    manifest_dir: str | Path, filename: str = "val_panel.npz"
) -> tuple[list[str], list[str], torch.Tensor]:
    """Load fixed clean 24 kHz GT validation panel `[N, 1, val_frames * 1920]`."""
    d = np.load(Path(manifest_dir) / filename, allow_pickle=False)
    wavs = torch.from_numpy(np.array(d["wavs"], dtype=np.float32, copy=True)).unsqueeze(1)
    langs = [str(x) for x in d["langs"].tolist()]
    sources = [str(x) for x in d["sources"].tolist()]
    return langs, sources, wavs
