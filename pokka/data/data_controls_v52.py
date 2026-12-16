"""Opt-in Pokka 1.1 (v5.2) data-quality, weighting, trimming, and reference-safety controls.

All controls are strictly opt-in and preserve exact Pokka 1.0 / v5.1 behavior when unset:
  1. Quiet-reference blocklist replacement & silence-crop retry masks (v5 & v5.2 row-safe).
  2. Language-scoped `(lang, source)` weights + exact iterative single-speaker share caps.
  3. Multi-file verified exclusions (`.jsonl` / `.json`) applied to primary & stitched targets.
  4. On-the-fly target edge silence trimming (`target_trim_v52.npz`) with `>= 12`-frame guard.
  5. Within-language per-clip quality weighting (`clip_quality_v52.npz`) with exact language-share conservation.
"""

from __future__ import annotations

import csv
import hashlib
import json
from pathlib import Path
from typing import Any

import numpy as np

from pokka.constants import LANGUAGES
from pokka.data.cleanup_v51 import CleanupSampler, retry
from pokka.data.cleanup_v51_manifest import target_ids
from pokka.data.shards import reference_disjoint


class _DbIdIndex:
    """Lazy sorted `db_id -> row_idx` lookup used only when direct `row_idx` does not match `db_id`."""

    def __init__(self, db_ids: np.ndarray | None):
        self._db_ids = db_ids
        self._order: np.ndarray | None = None
        self._sorted_keys: np.ndarray | None = None

    def find(self, db_id: int) -> int | None:
        if self._db_ids is None:
            return None
        if self._order is None:
            self._order = np.argsort(self._db_ids, kind="stable")
            self._sorted_keys = self._db_ids[self._order]
        assert self._sorted_keys is not None
        pos = int(np.searchsorted(self._sorted_keys, db_id))
        if pos < len(self._sorted_keys) and int(self._sorted_keys[pos]) == db_id:
            return int(self._order[pos])
        return None


def _resolve_row_idx(
    a: dict[str, Any],
    *,
    row_idx: int | None,
    db_id: int | None,
    db_index: _DbIdIndex,
    context: str,
) -> int:
    """Resolve a row safely by `row_idx` (fast path) with `db_id` verification / fallback."""
    n = len(a["split"])
    has_db = "db_id" in a
    if row_idx is not None and 0 <= row_idx < n:
        if not has_db or db_id is None or int(a["db_id"][row_idx]) == db_id:
            return row_idx
        matched = db_index.find(db_id)
        if matched is not None:
            return matched
        raise ValueError(
            f"{context}: db_id mismatch at row {row_idx} "
            f"(cache={int(a['db_id'][row_idx])} vs file={db_id}, and db_id not found in cache)"
        )
    if has_db and db_id is not None:
        matched = db_index.find(db_id)
        if matched is not None:
            return matched
        raise ValueError(f"{context}: db_id={db_id} (row_idx={row_idx}) not found in cache")
    raise ValueError(f"{context}: row_idx={row_idx} out of range [0, {n})")


# ---------------------------------------------------------------------------
# 1. Quiet-Reference Blocklist & Silence Masks
# ---------------------------------------------------------------------------


def deterministic_replacement(
    a: dict[str, Any],
    pool: np.ndarray,
    blocked: frozenset[int] | set[int],
    i: int,
    ref: int,
) -> int:
    """Replace a fully-quiet reference deterministically without consuming base sampler RNG."""
    if len(pool) == 0:
        return -1
    key = int(a["voice_key"][i])
    seed = hashlib.blake2b(f"v52/{i}/{ref}".encode(), digest_size=8).digest()
    start = int.from_bytes(seed, "little") % len(pool)
    for j in range(min(len(pool), 64)):
        other = int(pool[(start + j) % len(pool)])
        if other == i or other in blocked:
            continue
        if (
            int(a["split"][other]) == 0
            and int(a["voice_key"][other]) == key
            and reference_disjoint(a, i, other)
        ):
            return other
    return -1


def load_reference_blocklist(
    path: str | Path,
    a: dict[str, Any],
    languages: list[str] | None = None,
) -> frozenset[int]:
    """Load fully-quiet reference row indices from `reference-blocklist.csv` (v5 & v5.2 safe)."""
    p = Path(path)
    db_index = _DbIdIndex(a["db_id"] if "db_id" in a else None)
    blocked: set[int] = set()
    with p.open("r", newline="") as f:
        reader = csv.DictReader(f)
        for line_no, row in enumerate(reader, 2):
            raw_i = row.get("i") or row.get("row_idx")
            row_idx = int(raw_i) if raw_i not in (None, "") else None
            raw_db = row.get("db_id")
            db_id = int(raw_db) if raw_db not in (None, "") else None
            idx = _resolve_row_idx(
                a,
                row_idx=row_idx,
                db_id=db_id,
                db_index=db_index,
                context=f"{p}:{line_no}",
            )
            if int(a["split"][idx]) != 0:
                raise ValueError(f"{p}:{line_no}: blocked reference row {idx} is not in train split")
            if languages is not None and row.get("lang"):
                if languages[int(a["language"][idx])] != row["lang"]:
                    raise ValueError(
                        f"{p}:{line_no}: lang mismatch at row {idx} "
                        f"(cache={languages[int(a['language'][idx])]} vs file={row['lang']})"
                    )
            if row.get("voice_frames") not in (None, "") and "voice_frames" in a:
                if int(a["voice_frames"][idx]) != int(row["voice_frames"]):
                    raise ValueError(
                        f"{p}:{line_no}: voice_frames mismatch at row {idx} "
                        f"(cache={int(a['voice_frames'][idx])} vs file={row['voice_frames']})"
                    )
            blocked.add(idx)
    return frozenset(blocked)


def load_reference_masks(path: str | Path, a: dict[str, Any]) -> dict[int, str]:
    """Load per-frame voice activity masks from `reference-masks.json` (verified by row_idx/db_id)."""
    p = Path(path)
    data = json.loads(p.read_text())
    if isinstance(data, dict) and "voices" in data:
        if data.get("version") not in (None, "v51-rms-50-40"):
            raise ValueError(f"Unsupported reference masks version: {data.get('version')!r}")
        rows = data["voices"]
    elif isinstance(data, list):
        rows = data
    else:
        raise ValueError(f"Unrecognized reference masks format in {p}")

    db_index = _DbIdIndex(a["db_id"] if "db_id" in a else None)
    masks: dict[int, str] = {}
    for entry_idx, row in enumerate(rows):
        raw_i = row.get("i") if "i" in row else row.get("row_idx")
        row_idx = int(raw_i) if raw_i is not None else None
        raw_db = row.get("db_id")
        db_id = int(raw_db) if raw_db is not None else None
        idx = _resolve_row_idx(
            a,
            row_idx=row_idx,
            db_id=db_id,
            db_index=db_index,
            context=f"{p}[{entry_idx}]",
        )
        mask = str(row["mask"])
        if int(a["split"][idx]) != 0:
            raise ValueError(f"{p}[{entry_idx}]: voice mask row {idx} not in train split")
        if "voice_frames" in a and int(a["voice_frames"][idx]) != len(mask):
            raise ValueError(
                f"{p}[{entry_idx}]: voice_frames mismatch at row {idx} "
                f"(cache={int(a['voice_frames'][idx])} vs mask_len={len(mask)})"
            )
        if not set(mask) <= set("012"):
            raise ValueError(f"{p}[{entry_idx}]: invalid mask characters at row {idx}")
        if idx in masks:
            raise ValueError(f"{p}[{entry_idx}]: duplicate voice mask row {idx}")
        masks[idx] = mask
    return masks


class V52Sampler(CleanupSampler):
    """Unified v5.2 sampler: target/stitch exclusions + quiet-reference replacement + silence-crop retry."""

    def __init__(
        self,
        cache,
        seed: int = 470,
        split: int = 0,
        *args,
        excluded_ids: frozenset[int] | None = None,
        blocked_refs: frozenset[int] | None = None,
        voice_masks: dict[int, str] | None = None,
        **kwargs,
    ):
        super().__init__(
            cache,
            seed,
            split,
            *args,
            excluded_ids=excluded_ids if split == 0 else None,
            **kwargs,
        )
        self.blocked_refs: frozenset[int] = (
            frozenset(int(i) for i in blocked_refs) if (split == 0 and blocked_refs) else frozenset()
        )
        if split == 0 and voice_masks:
            self.masks = dict(voice_masks)

    def plan(self, n: int = 32):
        ids, refs, bucket = super().plan(n)
        if self.split != 0 or not self.blocked_refs:
            return ids, refs, bucket
        a = self.c.a
        for k in range(len(refs)):
            ref = int(refs[k])
            if ref < 0 or ref not in self.blocked_refs:
                continue
            i = int(ids[k])
            pool = self.c.voices.get((0, int(a["voice_key"][i])))
            if pool is None or len(pool) == 0:
                refs[k] = -1
            else:
                refs[k] = deterministic_replacement(a, pool, self.blocked_refs, i, ref)
        return ids, refs, bucket

    def _pick_voice_crops(self, refs):
        crops = super()._pick_voice_crops(refs)
        if self.split == 0 and self.masks and self.voice_crop_min > 0:
            for k, r in enumerate(refs):
                i = int(r)
                if i in self.masks:
                    start, length = crops[k]
                    crops[k] = (retry(self.masks[i], i, start, length), length)
        return crops


# ---------------------------------------------------------------------------
# 2. Multi-File Verified Exclusions (#4)
# ---------------------------------------------------------------------------


def normalize_exclude_paths(exclude_ids: str | list[str] | tuple[str, ...] | None) -> list[str]:
    """Normalize single path, comma-separated paths, or YAML list of exclusion files."""
    if exclude_ids is None:
        return []
    if isinstance(exclude_ids, (list, tuple)):
        out: list[str] = []
        for item in exclude_ids:
            if item is None:
                continue
            out.extend(part.strip() for part in str(item).split(",") if part.strip())
        return out
    return [part.strip() for part in str(exclude_ids).split(",") if part.strip()]


def load_multi_exclusion_ids(
    paths: str | list[str] | tuple[str, ...] | None,
    a: dict[str, Any],
    languages: list[str],
    *,
    orig_frames: np.ndarray | None = None,
) -> frozenset[int]:
    """Load and union verified exclusion row indices from one or more `.jsonl` / `.json` files."""
    path_list = normalize_exclude_paths(paths)
    if not path_list:
        return frozenset()

    db_index = _DbIdIndex(a["db_id"] if "db_id" in a else None)
    frames_ref = orig_frames if orig_frames is not None else a["frames"]
    union_ids: set[int] = set()

    for raw_path in path_list:
        p = Path(raw_path)
        if not p.is_file():
            raise FileNotFoundError(f"Exclusion file not found: {p}")
        if p.suffix == ".json":
            union_ids.update(target_ids(p, a, languages))
            continue

        file_ids: set[int] = set()
        for line_no, raw in enumerate(p.read_text().splitlines(), 1):
            line = raw.strip()
            if not line:
                continue
            row = json.loads(line)
            raw_i = row.get("i") if "i" in row else row.get("row_idx")
            row_idx = int(raw_i) if raw_i is not None else None
            raw_db = row.get("db_id")
            db_id = int(raw_db) if raw_db is not None else None
            idx = _resolve_row_idx(
                a,
                row_idx=row_idx,
                db_id=db_id,
                db_index=db_index,
                context=f"{p}:{line_no}",
            )
            if idx in file_ids:
                raise ValueError(f"Duplicate excluded row id {idx} at {p}:{line_no}")
            if int(a["split"][idx]) != 0:
                raise ValueError(f"Excluded row {idx} is not in train split at {p}:{line_no}")
            if "lang" in row and languages[int(a["language"][idx])] != row["lang"]:
                raise ValueError(
                    f"Excluded row {idx} lang mismatch at {p}:{line_no}: "
                    f"cache={languages[int(a['language'][idx])]} vs file={row['lang']}"
                )
            if "frames" in row and int(frames_ref[idx]) != int(row["frames"]):
                raise ValueError(
                    f"Excluded row {idx} frames mismatch at {p}:{line_no}: "
                    f"cache={int(frames_ref[idx])} vs file={row['frames']}"
                )
            file_ids.add(idx)
        if not file_ids:
            raise ValueError(f"No exclusion rows found in {p}")
        union_ids.update(file_ids)
    return frozenset(union_ids)


def apply_multi_exclusions(
    cache,
    exclude_ids: str | list[str] | tuple[str, ...] | None,
) -> frozenset[int]:
    """Zero out sampling weights for verified excluded rows across one or more files."""
    orig_frames = getattr(cache, "_orig_frames", None)
    excluded = load_multi_exclusion_ids(
        exclude_ids,
        cache.a,
        cache.meta["languages"],
        orig_frames=orig_frames,
    )
    if excluded:
        cache.weights[list(excluded)] = 0.0
    return excluded


# ---------------------------------------------------------------------------
# 3. On-the-Fly Target Dead-Silence Trimming (#3)
# ---------------------------------------------------------------------------


def apply_target_trims(
    cache,
    trim_path: str | Path,
    *,
    min_remaining_frames: int = 12,
) -> dict[str, int]:
    """Load `target_trim_v52.npz` and enable in-memory target latent edge trimming (zero disk edits).

    Updates `cache._trim_start`, `cache._trim_end`, `cache.a["frames"]`, and `cache.bucket`
    so batching, padding, stitching, and EOS positions align exactly with the trimmed target latents.
    """
    if min_remaining_frames < 1:
        raise ValueError(f"min_remaining_frames must be >= 1, got {min_remaining_frames}")

    p = Path(trim_path)
    if not p.is_file():
        raise FileNotFoundError(f"Target trim file not found: {p}")

    a = cache.a
    n = len(a["frames"])
    orig_frames = getattr(cache, "_orig_frames", None)
    if orig_frames is None:
        orig_frames = a["frames"].copy()
        cache._orig_frames = orig_frames

    trim_start_all = np.zeros(n, dtype=np.int32)
    trim_end_all = np.zeros(n, dtype=np.int32)
    trimmed_frames = orig_frames.copy()

    db_index = _DbIdIndex(a["db_id"] if "db_id" in a else None)

    with np.load(p) as data:
        row_indices = np.asarray(data["row_idx"], dtype=np.int64)
        trim_starts = np.asarray(data["trim_start"], dtype=np.int64)
        trim_ends = np.asarray(data["trim_end"], dtype=np.int64)
        file_db_ids = (
            np.asarray(data["db_id"], dtype=np.int64) if "db_id" in data.files else None
        )
        total_train_rows = (
            int(np.asarray(data["total_train_rows"]).item())
            if "total_train_rows" in data.files
            else None
        )

    if not (len(row_indices) == len(trim_starts) == len(trim_ends)):
        raise ValueError(f"Mismatched array lengths in {p}")
    if (trim_starts < 0).any() or (trim_ends < 0).any():
        raise ValueError(f"Negative trim values found in {p}")

    nz = (trim_starts > 0) | (trim_ends > 0)
    ts_nz = trim_starts[nz].copy()
    te_nz = trim_ends[nz].copy()
    if file_db_ids is None:
        # Fast vectorized path for global row_idx manifests (e.g. 797k-row target_trim_v52.npz).
        if len(row_indices) and (row_indices.min() < 0 or row_indices.max() >= n):
            raise ValueError(
                f"{p}: row_idx out of range [0, {n}) "
                f"(min={int(row_indices.min())}, max={int(row_indices.max())})"
            )
        idx_nz = row_indices[nz]
    else:
        nz_pos = np.flatnonzero(nz)
        idx_nz = np.array(
            [
                _resolve_row_idx(
                    a,
                    row_idx=int(row_indices[k]),
                    db_id=int(file_db_ids[k]),
                    db_index=db_index,
                    context=f"{p}[{k}]",
                )
                for k in nz_pos
            ],
            dtype=np.int64,
        )

    # Never trim validation rows.
    is_train = a["split"][idx_nz] == 0
    idx_nz = idx_nz[is_train]
    ts_nz = ts_nz[is_train]
    te_nz = te_nz[is_train]

    orig_len = orig_frames[idx_nz].astype(np.int64)
    too_short = orig_len <= min_remaining_frames
    n_skipped_short = int(too_short.sum())
    keep = ~too_short
    idx_nz = idx_nz[keep]
    ts_nz = ts_nz[keep]
    te_nz = te_nz[keep]
    orig_len = orig_len[keep]

    max_trim = orig_len - min_remaining_frames
    tot_trim = ts_nz + te_nz
    over = tot_trim > max_trim
    n_clamped = int(over.sum())
    if n_clamped:
        scale = max_trim[over] / tot_trim[over].astype(np.float64)
        new_ts = np.floor(ts_nz[over] * scale).astype(np.int64)
        new_te = np.minimum(te_nz[over], max_trim[over] - new_ts)
        ts_nz[over] = new_ts
        te_nz[over] = new_te

    eff = (ts_nz > 0) | (te_nz > 0)
    idx_nz = idx_nz[eff]
    ts_nz = ts_nz[eff]
    te_nz = te_nz[eff]
    orig_len = orig_len[eff]

    trim_start_all[idx_nz] = ts_nz.astype(np.int32)
    trim_end_all[idx_nz] = te_nz.astype(np.int32)
    trimmed_frames[idx_nz] = (orig_len - ts_nz - te_nz).astype(trimmed_frames.dtype)
    n_trimmed = int(len(idx_nz))
    total_frames_removed = int((ts_nz + te_nz).sum())

    cache._trim_start = trim_start_all
    cache._trim_end = trim_end_all
    cache.a["frames"] = trimmed_frames
    cache.recompute_buckets()

    return {
        "rows_in_file": len(row_indices),
        "rows_trimmed": n_trimmed,
        "rows_clamped": n_clamped,
        "rows_skipped_short": n_skipped_short,
        "frames_removed": total_frames_removed,
        "total_train_rows_meta": total_train_rows if total_train_rows is not None else -1,
    }


# ---------------------------------------------------------------------------
# 4. Language-Scoped (lang, source) Weights + Single-Speaker Share Caps (#2)
# ---------------------------------------------------------------------------


def parse_nested_float_map(
    raw: str | dict[str, dict[str, float]] | None,
) -> dict[str, dict[str, float]]:
    """Parse nested `{lang: {source: float}}` from a dict, JSON string, or YAML/JSON file path."""
    if raw is None or raw == "":
        return {}
    if isinstance(raw, str):
        p = Path(raw)
        if p.is_file():
            import yaml

            parsed = yaml.safe_load(p.read_text())
        else:
            parsed = json.loads(raw)
    else:
        parsed = raw
    if not parsed:
        return {}
    out: dict[str, dict[str, float]] = {}
    for lang, src_map in parsed.items():
        if not isinstance(src_map, dict):
            raise ValueError(f"Expected dict for language {lang!r}, got {type(src_map).__name__}")
        out[str(lang)] = {str(src): float(val) for src, val in src_map.items()}
    return out


def compute_source_shares_by_lang(
    cache,
    languages: list[str] | None = None,
) -> dict[str, dict[str, float]]:
    """Compute current per-source frame shares within each language over training rows."""
    sources = cache.meta["sources"]
    train = cache.a["split"] == 0
    langs = list(LANGUAGES if languages is None else languages)
    out: dict[str, dict[str, float]] = {}
    for lang_name in langs:
        lang_idx = LANGUAGES.index(lang_name)
        m_tr = (cache.a["language"] == lang_idx) & train
        if not m_tr.any():
            continue
        frame_w = cache.weights[m_tr] * cache.a["frames"][m_tr]
        denom = float(frame_w.sum())
        if denom <= 0.0:
            out[lang_name] = {}
            continue
        bc = np.bincount(cache.a["source"][m_tr], weights=frame_w, minlength=len(sources))
        out[lang_name] = {
            sources[si]: float(bc[si] / denom)
            for si in np.argsort(-bc)
            if bc[si] > 0.0
        }
    return out


def _cap_source_shares(masses: np.ndarray, caps: np.ndarray) -> np.ndarray:
    """Project non-negative source frame masses onto simplex with upper bounds `caps`."""
    total = float(masses.sum())
    if total <= 0.0:
        return np.zeros_like(masses, dtype=np.float64)
    p = masses.astype(np.float64) / total
    active = masses > 0.0
    fixed = np.zeros(len(masses), dtype=bool)
    for _ in range(len(masses) + 1):
        over = active & (~fixed) & (p > caps + 1e-12)
        if not over.any():
            break
        p[over] = caps[over]
        fixed[over] = True
        rem_budget = 1.0 - float(p[fixed].sum())
        free = active & (~fixed)
        if rem_budget <= 1e-12 or not free.any():
            # All active sources are capped and sum(caps) < 1; preserve exact language share.
            p_act = p[active]
            p[active] = p_act / float(p_act.sum())
            break
        free_mass = float(masses[free].sum())
        p[free] = rem_budget * (masses[free] / free_mass)
    return p


def _enforce_lang_source_caps(
    w: np.ndarray,
    a: dict[str, Any],
    sources: list[str],
    src_to_idx: dict[str, int],
    m_lang: np.ndarray,
    m_tr: np.ndarray,
    lang_name: str,
    cap_map: dict[str, float],
    *,
    validate_caps: bool = False,
    capped_events: list[dict[str, Any]] | None = None,
) -> float:
    """Scale source weights within one language to enforce `cap_map`, returning updated `denom`."""
    frame_w = w[m_tr] * a["frames"][m_tr]
    denom = float(frame_w.sum())
    if not cap_map or denom <= 0.0:
        return denom
    masses = np.bincount(a["source"][m_tr], weights=frame_w, minlength=len(sources))
    caps = np.ones(len(sources), dtype=np.float64)
    for src_name, max_s in cap_map.items():
        if validate_caps and not 0.0 < max_s <= 1.0:
            raise ValueError(
                f"lang_source_max_share for ({lang_name}, {src_name}) must be in (0, 1], got {max_s}"
            )
        si = src_to_idx.get(src_name)
        if si is not None:
            caps[si] = float(max_s)
    before_p = masses / denom
    target_p = _cap_source_shares(masses, caps)
    for si in range(len(sources)):
        if masses[si] > 0.0:
            ratio = float(target_p[si] / before_p[si])
            if abs(ratio - 1.0) > 1e-9:
                w[m_lang & (a["source"] == si)] *= ratio
                if capped_events is not None and before_p[si] > caps[si] + 1e-9:
                    capped_events.append(
                        {
                            "lang": lang_name,
                            "source": sources[si],
                            "before": round(float(before_p[si]), 4),
                            "cap": float(caps[si]),
                            "after": round(float(target_p[si]), 4),
                        }
                    )
    return float(np.sum(w[m_tr] * a["frames"][m_tr]))


def apply_lang_source_weights_and_caps(
    cache,
    *,
    lang_source_weights: dict[str, dict[str, float]] | None = None,
    lang_source_max_share: dict[str, dict[str, float]] | None = None,
    flat_source_weights: dict[str, float] | None = None,
    min_vf_frames: int = 0,
    min_vf_penalty: float = 1.0,
    excluded_ids: frozenset[int] | None = None,
    active_languages: list[str] | None = None,
) -> dict[str, Any]:
    """Apply language-scoped `(lang, source)` weights, optional flat clean weights, and exact max-share caps.

    Preserves exact `cache.shares[lang]` for every active language and keeps excluded/zeroed rows at 0.0.
    Returns a structured before/after share report suitable for rank-0 startup logging.
    """
    lsw = parse_nested_float_map(lang_source_weights)
    lsc = parse_nested_float_map(lang_source_max_share)
    sources = cache.meta["sources"]
    src_to_idx = {s: i for i, s in enumerate(sources)}
    langs = list(LANGUAGES if active_languages is None else active_languages)

    before_shares = compute_source_shares_by_lang(cache, languages=langs)

    # Identify rows already zeroed (e.g. exclusions or mini15 masked-out languages).
    prev_zero = cache.weights <= 0.0
    if excluded_ids:
        prev_zero = prev_zero.copy()
        prev_zero[list(excluded_ids)] = True

    n = len(cache.a["frames"])
    if flat_source_weights is not None:
        # Annealing mode: start from uniform 1.0 + flat CLEAN_SOURCE_WEIGHTS, then let
        # language-scoped `lang_source_weights[lang][src]` override the flat multiplier cleanly.
        w = np.ones(n, dtype=np.float64)
        for src_name, mult in flat_source_weights.items():
            si = src_to_idx.get(src_name)
            if si is not None:
                w[cache.a["source"] == si] *= float(mult)
    else:
        # Pretrain mode: start from existing base weights (already includes mosel_voxpopuli=0.5).
        # For any (lang, src) in lang_source_weights, apply its explicit multiplier relative to base.
        w = cache.weights.astype(np.float64, copy=True)

    for lang_name, src_map in lsw.items():
        if lang_name not in LANGUAGES:
            raise ValueError(f"Unknown language {lang_name!r} in lang_source_weights")
        li = LANGUAGES.index(lang_name)
        m_lang = cache.a["language"] == li
        for src_name, mult in src_map.items():
            if mult < 0.0:
                raise ValueError(f"Negative weight {mult} for ({lang_name}, {src_name})")
            si = src_to_idx.get(src_name)
            if si is not None:
                sel = m_lang & (cache.a["source"] == si)
                if flat_source_weights is not None:
                    w[sel] = float(mult)
                else:
                    w[sel] *= float(mult)

    if flat_source_weights is not None and min_vf_frames > 0 and min_vf_penalty < 1.0:
        w[cache.a["voice_frames"] < min_vf_frames] *= float(min_vf_penalty)

    w[prev_zero] = 0.0

    train = cache.a["split"] == 0
    capped_events: list[dict[str, Any]] = []
    missing_sources: list[tuple[str, str]] = []
    for lang_name, src_map in {**lsw, **lsc}.items():
        for src_name in src_map:
            if src_name not in src_to_idx:
                missing_sources.append((lang_name, src_name))

    for lang_name in langs:
        li = LANGUAGES.index(lang_name)
        share = float(cache.shares[li])
        m_lang = cache.a["language"] == li
        if share <= 0.0:
            w[m_lang] = 0.0
            continue
        m_tr = m_lang & train
        denom = float(np.sum(w[m_tr] * cache.a["frames"][m_tr]))
        assert denom > 0.0, f"No eligible training frames remain for language {lang_name}"

        cap_map = lsc.get(lang_name, {})
        if cap_map:
            denom = _enforce_lang_source_caps(
                w,
                cache.a,
                sources,
                src_to_idx,
                m_lang,
                m_tr,
                lang_name,
                cap_map,
                validate_caps=True,
                capped_events=capped_events,
            )

        w[m_lang] *= share / denom

    w[prev_zero] = 0.0
    cache.weights = w
    after_shares = compute_source_shares_by_lang(cache, languages=langs)

    # Also build anneal-compatible per-language summary (`vf40_share` + `sources`).
    per_lang_summary: dict[str, dict[str, Any]] = {}
    for lang_name in langs:
        li = LANGUAGES.index(lang_name)
        m_tr = (cache.a["language"] == li) & train
        frame_w = cache.weights[m_tr] * cache.a["frames"][m_tr]
        denom = float(frame_w.sum())
        vf_share = (
            float(frame_w[cache.a["voice_frames"][m_tr] >= max(min_vf_frames, 40)].sum() / denom)
            if denom > 0.0
            else 0.0
        )
        per_lang_summary[lang_name] = {
            "vf40_share": round(vf_share, 3),
            "sources": {
                s: round(v, 4) for s, v in after_shares.get(lang_name, {}).items() if v >= 0.005
            },
        }

    return {
        "before_shares": before_shares,
        "after_shares": after_shares,
        "capped_events": capped_events,
        "missing_sources": sorted(set(missing_sources)),
        "per_lang_summary": per_lang_summary,
    }


def format_source_share_report(report: dict[str, Any], *, only_changed: bool = True) -> str:
    """Format a compact rank-0 startup summary table of per-(lang, source) shares before/after."""
    before = report["before_shares"]
    after = report["after_shares"]
    lines = ["SOURCE_WEIGHT_SUMMARY (before -> after within-language frame share):"]
    shown = 0
    for lang in sorted(after.keys()):
        b_map = before.get(lang, {})
        a_map = after.get(lang, {})
        all_srcs = sorted(set(b_map) | set(a_map), key=lambda s: -a_map.get(s, 0.0))
        diffs = [
            f"{s}:{b_map.get(s, 0.0):.3f}->{a_map.get(s, 0.0):.3f}"
            for s in all_srcs
            if (not only_changed) or abs(a_map.get(s, 0.0) - b_map.get(s, 0.0)) >= 1e-3
        ]
        if diffs:
            lines.append(f"  {lang:>3s}: " + ", ".join(diffs))
            shown += 1
    if shown == 0:
        lines.append("  (no source share changes)")
    if report.get("capped_events"):
        caps_str = ", ".join(
            f"{e['lang']}/{e['source']}({e['before']:.3f}->{e['after']:.3f},cap={e['cap']:.2f})"
            for e in report["capped_events"]
        )
        lines.append(f"  CAPPED: {caps_str}")
    if report.get("missing_sources"):
        miss_str = ", ".join(f"{l}/{s}" for l, s in report["missing_sources"])
        lines.append(f"  UNSEEN_SOURCES_SKIPPED: {miss_str}")
    return "\n".join(lines)


# ---------------------------------------------------------------------------
# 5. Within-Language Per-Clip Quality Weighting (#5)
# ---------------------------------------------------------------------------


def apply_clip_quality_weights(
    cache,
    quality_path: str | Path,
    *,
    strength: float = 1.0,
    min_mult: float = 0.25,
    max_mult: float = 2.0,
    active_languages: list[str] | None = None,
    lang_source_max_share: dict[str, dict[str, float]] | None = None,
    train_row_idx_path: str | Path | None = None,
) -> dict[str, Any]:
    """Apply strictly within-language per-clip quality weighting from `clip_quality_v52.npz`.

    - Supports compact training order (`train_row_idx.npy` sibling, explicit `train_row_idx_path`,
      or `train_row_idx`/`row_idx` inside the `.npz`), verifying exact alignment with the base
      v5 training rows (`np.flatnonzero(cache.a["split"] == 0)[:M]`) before scattering scores.
    - Computes z-scores strictly within each language over `valid_mask` (never cross-language).
    - Validation/test rows, `valid_mask == False` rows, and newly appended v5.2 rows beyond the
      scored base rows receive neutral multiplier `1.0`.
    - Re-enforces optional `lang_source_max_share` caps and renormalizes every language back to
      its exact `cache.shares[lang]` so language shares never drift.
    """
    if strength < 0.0:
        raise ValueError(f"clip_quality_strength must be >= 0, got {strength}")
    if not (0.0 < min_mult <= 1.0 <= max_mult):
        raise ValueError(
            f"Expected 0 < min_mult <= 1.0 <= max_mult, got [{min_mult}, {max_mult}]"
        )
    if strength == 0.0:
        return {"enabled": False, "strength": 0.0, "languages": {}}

    p = Path(quality_path)
    if not p.is_file():
        raise FileNotFoundError(f"Clip quality file not found: {p}")

    a = cache.a
    n = len(a["frames"])
    langs = list(LANGUAGES if active_languages is None else active_languages)

    with np.load(p) as data:
        pred_utmos = np.asarray(data["pred_utmos"], dtype=np.float32)
        pred_snr = (
            np.asarray(data["pred_snr"], dtype=np.float32)
            if "pred_snr" in data.files
            else None
        )
        valid_mask = np.asarray(data["valid_mask"], dtype=bool)
        npz_row_idx = (
            np.asarray(data["row_idx"], dtype=np.int64)
            if "row_idx" in data.files
            else None
        )
        npz_train_row_idx = (
            np.asarray(data["train_row_idx"], dtype=np.int64)
            if "train_row_idx" in data.files
            else None
        )
        total_train_rows = (
            int(np.asarray(data["total_train_rows"]).item())
            if "total_train_rows" in data.files
            else None
        )

    m = len(pred_utmos)
    if len(valid_mask) != m or (pred_snr is not None and len(pred_snr) != m):
        raise ValueError(f"Mismatched array lengths in {p}")
    if total_train_rows is not None and total_train_rows != m:
        raise ValueError(
            f"total_train_rows={total_train_rows} != len(pred_utmos)={m} in {p}"
        )

    # Resolve global cache indices for the M scores.
    compact_mapping: np.ndarray | None = None
    mapping_source = "global_prefix"
    if npz_row_idx is not None:
        compact_mapping = npz_row_idx
        mapping_source = "npz:row_idx"
    elif npz_train_row_idx is not None:
        compact_mapping = npz_train_row_idx
        mapping_source = "npz:train_row_idx"
    elif train_row_idx_path is not None:
        mp = Path(train_row_idx_path)
        if not mp.is_file():
            raise FileNotFoundError(f"train_row_idx file not found: {mp}")
        compact_mapping = np.asarray(np.load(mp, mmap_mode="r"), dtype=np.int64)
        mapping_source = str(mp)
    else:
        sibling = p.with_name("train_row_idx.npy")
        if sibling.is_file():
            compact_mapping = np.asarray(np.load(sibling, mmap_mode="r"), dtype=np.int64)
            mapping_source = str(sibling)

    utmos_full = np.full(n, np.nan, dtype=np.float32)
    snr_full = np.full(n, np.nan, dtype=np.float32) if pred_snr is not None else None
    valid_full = np.zeros(n, dtype=bool)
    scored_global_mask = np.zeros(n, dtype=bool)

    if compact_mapping is not None:
        if len(compact_mapping) != m:
            raise ValueError(
                f"train_row_idx length mismatch ({len(compact_mapping)} vs {m} scores in {p})"
            )
        if m > 0:
            if int(compact_mapping.min()) < 0 or int(compact_mapping.max()) >= n:
                raise ValueError(
                    f"train_row_idx out of bounds [0, {n}): "
                    f"min={int(compact_mapping.min())}, max={int(compact_mapping.max())}"
                )
            if m > 1 and not bool(np.all(compact_mapping[1:] > compact_mapping[:-1])):
                raise ValueError("train_row_idx must be strictly increasing")
            if not bool(np.all(a["split"][compact_mapping] == 0)):
                raise ValueError(
                    "train_row_idx points to non-training rows (cache split alignment mismatch)"
                )
            # Fail closed if the cache's base training rows were reordered relative to train_row_idx.
            if mapping_source != "npz:row_idx":
                cache_train_prefix = np.flatnonzero(a["split"] == 0)[:m]
                if len(cache_train_prefix) != m or not np.array_equal(
                    compact_mapping, cache_train_prefix
                ):
                    raise ValueError(
                        "Compact train_row_idx alignment mismatch against cache training rows; "
                        "refusing to scatter misaligned quality scores"
                    )
        utmos_full[compact_mapping] = pred_utmos
        if snr_full is not None and pred_snr is not None:
            snr_full[compact_mapping] = pred_snr
        valid_full[compact_mapping] = valid_mask & np.isfinite(pred_utmos)
        scored_global_mask[compact_mapping] = True
    else:
        if total_train_rows is not None:
            raise ValueError(
                f"{p} uses compact training order (total_train_rows={total_train_rows}) "
                f"but sibling train_row_idx.npy was not found; place train_row_idx.npy next to "
                f"clip_quality_v52.npz or pass train_row_idx_path"
            )
        if m > n:
            raise ValueError(
                f"clip_quality file {p} has {m} rows, exceeding cache size {n}"
            )
        # Guard against accidentally passing a compact-train-order file without total_train_rows/train_row_idx.npy.
        n_train_total = int(np.sum(a["split"] == 0))
        if m == n_train_total and m < n and bool(np.any(a["split"][:m] != 0)):
            raise ValueError(
                f"{p} length ({m}) equals train row count while validation rows are interleaved "
                f"within [0, {m}); provide train_row_idx.npy to avoid compact-vs-global misalignment"
            )
        utmos_full[:m] = pred_utmos
        if snr_full is not None and pred_snr is not None:
            snr_full[:m] = pred_snr
        valid_full[:m] = valid_mask & np.isfinite(pred_utmos)
        scored_global_mask[:m] = True

    w = cache.weights.astype(np.float64, copy=True)
    prev_zero = w <= 0.0
    train = a["split"] == 0
    lsc = parse_nested_float_map(lang_source_max_share)
    sources = cache.meta["sources"]
    src_to_idx = {s: idx for idx, s in enumerate(sources)}
    lang_stats: dict[str, dict[str, Any]] = {}

    for lang_name in langs:
        li = LANGUAGES.index(lang_name)
        share = float(cache.shares[li])
        m_lang = a["language"] == li
        if share <= 0.0:
            w[m_lang] = 0.0
            continue
        m_tr = m_lang & train
        m_elig = m_tr & (~prev_zero)
        m_val = m_elig & valid_full

        n_elig = int(m_elig.sum())
        n_val = int(m_val.sum())
        if n_val >= 2:
            u = utmos_full[m_val].astype(np.float64)
            u_mean = float(u.mean())
            u_std = float(u.std())
            z_u = np.clip((u - u_mean) / u_std, -3.0, 3.0) if u_std > 1e-6 else np.zeros_like(u)

            z = z_u
            if snr_full is not None:
                s = snr_full[m_val].astype(np.float64)
                s_fin = np.isfinite(s)
                if int(s_fin.sum()) >= 2:
                    s_mean = float(s[s_fin].mean())
                    s_std = float(s[s_fin].std())
                    if s_std > 1e-6:
                        z_s = np.zeros_like(s)
                        z_s[s_fin] = np.clip((s[s_fin] - s_mean) / s_std, -3.0, 3.0)
                        z = 0.75 * z_u + 0.25 * z_s

            mult = np.clip(np.exp(0.5 * float(strength) * z), float(min_mult), float(max_mult))
            w[m_val] *= mult
            lang_stats[lang_name] = {
                "n_valid": n_val,
                "n_neutral": n_elig - n_val,
                "mean_utmos": round(u_mean, 3),
                "min_mult": round(float(mult.min()), 3),
                "max_mult": round(float(mult.max()), 3),
            }
        else:
            lang_stats[lang_name] = {
                "n_valid": n_val,
                "n_neutral": n_elig - n_val,
                "mean_utmos": None,
                "min_mult": 1.0,
                "max_mult": 1.0,
            }

        # Re-enforce optional per-source max share caps before final language renormalization.
        w[prev_zero] = 0.0
        cap_map = lsc.get(lang_name, {})
        if cap_map:
            _enforce_lang_source_caps(
                w, a, sources, src_to_idx, m_lang, m_tr, lang_name, cap_map
            )

        # Exact per-language renormalization back to cache.shares[li].
        w[prev_zero] = 0.0
        denom = float(np.sum(w[m_tr] * a["frames"][m_tr]))
        assert denom > 0.0, f"No eligible training frames remain for language {lang_name}"
        w[m_lang] *= share / denom

    w[prev_zero] = 0.0
    cache.weights = w
    neutral_unscored_train = int(np.sum(train & (~scored_global_mask)))
    return {
        "enabled": True,
        "strength": float(strength),
        "min_mult": float(min_mult),
        "max_mult": float(max_mult),
        "scored_rows": m,
        "mapping_source": mapping_source,
        "neutral_appended_rows": neutral_unscored_train,
        "languages": lang_stats,
    }


# ---------------------------------------------------------------------------
# 6. Shared CLI / Config / Cache / Sampler Integration Helpers
# ---------------------------------------------------------------------------


def add_v52_data_control_args(parser) -> None:
    """Register opt-in Pokka 1.1 (v5.2) data-control CLI flags on a trainer ArgumentParser."""
    parser.add_argument(
        "--reference-blocklist",
        default=None,
        help="Optional CSV path of fully-quiet reference rows to replace deterministically (v5.2)",
    )
    parser.add_argument(
        "--reference-masks",
        default=None,
        help="Optional JSON path of per-frame voice activity masks for quiet-crop retry (v5.2)",
    )
    parser.add_argument(
        "--target-trim-path",
        default=None,
        help="Optional NPZ path (`target_trim_v52.npz`) for on-the-fly target edge silence trimming",
    )
    parser.add_argument(
        "--target-trim-min-frames",
        type=int,
        default=None,
        help="Minimum remaining target frames preserved by edge trimming (default 12)",
    )
    parser.add_argument(
        "--lang-source-weights",
        default=None,
        help="Optional JSON string or YAML/JSON file mapping {lang: {source: weight}}",
    )
    parser.add_argument(
        "--lang-source-max-share",
        default=None,
        help="Optional JSON string or YAML/JSON file mapping {lang: {source: max_share}}",
    )
    parser.add_argument(
        "--clip-quality-path",
        default=None,
        help="Optional NPZ path (`clip_quality_v52.npz`) for within-language per-clip quality weighting",
    )
    parser.add_argument(
        "--clip-quality-strength",
        type=float,
        default=None,
        help="Strength of within-language per-clip quality weighting (default 0.0 = disabled)",
    )
    parser.add_argument(
        "--clip-quality-min-mult",
        type=float,
        default=None,
        help="Minimum per-clip quality multiplier (default 0.25)",
    )
    parser.add_argument(
        "--clip-quality-max-mult",
        type=float,
        default=None,
        help="Maximum per-clip quality multiplier (default 2.0)",
    )


_V52_PATH_FIELDS = (
    "reference_blocklist",
    "reference_masks",
    "target_trim_path",
    "clip_quality_path",
)
_V52_SCALAR_FIELDS = (
    "target_trim_min_frames",
    "clip_quality_strength",
    "clip_quality_min_mult",
    "clip_quality_max_mult",
)
_V52_MAP_FIELDS = ("lang_source_weights", "lang_source_max_share")


def resolve_v52_data_control_args(opts, args) -> None:
    """Merge CLI overrides onto `V5Args`, validate ranges, and sync back onto `opts`."""
    for name in _V52_PATH_FIELDS:
        val = getattr(opts, name, None)
        if val is not None:
            setattr(args, name, val or None)
    for name in _V52_SCALAR_FIELDS:
        val = getattr(opts, name, None)
        if val is not None:
            setattr(args, name, val)
    for name in _V52_MAP_FIELDS:
        val = getattr(opts, name, None)
        setattr(args, name, parse_nested_float_map(val if val is not None else getattr(args, name)))

    if args.target_trim_min_frames < 1:
        raise ValueError(f"target_trim_min_frames must be >= 1, got {args.target_trim_min_frames}")
    if args.clip_quality_strength < 0.0:
        raise ValueError(f"clip_quality_strength must be >= 0, got {args.clip_quality_strength}")
    if not (0.0 < args.clip_quality_min_mult <= 1.0 <= args.clip_quality_max_mult):
        raise ValueError(
            f"clip_quality_min_mult/max_mult must satisfy 0 < min <= 1 <= max, "
            f"got [{args.clip_quality_min_mult}, {args.clip_quality_max_mult}]"
        )

    for name in (*_V52_PATH_FIELDS, *_V52_SCALAR_FIELDS, *_V52_MAP_FIELDS):
        setattr(opts, name, getattr(args, name))


def apply_v52_cache_controls(
    cache,
    args,
    *,
    active_languages: list[str],
    is_main: bool = True,
    flat_source_weights: dict[str, float] | None = None,
    min_vf_frames: int = 0,
    min_vf_penalty: float = 1.0,
    log_prefix: str = "",
) -> dict[str, Any]:
    """Apply all configured opt-in v5.2 cache controls in safe invariant-preserving order.

    Order:
      1. Multi-file exclusions (verified against original untrimmed frame counts).
      2. On-the-fly target edge trimming (`target_trim_v52.npz`).
      3. Language-scoped `(lang, source)` weights + exact single-speaker share caps.
      4. Within-language per-clip quality weighting (with cap re-enforcement + exact language share).
      5. Quiet-reference blocklist & silence-crop retry masks.
    """
    prefix = f"{log_prefix}_" if log_prefix else ""

    # 1. Multi-file exclusions
    exclude_paths = normalize_exclude_paths(args.exclude_ids)
    excluded_ids: frozenset[int] = frozenset()
    if exclude_paths:
        excluded_ids = apply_multi_exclusions(cache, exclude_paths)
        if is_main:
            print(
                f"{prefix}EXCLUDED_IDS count={len(excluded_ids)} paths={exclude_paths}",
                flush=True,
            )

    # 2. Target edge dead-silence trimming
    trim_report: dict[str, int] | None = None
    if args.target_trim_path:
        trim_report = apply_target_trims(
            cache,
            args.target_trim_path,
            min_remaining_frames=args.target_trim_min_frames,
        )
        if is_main:
            print(
                f"{prefix}TARGET_TRIM rows_trimmed={trim_report['rows_trimmed']} "
                f"clamped={trim_report['rows_clamped']} frames_removed={trim_report['frames_removed']}",
                flush=True,
            )

    # 3. Language-scoped (lang, source) weights + single-speaker share caps
    source_report: dict[str, Any] | None = None
    has_source_controls = bool(
        args.lang_source_weights
        or args.lang_source_max_share
        or flat_source_weights is not None
    )
    if has_source_controls:
        source_report = apply_lang_source_weights_and_caps(
            cache,
            lang_source_weights=args.lang_source_weights,
            lang_source_max_share=args.lang_source_max_share,
            flat_source_weights=flat_source_weights,
            min_vf_frames=min_vf_frames,
            min_vf_penalty=min_vf_penalty,
            excluded_ids=excluded_ids,
            active_languages=active_languages,
        )
        if is_main:
            print(format_source_share_report(source_report), flush=True)

    # 4. Within-language per-clip quality weighting
    quality_report: dict[str, Any] | None = None
    if args.clip_quality_path and args.clip_quality_strength > 0.0:
        quality_report = apply_clip_quality_weights(
            cache,
            args.clip_quality_path,
            strength=args.clip_quality_strength,
            min_mult=args.clip_quality_min_mult,
            max_mult=args.clip_quality_max_mult,
            active_languages=active_languages,
            lang_source_max_share=args.lang_source_max_share,
        )
        if is_main:
            print(
                f"{prefix}CLIP_QUALITY strength={args.clip_quality_strength} "
                f"range=[{args.clip_quality_min_mult}, {args.clip_quality_max_mult}] "
                f"scored={quality_report['scored_rows']} neutral_appended={quality_report['neutral_appended_rows']}",
                flush=True,
            )

    # 5. Quiet-reference blocklist & silence masks
    blocked_refs: frozenset[int] = frozenset()
    if args.reference_blocklist:
        blocked_refs = load_reference_blocklist(
            args.reference_blocklist, cache.a, cache.meta["languages"]
        )
    voice_masks: dict[int, str] = {}
    if args.reference_masks:
        voice_masks = load_reference_masks(args.reference_masks, cache.a)
    if (blocked_refs or voice_masks) and is_main:
        print(
            f"{prefix}REFERENCE_SAFETY blocked_refs={len(blocked_refs)} voice_masks={len(voice_masks)}",
            flush=True,
        )

    return {
        "excluded_ids": excluded_ids,
        "exclude_paths": exclude_paths,
        "blocked_refs": blocked_refs,
        "voice_masks": voice_masks,
        "trim_report": trim_report,
        "source_report": source_report,
        "quality_report": quality_report,
    }


def build_v52_train_sampler(
    cache,
    *,
    seed: int,
    rank: int,
    args,
    controls: dict[str, Any],
    text_dropout: float,
    voice_dropout: float,
):
    """Build plain `Sampler` when no v5.1/v5.2 row/reference controls are active, else `V52Sampler`."""
    from pokka.data.cache import Sampler

    excluded_ids = controls["excluded_ids"]
    blocked_refs = controls["blocked_refs"]
    voice_masks = controls["voice_masks"]
    common = dict(
        rank=rank,
        text_dropout=text_dropout,
        voice_dropout=voice_dropout,
        voice_crop_min_frames=args.voice_crop_min_frames,
        voice_crop_max_frames=args.voice_crop_max_frames,
        stitch_prob=args.stitch_prob,
    )
    if excluded_ids or blocked_refs or voice_masks:
        return V52Sampler(
            cache,
            seed,
            excluded_ids=excluded_ids,
            blocked_refs=blocked_refs,
            voice_masks=voice_masks,
            **common,
        )
    return Sampler(cache, seed, **common)

