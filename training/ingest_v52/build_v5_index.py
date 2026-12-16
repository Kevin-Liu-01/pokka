"""Build a fast binary reference index of ALL 14.48M v5 clips (train + val + test)
from BYU RC's read-only catalog.sqlite for exact/normalized text & HiFiTTS2 ID dedup.
"""

from __future__ import annotations

import argparse
import json
import sqlite3
import sys
import time
from collections import Counter
from pathlib import Path

import numpy as np

_HERE = Path(__file__).resolve().parent
if str(_HERE) not in sys.path:
    sys.path.insert(0, str(_HERE))

from common import (  # noqa: E402
    exact_text_key,
    normalize_text,
    parse_hifitts2_origin,
    sha256_u64,
)

DEFAULT_SQLITE = Path(
    "scratch/multilingual25-v4-four/catalog.sqlite"
)
DEFAULT_OUT = Path(
    "scratch/ingest-v52/v5_ref_index"
)

SPLIT_CODE = {"train": 0, "validation": 1, "test": 2}


def build_index(sqlite_path: Path, out_dir: Path) -> dict:
    t0 = time.perf_counter()
    out_dir.mkdir(parents=True, exist_ok=True)
    con = sqlite3.connect(f"file:{sqlite_path}?mode=ro&immutable=1", uri=True)
    total = int(con.execute("SELECT COUNT(*) FROM clips").fetchone()[0])
    print(f"[v5_index] Scanning {total:,} rows from {sqlite_path} ...", flush=True)

    # 64-bit truncated SHA-256 arrays (collision probability at 14.5M rows ~ 5e-6;
    # we store both exact & normalized u64 + split bitmask!)
    norm_hashes = np.empty(total, dtype=np.uint64)
    exact_hashes = np.empty(total, dtype=np.uint64)
    splits = np.empty(total, dtype=np.uint8)

    # Also build exact full-text normalized hash sets per split for val & test (tiny: ~312k rows)
    val_test_norm_u64: list[np.uint64] = []
    val_test_exact_u64: list[np.uint64] = []

    # HiFiTTS2 LibriVox metadata for strict EN reader/book/chapter dedup
    hifitts2_readers_by_split: dict[str, set[str]] = {
        "train": set(),
        "validation": set(),
        "test": set(),
    }
    hifitts2_books_by_split: dict[str, set[str]] = {
        "train": set(),
        "validation": set(),
        "test": set(),
    }
    hifitts2_chapters_by_split: dict[str, set[str]] = {
        "train": set(),
        "validation": set(),
        "test": set(),
    }
    hifitts2_dur_norm_pairs: list[tuple[int, np.uint64]] = []

    split_counts = Counter()
    lang_counts = Counter()

    cur = con.execute(
        "SELECT language, source, split, text, origin, duration FROM clips"
    )
    i = 0
    for lang, source, split, text, origin, duration in cur:
        sc = SPLIT_CODE.get(split, 3)
        split_counts[split] += 1
        lang_counts[lang] += 1
        ek = exact_text_key(text)
        nk = normalize_text(text, lang=lang)
        eh = sha256_u64(ek) if ek else np.uint64(0)
        nh = sha256_u64(nk) if nk else np.uint64(0)
        exact_hashes[i] = eh
        norm_hashes[i] = nh
        splits[i] = sc

        if sc in (1, 2):
            if nh != 0:
                val_test_norm_u64.append(nh)
            if eh != 0:
                val_test_exact_u64.append(eh)

        if lang == "en" and source == "hifitts2":
            rid, bid, cstem = parse_hifitts2_origin(origin or "")
            if rid:
                hifitts2_readers_by_split.setdefault(split, set()).add(rid)
            if rid and bid:
                hifitts2_books_by_split.setdefault(split, set()).add(f"{rid}/{bid}")
            if cstem:
                hifitts2_chapters_by_split.setdefault(split, set()).add(cstem)
            if duration is not None and nh != 0:
                hifitts2_dur_norm_pairs.append((int(round(float(duration) * 20.0)), nh))

        i += 1
        if i % 2_000_000 == 0:
            print(
                f"[v5_index]   {i:,}/{total:,} ({time.perf_counter()-t0:.1f}s)",
                flush=True,
            )

    assert i == total
    print("[v5_index] Sorting unique hash tables ...", flush=True)
    # Save sorted unique uint64 arrays (exclude 0)
    norm_all_sorted = np.unique(norm_hashes[norm_hashes != 0])
    exact_all_sorted = np.unique(exact_hashes[exact_hashes != 0])
    norm_vt_sorted = np.unique(np.array(val_test_norm_u64, dtype=np.uint64))
    exact_vt_sorted = np.unique(np.array(val_test_exact_u64, dtype=np.uint64))

    np.save(out_dir / "v5_norm_u64.npy", norm_all_sorted)
    np.save(out_dir / "v5_exact_u64.npy", exact_all_sorted)
    np.save(out_dir / "v5_valtest_norm_u64.npy", norm_vt_sorted)
    np.save(out_dir / "v5_valtest_exact_u64.npy", exact_vt_sorted)

    hifi_meta = {
        "readers_all": sorted(
            set().union(*hifitts2_readers_by_split.values())
        ),
        "readers_train": sorted(hifitts2_readers_by_split["train"]),
        "readers_validation": sorted(hifitts2_readers_by_split["validation"]),
        "readers_test": sorted(hifitts2_readers_by_split["test"]),
        "books_all": sorted(set().union(*hifitts2_books_by_split.values())),
        "chapters_all": sorted(set().union(*hifitts2_chapters_by_split.values())),
    }
    (out_dir / "hifitts2_ids.json").write_text(
        json.dumps(hifi_meta), encoding="utf-8"
    )

    summary = {
        "total_rows": total,
        "split_counts": dict(split_counts),
        "unique_norm_hashes": int(len(norm_all_sorted)),
        "unique_exact_hashes": int(len(exact_all_sorted)),
        "unique_valtest_norm_hashes": int(len(norm_vt_sorted)),
        "unique_valtest_exact_hashes": int(len(exact_vt_sorted)),
        "hifitts2_readers_all": len(hifi_meta["readers_all"]),
        "hifitts2_readers_train": len(hifi_meta["readers_train"]),
        "hifitts2_readers_val": len(hifi_meta["readers_validation"]),
        "hifitts2_readers_test": len(hifi_meta["readers_test"]),
        "hifitts2_books_all": len(hifi_meta["books_all"]),
        "hifitts2_chapters_all": len(hifi_meta["chapters_all"]),
        "elapsed_s": round(time.perf_counter() - t0, 2),
    }
    (out_dir / "summary.json").write_text(
        json.dumps(summary, indent=2), encoding="utf-8"
    )
    print(f"[v5_index] DONE: {json.dumps(summary, indent=2)}", flush=True)
    return summary


if __name__ == "__main__":
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--sqlite", type=Path, default=DEFAULT_SQLITE)
    ap.add_argument("--out", type=Path, default=DEFAULT_OUT)
    args = ap.parse_args()
    build_index(args.sqlite, args.out)
