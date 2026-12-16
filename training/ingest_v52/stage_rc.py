"""Stage pinned Pokka v5.2 datasets onto BYU RC scratch with inventory & license verification."""

from __future__ import annotations

import argparse
import fnmatch
import json
import sys
import time
from pathlib import Path

_HERE = Path(__file__).resolve().parent
if str(_HERE) not in sys.path:
    sys.path.insert(0, str(_HERE))

from common import DATASETS, DatasetSpec, write_attribution_notice  # noqa: E402

DEFAULT_ROOT = Path("scratch/ingest-v52")


def stage_one(spec: DatasetSpec, root: Path, *, max_workers: int = 4) -> dict:
    from huggingface_hub import snapshot_download

    t0 = time.perf_counter()
    dest = root / "raw" / spec.key / spec.revision
    dest.mkdir(parents=True, exist_ok=True)
    allow = [
        *spec.include,
        *spec.extra_blocklist_patterns,
        "README*",
        "LICENSE*",
        "NOTICE*",
        "provenance.json",
    ]
    print(
        f"[stage] {spec.key} ({spec.repo_id} @ {spec.revision[:10]}) -> {dest}",
        flush=True,
    )
    snapshot_download(
        repo_id=spec.repo_id,
        repo_type="dataset",
        revision=spec.revision,
        allow_patterns=allow,
        local_dir=str(dest),
        cache_dir=str(root / ".hf_cache"),
        token=False,
        max_workers=max_workers,
    )

    matched = sorted(
        {
            f
            for pattern in spec.include
            for f in dest.rglob("*")
            if f.is_file()
            and fnmatch.fnmatchcase(f.relative_to(dest).as_posix(), pattern)
        }
    )
    total_bytes = sum(f.stat().st_size for f in matched)
    if spec.expected_files is not None and len(matched) != spec.expected_files:
        raise ValueError(
            f"{spec.key}: expected {spec.expected_files} files, got {len(matched)}"
        )
    if spec.expected_bytes is not None and total_bytes != spec.expected_bytes:
        raise ValueError(
            f"{spec.key}: expected {spec.expected_bytes} bytes, got {total_bytes}"
        )

    notice_path = write_attribution_notice(dest, spec)
    elapsed = time.perf_counter() - t0
    info = {
        "key": spec.key,
        "lang": spec.lang,
        "repo_id": spec.repo_id,
        "revision": spec.revision,
        "license": spec.license,
        "staged_dir": str(dest),
        "matched_files": len(matched),
        "matched_bytes": total_bytes,
        "notice_path": str(notice_path),
        "elapsed_s": round(elapsed, 2),
    }
    (dest / "STAGE_COMPLETE.json").write_text(
        json.dumps(info, indent=2), encoding="utf-8"
    )
    print(
        f"[stage] DONE {spec.key}: {len(matched)} files, {total_bytes/1e9:.3f} GB in {elapsed:.1f}s",
        flush=True,
    )
    return info


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument(
        "datasets",
        nargs="*",
        default=list(DATASETS.keys()),
        choices=list(DATASETS.keys()),
    )
    ap.add_argument("--root", type=Path, default=DEFAULT_ROOT)
    ap.add_argument("--max-workers", type=int, default=4)
    args = ap.parse_args()

    results = []
    for k in args.datasets:
        results.append(stage_one(DATASETS[k], args.root, max_workers=args.max_workers))
    print(json.dumps(results, indent=2))


if __name__ == "__main__":
    main()
