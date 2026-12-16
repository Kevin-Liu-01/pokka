"""Stage pinned MushanW/GLOBE_V2 (CC0-1.0) train parquets on BYU RC scratch."""

from __future__ import annotations

import argparse
import json
import time
from pathlib import Path

REPO_ID = "MushanW/GLOBE_V2"
REVISION = "ff1d667d02492b92f6c019c2c35b2db04e61a077"
EXPECTED_TRAIN_PARQUETS = 164
DEFAULT_ROOT = Path("scratch/ingest-v52")


def write_globe_notice(dest: Path) -> Path:
    notice = dest / "LICENSE_AND_ATTRIBUTION.md"
    notice.write_text(
        "\n".join(
            [
                "# License & Attribution Notice — en_globe_v2",
                "",
                f"- **Dataset:** `{REPO_ID}`",
                f"- **Pinned Revision:** `{REVISION}`",
                "- **License:** `CC0-1.0` (Public Domain Dedication)",
                "- **Language:** `en` (strictly `train` split only)",
                "- **Notes:** Derived from Mozilla Common Voice (CC0-1.0) with studio restoration; "
                "commercial-safe under CC0-1.0. Filtered with GPU UTMOS22 quality gates and "
                "dual-agreement Wav2Vec2 accent verification for Pokka 1.1.",
                "",
            ]
        ),
        encoding="utf-8",
    )
    return notice


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--root", type=Path, default=DEFAULT_ROOT)
    ap.add_argument("--max-workers", type=int, default=8)
    args = ap.parse_args()

    from huggingface_hub import snapshot_download

    t0 = time.perf_counter()
    dest = args.root / "raw" / "en_globe_v2" / REVISION
    dest.mkdir(parents=True, exist_ok=True)
    print(f"[stage_globe_v2] {REPO_ID} @ {REVISION[:10]} -> {dest}", flush=True)
    snapshot_download(
        repo_id=REPO_ID,
        repo_type="dataset",
        revision=REVISION,
        allow_patterns=["data/train-*.parquet", "README*", "LICENSE*", "NOTICE*"],
        local_dir=str(dest),
        cache_dir=str(args.root / ".hf_cache"),
        token=False,
        max_workers=args.max_workers,
    )

    parquets = sorted((dest / "data").glob("train-*.parquet"))
    total_bytes = sum(p.stat().st_size for p in parquets)
    if len(parquets) != EXPECTED_TRAIN_PARQUETS:
        raise ValueError(
            f"Expected {EXPECTED_TRAIN_PARQUETS} train parquets, got {len(parquets)}"
        )

    notice_path = write_globe_notice(dest)
    elapsed = time.perf_counter() - t0
    info = {
        "key": "en_globe_v2",
        "lang": "en",
        "repo_id": REPO_ID,
        "revision": REVISION,
        "license": "CC0-1.0",
        "staged_dir": str(dest),
        "matched_files": len(parquets),
        "matched_bytes": total_bytes,
        "notice_path": str(notice_path),
        "elapsed_s": round(elapsed, 2),
    }
    (dest / "STAGE_COMPLETE.json").write_text(
        json.dumps(info, indent=2), encoding="utf-8"
    )
    print(
        f"[stage_globe_v2] DONE: {len(parquets)} train parquets, "
        f"{total_bytes / 1e9:.2f} GB in {elapsed:.1f}s",
        flush=True,
    )


if __name__ == "__main__":
    main()
