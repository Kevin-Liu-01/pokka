"""Rewrite RC paths in rsynced Qwen manifests to local NVMe + local MiniMax cache paths."""

import os
from pathlib import Path
from common import LANGS, ROOT, dataset, read, write


def main():
    data = dataset()
    fixed = 0
    for manifest in sorted((ROOT / "qwen").glob("*/*/manifest.json")):
        lang = manifest.parent.name
        name = LANGS[lang]
        rows = read(manifest)
        for i, r in enumerate(rows):
            r["wav_path"] = str((manifest.parent / f"{i:03}.wav").resolve())
            [ref] = sorted((data / "speaker" / name / r["speaker"]).glob("*.mp3"))
            r["ref_wav"] = str(ref)
        write(manifest, rows)
        fixed += 1
    print(f"Rewrote local paths in {fixed} Qwen manifests under {ROOT / 'qwen'}")


if __name__ == "__main__":
    main()
