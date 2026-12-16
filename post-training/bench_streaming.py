"""Measure the public streaming API, one fresh Python process per backend/model."""

import argparse
import json
import resource
import sys
import time
from pathlib import Path
from statistics import median

import numpy as np
import soundfile as sf

from pokka import PokkaTTS

MINI = {"en", "es", "fr", "de", "it", "pt", "ru", "ar", "zh", "ja", "ko", "hi", "cs", "uk", "fa"}


def stream(tts, case):
    start = time.perf_counter()
    it = tts.stream(case["text"], lang=case["lang"], variety=case["variety"])
    head = next(it)
    ttfa = time.perf_counter() - start
    pcm = np.concatenate([head, *it])
    wall = time.perf_counter() - start
    assert len(head) and np.isfinite(pcm).all() and np.any(pcm)
    return pcm, ttfa * 1000, len(pcm) / tts.SAMPLE_RATE / wall


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("backend", choices=("metal", "cpu", "wgpu"))
    parser.add_argument("variant", choices=("mini", "pokka"))
    parser.add_argument("--runs", type=int, default=3)
    parser.add_argument("--bundles", type=Path, default=Path("outputs/hf-release-pokka"))
    parser.add_argument("--output", type=Path, default=Path("outputs/runtime-streaming"))
    args = parser.parse_args()
    if args.runs < 1:
        parser.error("runs must be positive")
    out = args.output / args.backend / "languages" / args.variant
    out.mkdir(parents=True, exist_ok=True)
    cases = json.loads(Path("tests/fixtures/frontend_v5.json").read_text())
    tts = PokkaTTS.from_pretrained(args.bundles, variant=args.variant, backend=args.backend)
    rows = []
    for case in cases:
        lang = case["lang"]
        if args.variant == "mini" and lang not in MINI:
            continue
        stream(tts, case)
        timings = []
        for _ in range(args.runs):
            pcm, first, speed = stream(tts, case)
            timings.append((first, speed))
        path = out / f"{lang}.wav"
        sf.write(path, pcm, tts.SAMPLE_RATE)
        rows.append(
            {
                "id": lang,
                "language": lang,
                "ref_text": case["text"],
                "wav_path": str(path.resolve()),
                "ttfa_ms": median(t[0] for t in timings),
                "speed_xrt": median(t[1] for t in timings),
                "audio_s": len(pcm) / tts.SAMPLE_RATE,
            }
        )
    rss = resource.getrusage(resource.RUSAGE_SELF).ru_maxrss
    summary = {
        "backend": tts.backend,
        "variant": args.variant,
        "languages": len(rows),
        "runs": args.runs,
        "peak_rss_mib": rss / (2**20 if sys.platform == "darwin" else 1024),
        "median_ttfa_ms": median(r["ttfa_ms"] for r in rows),
        "median_speed_xrt": median(r["speed_xrt"] for r in rows),
    }
    for suffix, result in [("manifest", rows), ("summary", summary)]:
        (out.parent / f"{args.variant}_{suffix}.json").write_text(json.dumps(result, indent=2))
    print(summary, flush=True)


if __name__ == "__main__":
    main()
