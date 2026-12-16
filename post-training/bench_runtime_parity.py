"""Regenerate the release evaluation from its original input manifests."""

import argparse
import json
import time
from pathlib import Path

import soundfile as sf

from pokka.inference.tts import PokkaTTS


def generate(args, variant, name):
    tts = PokkaTTS.from_pretrained(args.bundles / f"{variant}-mlx-q4", backend=args.backend)
    for suite in ("en-studio", "seed-eval", "minimax"):
        source = args.inputs / suite / f"{name}_manifest.json"
        dest = args.output / args.backend / suite / name
        dest.mkdir(parents=True, exist_ok=True)
        manifest = dest.parent / source.name
        if manifest.exists():
            continue
        voices = {}
        rows = json.loads(source.read_text())
        for i, row in enumerate(rows):
            path = dest / Path(row["wav_path"]).name
            ref = row.get("ref_wav")
            if ref and ref not in voices:
                voices[ref] = tts.encode_voice(ref, max_seconds=5)
            start = time.perf_counter()
            wave, _ = tts.generate(
                row["ref_text"],
                lang=row["language"],
                voice=voices[ref] if ref else row["voice"],
                variety=row.get("variety"),
                temp=0.25,
            )
            elapsed = time.perf_counter() - start
            sf.write(path, wave, 24000)
            row.update(
                wav_path=str(path.resolve()),
                audio_s=len(wave) / 24000,
                gen_s=elapsed,
                speed_xrt=len(wave) / 24000 / elapsed,
            )
            if i % 50 == 0:
                print(variant, suite, i, len(rows), flush=True)
        manifest.write_text(json.dumps(rows, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("backend", choices=("metal", "wgpu", "cpu"))
    parser.add_argument("--inputs", type=Path, default=Path("outputs/v5-release-benchmarks"))
    parser.add_argument("--bundles", type=Path, default=Path("outputs/hf-release-pokka"))
    parser.add_argument("--output", type=Path, default=Path("outputs/runtime-parity"))
    args = parser.parse_args()
    generate(args, "pokka-mini", "pokka_mini_12l")
    generate(args, "pokka", "pokka_421m_30k")
