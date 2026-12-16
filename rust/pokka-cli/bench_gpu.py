"""Compare warm streaming with identical Q4 weights, tokens, voice and noise."""

import argparse
import re
import subprocess
import tempfile
import time
from pathlib import Path
from statistics import median

import numpy as np

from pokka import PokkaTTS

PROMPTS = {
    "short": "The morning sunlight filled the room as I opened the window.",
    "long": (
        "In 2026, lightweight speech models can finally run on a regular laptop at real-time speed, "
        "while still sounding natural enough for everyday reading, voice assistants, and long-form narration."
    ),
}
CLI = Path(__file__).resolve().parents[1] / "target/release/pokka-cli"


def mlx_runs(model, tokens, voice, noise, runs):
    for _ in range(runs):
        start = time.perf_counter()
        stream = model.stream_audio(
            tokens, voice, temp=0.25, mimi_chunk_frames=4, noise_override=noise
        )
        first, _ = next(stream)
        latency = time.perf_counter() - start
        samples = len(first) + sum(len(chunk) for chunk, _ in stream)
        seconds = time.perf_counter() - start
        yield latency * 1000, samples / 24000 / seconds, samples / 24000


def rust_runs(cli, bundle, tokens, noise_file, runs, backend):
    cmd = [
        str(cli),
        str(bundle),
        ",".join(map(str, tokens)),
        f"--{backend}",
        "--voice",
        "en-us-f",
        "--chunk",
        "4",
        "--noise-f32-file",
        str(noise_file),
        "--runs",
        str(runs),
    ]
    output = subprocess.check_output(cmd, text=True)
    for line in output.splitlines():
        if line.startswith("run="):
            stats = dict(re.findall(r"(\w+)=([\d.]+)", line))
            yield float(stats["ttfa"]), float(stats["speed"]), float(stats["audio"])


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("release", type=Path)
    parser.add_argument(
        "--baseline", type=Path, help="Optional previous pokka-cli binary"
    )
    parser.add_argument("--runs", type=int, default=5)
    args = parser.parse_args()
    if args.runs < 1:
        parser.error("--runs must be positive")
    noise = np.random.default_rng(470).normal(0, 0.5, (300, 32)).astype("float32")
    with tempfile.TemporaryDirectory() as tmp:
        noise_file = Path(tmp) / "noise.bin"
        noise.tofile(noise_file)
        for variant in ("mini", "pokka"):
            tts = PokkaTTS.from_pretrained(
                str(args.release), variant=variant, backend="mlx"
            )
            voice = tts.load_voice("en-us-f")
            bundle = args.release / (
                "pokka-mini-mlx-q4" if variant == "mini" else "pokka-mlx-q4"
            )
            for name, text in PROMPTS.items():
                tokens = tts.frontend.encode("en", text, variety="en-US")
                # MLX compiles on demand. Allow a second warmup for shape changes.
                samples = {
                    "mlx": list(
                        mlx_runs(tts.model, tokens, voice, noise, args.runs + 2)
                    )[2:]
                }
                for label, cli, backend in (
                    ("baseline", args.baseline, "gpu"),
                    ("wgpu", CLI, "wgpu"),
                    ("metal", CLI, "metal"),
                ):
                    if cli:
                        samples[label] = list(
                            rust_runs(
                                cli, bundle, tokens, noise_file, args.runs + 1, backend
                            )
                        )[1:]
                for label, rows in samples.items():
                    if len(rows) != args.runs:
                        raise RuntimeError(f"Missing measurements for {label}")
                    ms, speed, audio = map(median, zip(*rows, strict=True))
                    print(
                        f"{variant} {name} {label}  {ms:.1f} ms  {speed:.2f}x  {audio:.2f}s audio",
                        flush=True,
                    )


if __name__ == "__main__":
    main()
