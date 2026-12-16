"""Score regenerated audio with the release Whisper, UTMOS and WavLM scripts.

Reuse transcripts only when the regenerated WAV is byte-identical. Pass --asr
with a Python environment containing the ASR transcription tool. Run from the project root.
"""

import argparse
import json
import os
import subprocess
import sys
from pathlib import Path

ROOT = Path("outputs/runtime-parity")
RELEASE = Path("outputs/v5-release-benchmarks")


def score(manifest, asr):
    name = manifest.name.removesuffix("_manifest.json")

    def path(suffix):
        return manifest.with_name(f"{name}_{suffix}.json")

    if path("scored").exists():
        return
    rows = json.loads(manifest.read_text())
    old = RELEASE / manifest.parent.name / path("asr").name
    cached = {}
    if old.exists():
        cached = {r["id"]: r for r in json.loads(old.read_text())["rows"]}
    if not path("asr").exists():
        pending = []
        for row in rows:
            ref = cached.get(row["id"])
            if (
                ref
                and ref["language"] == row["language"]
                and Path(ref["wav_path"]).read_bytes() == Path(row["wav_path"]).read_bytes()
            ):
                row["hypothesis"] = ref["hypothesis"]
            else:
                pending.append(row)
        print(manifest, len(pending), "new transcripts", flush=True)
        if pending:
            path("pending").write_text(json.dumps(pending))
            subprocess.run(
                [asr, RELEASE / "scripts/asr_transcribe.py", "--manifest", path("pending"), "--out", path("fresh")],
                check=True,
            )
            fresh = json.loads(path("fresh").read_text())["rows"]
            assert [r["id"] for r in fresh] == [r["id"] for r in pending]
            for row, result in zip(pending, fresh):
                row["hypothesis"] = result["hypothesis"]
        path("asr").write_text(
            json.dumps({"asr_model": "whisper-large-v3-turbo", "rows": rows})
        )
    # WavLM's TDNN needs enough frames to compute a speaker embedding.
    # Keep failed short clips in the transcription and naturalness scores.
    inputs = path("asr")
    data = json.loads(inputs.read_text())
    short = {r["id"]: r["ref_wav"] for r in data["rows"] if r.get("ref_wav") and r["audio_s"] < 0.5}
    if short:
        for row in data["rows"]:
            if row["id"] in short:
                row["ref_wav"] = None
        inputs = path("metrics_input")
        inputs.write_text(json.dumps(data))
    subprocess.run(
        [
            sys.executable,
            RELEASE / "scripts/score_metrics.py",
            "--asr-json",
            inputs,
            "--out",
            path("scored"),
            "--utmos",
            *(["--wavlm"] if any(r.get("ref_wav") for r in data["rows"]) else []),
        ],
        check=True,
    )

    if short:
        scored = json.loads(path("scored").read_text())
        for row in scored["rows"]:
            if row["id"] in short:
                row["ref_wav"] = short[row["id"]]
        path("scored").write_text(json.dumps(scored, ensure_ascii=False, indent=2))
        inputs.unlink()


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--asr", default=".venv-asr/bin/python")
    parser.add_argument("--output", type=Path, default=ROOT)
    args = parser.parse_args()
    os.environ.setdefault("HF_HUB_OFFLINE", "1")
    for manifest in sorted(args.output.glob("*/*/*_manifest.json")):
        score(manifest, args.asr)
