"""Fetch reviewed upstream source without installing or running it."""

import json
import subprocess
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]


def main():
    pin = json.loads((ROOT / "upstream.json").read_text())
    destination = ROOT / "external" / "pocket-tts"
    if destination.exists():
        raise SystemExit(f"Refusing to modify existing checkout: {destination}")
    destination.parent.mkdir(parents=True, exist_ok=True)
    subprocess.run(["git", "init", str(destination)], check=True)
    subprocess.run(
        ["git", "-C", str(destination), "remote", "add", "origin", pin["repository"]],
        check=True,
    )
    subprocess.run(
        [
            "git",
            "-C",
            str(destination),
            "fetch",
            "--depth",
            "1",
            "origin",
            pin["commit"],
        ],
        check=True,
    )
    subprocess.run(
        ["git", "-C", str(destination), "checkout", "--detach", pin["commit"]],
        check=True,
    )
    print(f"Reference source ready: {destination}")


if __name__ == "__main__":
    main()
