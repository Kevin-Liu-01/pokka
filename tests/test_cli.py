"""Unit tests for the `pokka` CLI."""

from __future__ import annotations

from pathlib import Path

import numpy as np
import soundfile as sf

from pokka import cli


def test_cli_build_parser_defaults() -> None:
    parser = cli.build_parser()
    args = parser.parse_args(["Hello world", "--mini", "-o", "hi.wav"])
    assert args.text == "Hello world"
    assert args.mini is True
    assert args.output == "hi.wav"
    assert args.backend == "auto"
    assert args.temp == 0.25
    # `generate` detects the language for "auto" but rejects None.
    assert args.lang == "auto"


def test_cli_generates_wav_and_lists_voices(monkeypatch, tmp_path: Path, capsys) -> None:
    calls: list[dict] = []

    class _FakeTTS:
        SAMPLE_RATE = 24000
        backend = "cpu"

        @classmethod
        def from_pretrained(cls, model, *, variant, backend):
            calls.append({"model": model, "variant": variant, "backend": backend})
            return cls()

        def list_voices(self):
            return ["en-us-f", "en-gb-m"]

        def voice_info(self, vid):
            return {"en-us-f": {"lang": "en", "variety": "en-US", "name": "US Female"}}.get(vid)

        def encode_voice(self, path, max_seconds=5.0):
            calls.append({"encode_voice": str(path), "max_seconds": max_seconds})
            return np.zeros((10, 32), dtype=np.float32)

        def generate(self, text, **kwargs):
            calls.append({"text": text, **kwargs})
            return np.zeros(2400, dtype=np.float32), {"steps": 2}

    monkeypatch.setattr(cli, "PokkaTTS", _FakeTTS)

    assert cli.main(["--list-voices", "--mini"]) == 0
    out = capsys.readouterr().out
    assert "en-us-f" in out and "en-gb-m" in out
    assert calls[0]["variant"] == "mini"

    ref_wav = tmp_path / "ref.wav"
    sf.write(str(ref_wav), np.zeros(2400, dtype=np.float32), 24000)
    out_wav = tmp_path / "out.wav"
    assert cli.main(["Hello Pokka", "--voice", str(ref_wav), "-o", str(out_wav)]) == 0
    assert out_wav.is_file()
    data, sr = sf.read(str(out_wav))
    assert sr == 24000 and len(data) == 2400
    assert any("encode_voice" in c for c in calls)
    assert calls[-1]["lang"] == "auto"
