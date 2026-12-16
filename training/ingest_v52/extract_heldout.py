"""Extract all held-out evaluation prompts and voice preset fingerprints/IDs locally."""

from __future__ import annotations

import json
import re
import sys
from pathlib import Path
from typing import Any

import numpy as np
import soundfile as sf

_HERE = Path(__file__).resolve().parent
if str(_HERE) not in sys.path:
    sys.path.insert(0, str(_HERE))

from common import (  # noqa: E402
    HELDOUT_LIBRI_SPEAKERS,
    HELDOUT_VCTK_SPEAKERS,
    audio_fingerprint,
    exact_text_key,
    frame_log_rms_envelope,
    normalize_text,
    sha256_hex,
)

EVAL_DIRS = [
    Path("outputs/reliability-v1"),
    Path("outputs/flagship-v51-eval"),
    Path("outputs/mini-v51-eval"),
    Path("outputs/mini-v52-eval"),
    Path("outputs/flagship-v51-100k-b1-eval"),
    Path("outputs/v5-release-benchmarks"),
    Path("outputs/v5-benchmark"),
]

VOICE_WAV_DIRS = [
    Path("outputs/pokka-v5-voices/previews"),
    Path("outputs/voice-presets-studio/refs"),
    Path("outputs/voice-presets-25/refs"),
]

PROMPT_KEYS = ("prompt", "ref_text", "text", "sentence", "transcript")


def _walk_extract_prompts(obj: Any, source_tag: str, out: dict[str, set[str]]) -> None:
    if isinstance(obj, dict):
        lang = obj.get("language") or obj.get("lang")
        lang_s = lang if isinstance(lang, str) and len(lang) <= 8 else None
        for k in PROMPT_KEYS:
            v = obj.get(k)
            if isinstance(v, str) and len(v.strip()) >= 3:
                out.setdefault(v.strip(), set()).add(f"{source_tag}:{lang_s or '*'}")
        for k, v in obj.items():
            if k not in PROMPT_KEYS and isinstance(v, (dict, list)):
                _walk_extract_prompts(v, source_tag, out)
    elif isinstance(obj, list):
        for item in obj:
            if isinstance(item, (dict, list)):
                _walk_extract_prompts(item, source_tag, out)


def extract_heldout(out_dir: Path) -> dict[str, Any]:
    out_dir.mkdir(parents=True, exist_ok=True)
    raw_prompts: dict[str, set[str]] = {}

    for d in EVAL_DIRS:
        if not d.exists():
            continue
        for p in sorted(d.rglob("*.json")):
            # Skip huge ASR outputs / bundle configs / tokenizer files
            if p.name in (
                "tokenizer-v5.json",
                "frontend-pin.json",
                "config.json",
                "acoustics.json",
                "timing.json",
            ):
                continue
            if p.stat().st_size > 10_000_000:
                continue
            try:
                data = json.loads(p.read_text(encoding="utf-8"))
            except Exception:
                continue
            _walk_extract_prompts(data, d.name, raw_prompts)

    exact_hashes: set[str] = set()
    norm_hashes: set[str] = set()
    # Also compute language-specific normalized hashes (e.g. uk/fa/ar) for every prompt
    for txt in raw_prompts:
        ek = exact_text_key(txt)
        if ek:
            exact_hashes.add(sha256_hex(ek))
        for lang in (None, "uk", "fa"):
            nk = normalize_text(txt, lang=lang)
            if nk and len(nk) >= 4:
                norm_hashes.add(sha256_hex(nk))

    # Extract voice preset audio filenames & speaker IDs from voices.json + voice-attribution.md
    heldout_filenames: set[str] = set()
    heldout_fleurs_ids: set[str] = set()
    heldout_vctk_speakers: set[str] = set(HELDOUT_VCTK_SPEAKERS)
    heldout_libri_speakers: set[str] = set(HELDOUT_LIBRI_SPEAKERS)

    voices_json = Path("outputs/pokka-v5-voices/voices.json")
    if voices_json.exists():
        vj = json.loads(voices_json.read_text(encoding="utf-8"))
        for v in vj.get("voices", []):
            src = v.get("source", "")
            for m in re.findall(r"[\w\-]+\.(?:wav|flac|mp3)", src):
                heldout_filenames.add(m)
            for m in re.findall(r"\bp(\d{3})\b", src):
                heldout_vctk_speakers.add(f"p{m}")
            for m in re.findall(r"(\d{10,22}\.wav)", src):
                heldout_fleurs_ids.add(m)

    # Compute acoustic fingerprints + 50Hz envelopes of ALL voice preset reference WAVs!
    fp_names: list[str] = []
    fp_durs: list[float] = []
    fp_vecs: list[list[float]] = []
    fp_hashes: list[str] = []
    fp_langs: list[str] = []
    ref_envelopes: dict[str, np.ndarray] = {}

    seen_wavs: set[str] = set()
    for wdir in VOICE_WAV_DIRS:
        if not wdir.exists():
            continue
        for wav_path in sorted(wdir.glob("*_ref.wav")):
            key = f"{wdir.parent.name}/{wav_path.name}"
            if key in seen_wavs:
                continue
            seen_wavs.add(key)
            try:
                samples, sr = sf.read(wav_path, dtype="float32")
            except Exception:
                continue
            fp = audio_fingerprint(samples, sr)
            if not fp["valid"]:
                continue
            stem = wav_path.stem.replace("_ref", "")
            lang_guess = stem.split("-")[0].split("_")[0]
            fp_names.append(key)
            fp_durs.append(fp["duration_s"])
            fp_vecs.append(fp["env_vec"])
            fp_hashes.append(fp["fp_hash"])
            fp_langs.append(lang_guess)
            env_key = f"env_{len(fp_names) - 1}"
            ref_envelopes[env_key] = frame_log_rms_envelope(samples, sr, hop_ms=20)

    blocklist = {
        "n_unique_raw_prompts": len(raw_prompts),
        "n_exact_hashes": len(exact_hashes),
        "n_norm_hashes": len(norm_hashes),
        "exact_hashes": sorted(exact_hashes),
        "norm_hashes": sorted(norm_hashes),
        "heldout_vctk_speakers": sorted(heldout_vctk_speakers),
        "heldout_libri_speakers": sorted(heldout_libri_speakers),
        "heldout_filenames": sorted(heldout_filenames),
        "heldout_fleurs_wavs": sorted(heldout_fleurs_ids),
        "voice_ref_count": len(fp_names),
        "voice_ref_names": fp_names,
        "voice_ref_langs": fp_langs,
        "voice_ref_durs": fp_durs,
        "voice_ref_fp_hashes": fp_hashes,
        "eval_dirs_scanned": [str(d) for d in EVAL_DIRS if d.exists()],
    }

    (out_dir / "heldout_blocklist.json").write_text(
        json.dumps(blocklist, indent=2), encoding="utf-8"
    )
    np.savez_compressed(
        out_dir / "heldout_voice_fps.npz",
        names=np.array(fp_names),
        langs=np.array(fp_langs),
        durs=np.array(fp_durs, dtype=np.float32),
        vecs=np.array(fp_vecs, dtype=np.float32),
        fp_hashes=np.array(fp_hashes),
        **ref_envelopes,
    )
    return blocklist


if __name__ == "__main__":
    bl = extract_heldout(Path("outputs/dataset-ingest-v52"))
    print(
        f"Extracted {bl['n_unique_raw_prompts']} unique held-out prompts "
        f"({bl['n_exact_hashes']} exact hashes, {bl['n_norm_hashes']} norm hashes), "
        f"{bl['voice_ref_count']} voice ref fingerprints, "
        f"{len(bl['heldout_vctk_speakers'])} VCTK speakers, "
        f"{len(bl['heldout_libri_speakers'])} Libri speakers, "
        f"{len(bl['heldout_filenames'])} filenames."
    )
