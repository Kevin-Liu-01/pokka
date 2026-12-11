"""Stage 2B CFG sweep generator (`cfg in {1.5, 1.8, 2.0, 2.2}`) for Pokka v5-anneal.

Generates matched audio grids across validation prompts (25 languages + EN/FR/RU/AR stress probes)
using a v5 checkpoint + `vocos-v5-best.safetensors` (MLX on Apple Silicon or PyTorch on CUDA),
writing WAVs and a `manifest.json` ready for WER/CER, UTMOS22, and WavLM SpkCos scoring.
"""

from __future__ import annotations

import argparse
import json
import time
from pathlib import Path

import numpy as np
import soundfile as sf

from pokka.constants import (
    V5_ASSETS_DIR,
    V5_FRONTEND_PIN_PATH,
    V5_TOKENIZER_PATH,
)
from pokka.frontend import PokkaV5Frontend
from pokka.train_lib.samples import PROMPTS

DEFAULT_CFGS = (1.5, 1.8, 2.0, 2.2)

STRESS_PROBES: list[tuple[str, str, str | None, str]] = [
    (
        "en_hard_traps",
        "en",
        "en-US",
        "In Worcestershire, the ophthalmologist paid $1,482.50 for quinoa, hors d'oeuvres, and 37.5% interest by Q3.",
    ),
    (
        "en_heteronyms",
        "en",
        "en-US",
        "I read the book yesterday, and today I will read the lead article about lead pipes in the wind.",
    ),
    (
        "en_gb_variety",
        "en",
        "en-GB",
        "On the 19th of October, the temperature dropped to -5°C near the Thames.",
    ),
    (
        "fr_hard",
        "fr",
        None,
        "A-t-il vraiment payé 30 000 € à 10h15 chez Monsieur Dupont?",
    ),
    (
        "ru_stress",
        "ru",
        None,
        "На столе стоял замок, а на горе возвышался старинный замок.",
    ),
    (
        "ar_msa",
        "ar",
        "ar-MSA",
        "فَتَحْتُ النَّافِذَةَ فِي الصَّبَاحِ وَسَمِعْتُ صَوْتَ الْعَصَافِيرِ.",
    ),
]


def main():
    p = argparse.ArgumentParser(description="Sweep CFG values on Pokka v5-anneal via MLX + Vocos")
    p.add_argument("--checkpoint", required=True, help="v5-anneal model.safetensors")
    p.add_argument(
        "--vocos",
        default="outputs/pokka-v5-vocoder/vocos-v5-best.safetensors",
        help="Causal Vocos checkpoint path",
    )
    p.add_argument("--voice-wav", required=True, help="Reference 24kHz speaker WAV")
    p.add_argument("--out-dir", required=True)
    p.add_argument("--cfgs", type=float, nargs="+", default=list(DEFAULT_CFGS))
    p.add_argument("--mode", choices=["fp32", "fp16", "q8", "q4"], default="q4")
    p.add_argument("--langs", nargs="+", default=list(PROMPTS.keys()))
    p.add_argument("--temp", type=float, default=0.3)
    p.add_argument("--eos-threshold", type=float, default=-4.0)
    p.add_argument("--seed", type=int, default=470)
    args = p.parse_args()

    from pokka.mlx_mini import load_mini_from_torch_safetensors

    out_dir = Path(args.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)

    fe = PokkaV5Frontend(
        tokenizer_path=V5_TOKENIZER_PATH,
        assets_dir=V5_ASSETS_DIR,
        pin_path=V5_FRONTEND_PIN_PATH,
    )
    model = load_mini_from_torch_safetensors(
        args.checkpoint,
        mode=args.mode,
        mimi_fp16=True,
        flow_fp16=False,
        drop_mimi_decoder=True,
    )
    model.attach_vocos(args.vocos, q8=True)

    ref_wav, sr = sf.read(args.voice_wav, dtype="float32")
    if ref_wav.ndim > 1:
        ref_wav = ref_wav.mean(axis=-1)
    if sr != 24000:
        raise ValueError(f"Expected 24000 Hz reference audio, got {sr} Hz")
    voice_lat = model.encode_voice(ref_wav, max_seconds=5.0)

    items: list[tuple[str, str, str | None, str]] = [
        (f"lang_{lang}", lang, None, PROMPTS[lang]) for lang in args.langs if lang in PROMPTS
    ] + list(STRESS_PROBES)

    manifest = {
        "checkpoint": str(args.checkpoint),
        "vocos": str(args.vocos),
        "mode": args.mode,
        "cfgs": args.cfgs,
        "entries": [],
    }

    for cfg_val in args.cfgs:
        cfg_dir = out_dir / f"cfg_{cfg_val:.2f}"
        cfg_dir.mkdir(parents=True, exist_ok=True)
        for item_id, lang, variety, text in items:
            tok_ids = fe.encode(lang, text, variety=variety)
            t0 = time.perf_counter()
            wav, info = model.generate(
                tok_ids,
                voice_lat,
                cfg_coef=cfg_val,
                temp=args.temp,
                eos_threshold=args.eos_threshold,
                mimi_chunk_frames=4,
                seed=args.seed,
            )
            dt = time.perf_counter() - t0
            wav_path = cfg_dir / f"{item_id}.wav"
            sf.write(str(wav_path), wav, 24000)
            entry = {
                "cfg": cfg_val,
                "id": item_id,
                "language": lang,
                "variety": variety,
                "text": text,
                "wav": str(wav_path),
                "seconds": round(info["seconds"], 3),
                "frames": int(info["frames"]),
                "hit_cap": bool(info["hit_cap"]),
                "elapsed_s": round(dt, 3),
            }
            manifest["entries"].append(entry)
            print(
                f"cfg={cfg_val:.2f} {item_id:16s} {info['seconds']:.2f}s "
                f"({info['frames']}f, cap={info['hit_cap']}) in {dt*1000:.0f}ms",
                flush=True,
            )

    (out_dir / "manifest.json").write_text(json.dumps(manifest, indent=2, ensure_ascii=False))
    print(f"SWEEP_DONE -> {out_dir / 'manifest.json'}", flush=True)


if __name__ == "__main__":
    main()
