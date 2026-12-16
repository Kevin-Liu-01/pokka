"""Export any Pokka checkpoint (Flagship 421M or Mini 12L/8L) into a self-contained bundle.

Bundles into one directory (zero MLX dependency; pure NumPy/PyTorch export):
  - `model.safetensors`: quantized transformer (q4/q6/q8/fp16/fp32) + pre-fused Q8_64 flow_net (or fp32/fp16) + Q8 Vocos + encoder-only Mimi FP16
  - `config.json`: full architecture, quantization, Vocos, and default generation parameters
  - `tokenizer-v5.json`: 12,160-token unified v5 tokenizer
  - `frontend-pin.json` + `assets/*.json.gz`: unified EN/FR/RU/AR/CJK frontend dictionaries
"""

from __future__ import annotations

import argparse
import json
import time
from pathlib import Path

import numpy as np

from pokka.constants import (
    V5_ASSETS_DIR,
    V5_FRONTEND_PIN_PATH,
    V5_TOKENIZER_PATH,
)
from pokka.inference.export import export_bundle


def main(argv: list[str] | None = None) -> None:
    p = argparse.ArgumentParser(description="Export self-contained Pokka + Vocos Q8 bundle")
    src_group = p.add_mutually_exclusive_group(required=True)
    src_group.add_argument("--checkpoint", help="PyTorch Pokka model.safetensors")
    src_group.add_argument(
        "--from-bundle",
        "--from-mlx-bundle",
        dest="from_bundle",
        help="Existing bundle directory (preserves exact transformer/Mimi/flow weights while updating Vocos & voices)",
    )
    p.add_argument("--out-dir", required=True, help="Output bundle directory")
    p.add_argument(
        "--vocos",
        default="outputs/pokka-v5-vocoder-v2/vocos-v2-best.safetensors",
        help="Causal/Lookahead Vocos checkpoint path",
    )
    p.add_argument("--mode", choices=["fp32", "fp16", "q8", "q6", "q4"], default="q4")
    p.add_argument("--vocos-mode", choices=["fp32", "fp16", "q8"], default="q8")
    p.add_argument("--mimi-fp16", action=argparse.BooleanOptionalAction, default=True)
    p.add_argument("--flow-fp16", action=argparse.BooleanOptionalAction, default=False)
    p.add_argument(
        "--flow-mode",
        choices=["auto", "q8", "fp32", "fp16"],
        default="auto",
        help="FlowNet weight format ('auto' uses pre-fused Q8_64 for q4/q6/q8 bundles and preserves source on --from-bundle)",
    )
    p.add_argument("--drop-mimi-decoder", action=argparse.BooleanOptionalAction, default=True)
    p.add_argument("--default-cfg", type=float, default=1.0)
    p.add_argument(
        "--model-config",
        default=None,
        help="Optional YAML model config to read architecture flags (default rotary_dim_fraction=1.0)",
    )
    p.add_argument(
        "--rotary-dim-fraction",
        type=float,
        default=None,
        help="Optional RoPE fraction override (default: inferred from --model-config or 0.5 for 4-norm checkpoints)",
    )
    p.add_argument(
        "--voices-dir",
        default=None,
        help="Optional directory containing voices.json, ATTRIBUTION.md, and presets/*.safetensors",
    )
    p.add_argument(
        "--voices-scope",
        choices=["all", "shared15"],
        default="all",
        help="Which voices from voices.json to include ('all' for 25-lang Flagship, 'shared15' for Mini 12L)",
    )
    p.add_argument("--version", default="pokka-v5")
    p.add_argument(
        "--verify-backend",
        choices=["auto", "metal", "wgpu", "cpu"],
        default="cpu",
        help="Rust backend for reload verification (default: cpu)",
    )
    p.add_argument("--benchmark", action="store_true", help="Reload bundle and benchmark speed")
    args = p.parse_args(argv)

    voices_filter = None
    if args.voices_dir and args.voices_scope == "shared15":
        reg = json.loads((Path(args.voices_dir) / "voices.json").read_text())
        voices_filter = reg["shared_15_presets"]

    out = export_bundle(
        args.out_dir,
        checkpoint=args.checkpoint,
        from_bundle=args.from_bundle,
        mode=args.mode,
        mimi_fp16=args.mimi_fp16,
        flow_fp16=args.flow_fp16,
        flow_mode=None if args.flow_mode == "auto" else args.flow_mode,
        rotary_dim_fraction=args.rotary_dim_fraction,
        model_config=args.model_config,
        tokenizer_path=V5_TOKENIZER_PATH,
        default_cfg=args.default_cfg,
        vocos_path=args.vocos,
        vocos_mode=args.vocos_mode,
        drop_mimi_decoder=args.drop_mimi_decoder,
        frontend_pin_path=V5_FRONTEND_PIN_PATH,
        frontend_assets_dir=V5_ASSETS_DIR,
        voices_dir=args.voices_dir,
        voices_filter=voices_filter,
        version=args.version,
    )

    weights_mb = (out / "model.safetensors").stat().st_size / 1e6
    total_mb = sum(f.stat().st_size for f in out.rglob("*") if f.is_file()) / 1e6
    print(f"EXPORTED {out}: model.safetensors={weights_mb:.2f} MB, total={total_mb:.2f} MB", flush=True)

    from pokka.inference.tts import PokkaTTS

    verify_backend = "auto" if args.benchmark else args.verify_backend
    tts = PokkaTTS.from_pretrained(out, backend=verify_backend)
    cfg = json.loads((out / "config.json").read_text())
    bundled_voices = tts.list_voices()
    lookahead = (cfg.get("vocos") or {}).get("config", {}).get("lookahead_frames", 0)
    print(
        f"RELOAD_VERIFIED backend={tts.backend} arch={cfg['arch']} vocos_lookahead={lookahead} "
        f"voices={len(bundled_voices)}",
        flush=True,
    )

    if args.benchmark:
        toks = tts.frontend.encode(
            "en",
            "In Worcestershire, the ophthalmologist paid $1,482.50 for quinoa and hors d'oeuvres.",
            variety="en-US",
        )
        if bundled_voices:
            v_lat = tts.load_voice("en", variety="en-US")
        else:
            rng = np.random.default_rng(42)
            v_lat = tts.encode_voice(rng.standard_normal(24000 * 3).astype(np.float32) * 0.1)
        tts.model.generate(toks, v_lat, max_steps=16, eos_threshold=100.0, mimi_chunk_frames=4)
        t0 = time.perf_counter()
        wav, info = tts.model.generate(
            toks, v_lat, max_steps=100, eos_threshold=100.0, mimi_chunk_frames=4
        )
        dt = time.perf_counter() - t0
        prof = info["profile"]
        print(
            f"BENCHMARK backend={tts.backend} c=4: {(len(wav)/24000)/dt:.1f}x RT | "
            f"TTFA={prof['ttfa_ms']:.1f}ms | decode={prof['decode_ms_per_step']:.2f}ms/f | "
            f"vocos={prof['vocos_ms_per_step']:.2f}ms/f",
            flush=True,
        )


if __name__ == "__main__":
    main()
