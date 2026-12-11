"""Export any Pokka v5 checkpoint (Flagship 421M or Mini 12L/8L) into a self-contained MLX bundle.

Bundles into one directory:
  - `model.safetensors`: quantized transformer (q4/q8/fp16) + fp32 flow_net + Q8 Vocos + encoder-only Mimi FP16
  - `config.json`: full architecture, quantization, Vocos, and default generation parameters
  - `tokenizer-v5.json`: 12,160-token unified v5 tokenizer
  - `frontend-pin.json` + `assets/*.json.gz`: unified EN/FR/RU/AR/CJK frontend dictionaries
"""

from __future__ import annotations

import argparse
import time
from pathlib import Path

import numpy as np

from pokka.mlx_mini import (
    load_mini_from_torch_safetensors,
    load_mini_mlx_package,
    save_mini_mlx_package,
)
from pokka.constants import (
    V5_ASSETS_DIR,
    V5_FRONTEND_PIN_PATH,
    V5_TOKENIZER_PATH,
)


def main():
    p = argparse.ArgumentParser(description="Export self-contained Pokka v5 MLX + Vocos v2 Q8 bundle")
    src_group = p.add_mutually_exclusive_group(required=True)
    src_group.add_argument("--checkpoint", help="PyTorch v5 model.safetensors")
    src_group.add_argument(
        "--from-mlx-bundle",
        help="Existing MLX bundle directory (preserves exact Q4/Mimi/flow weights while upgrading Vocos & voices)",
    )
    p.add_argument("--out-dir", required=True, help="Output bundle directory")
    p.add_argument(
        "--vocos",
        default="outputs/pokka-v5-vocoder-v2/vocos-v2-best.safetensors",
        help="Causal Vocos checkpoint path",
    )
    p.add_argument("--mode", choices=["fp32", "fp16", "q8", "q6", "q4"], default="q4")
    p.add_argument("--vocos-mode", choices=["fp32", "fp16", "q8"], default="q8")
    p.add_argument("--mimi-fp16", action=argparse.BooleanOptionalAction, default=True)
    p.add_argument("--flow-fp16", action=argparse.BooleanOptionalAction, default=False)
    p.add_argument("--drop-mimi-decoder", action=argparse.BooleanOptionalAction, default=True)
    p.add_argument("--default-cfg", type=float, default=1.0)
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
    p.add_argument("--benchmark", action="store_true", help="Reload bundle and benchmark speed on Apple Silicon")
    args = p.parse_args()

    if args.from_mlx_bundle:
        model = load_mini_mlx_package(args.from_mlx_bundle)
    else:
        model = load_mini_from_torch_safetensors(
            args.checkpoint,
            mode=args.mode,
            mimi_fp16=args.mimi_fp16,
            flow_fp16=args.flow_fp16,
            drop_mimi_decoder=args.drop_mimi_decoder,
        )

    voices_filter = None
    if args.voices_dir and args.voices_scope == "shared15":
        import json

        reg = json.loads((Path(args.voices_dir) / "voices.json").read_text())
        voices_filter = reg["shared_15_presets"]

    out = save_mini_mlx_package(
        model,
        args.out_dir,
        mode=args.mode,
        mimi_fp16=args.mimi_fp16,
        flow_fp16=args.flow_fp16,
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

    reloaded = load_mini_mlx_package(out)
    assert reloaded.vocos is not None
    assert reloaded.mimi_encoder_only == args.drop_mimi_decoder
    bundled_voices = reloaded.list_voices()
    print(
        f"RELOAD_VERIFIED arch={reloaded.arch} vocos_lookahead={getattr(reloaded.vocos, 'lookahead_frames', 0)} "
        f"voices={len(bundled_voices)}",
        flush=True,
    )

    if args.benchmark:
        from pokka.frontend import PokkaV5Frontend

        fe = PokkaV5Frontend(
            tokenizer_path=out / "tokenizer-v5.json",
            assets_dir=out / "assets",
            pin_path=out / "frontend-pin.json",
        )
        toks = fe.encode(
            "en",
            "In Worcestershire, the ophthalmologist paid $1,482.50 for quinoa and hors d'oeuvres.",
            variety="en-US",
        )
        if bundled_voices:
            v_lat = reloaded.load_voice("en", variety="en-US")
        else:
            rng = np.random.default_rng(42)
            v_lat = reloaded.encode_voice(rng.standard_normal(24000 * 3).astype(np.float32) * 0.1)
        reloaded.generate(toks, v_lat, cfg_coef=args.default_cfg, max_steps=16, eos_threshold=100.0, mimi_chunk_frames=4)
        t0 = time.perf_counter()
        wav, info = reloaded.generate(
            toks, v_lat, cfg_coef=args.default_cfg, max_steps=100, eos_threshold=100.0, mimi_chunk_frames=4
        )
        dt = time.perf_counter() - t0
        prof = info["profile"]
        print(
            f"BENCHMARK cfg={args.default_cfg} c=4: {(len(wav)/24000)/dt:.1f}x RT | "
            f"TTFA={prof['ttfa_ms']:.1f}ms | decode={prof['decode_flow_ms_per_step']:.2f}ms/f | "
            f"vocos={prof['mimi_ms_per_step']:.2f}ms/f",
            flush=True,
        )


if __name__ == "__main__":
    main()
