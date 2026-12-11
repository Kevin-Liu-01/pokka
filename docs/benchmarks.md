# Pokka v5 Benchmarks

All local inference benchmarks were measured on an **Apple M4 Pro (48 GB)** using MLX (`cfg=1.0`, `mimi_chunk_frames=4`, Q4 transformer, FP32 `flow_net`, Q8 Causal Vocos v2, FP16 encoder-only Mimi).

## End-to-End Apple Silicon MLX Speed & Quality

| Model | Bundle Size | Speed (`×RT`) | Warm TTFA | Decode (`ms/f`) | Vocos v2 Q8 (`ms/f`) | EN 4-Prompt UTMOS22 | CS UTMOS22 |
|---|---:|---:|---:|---:|---:|---:|---:|
| **Pokka v5 421M `B=1` (Q4)** | 376.5 MB | **20.2× RT** | **28–42 ms** | 3.30 ms/f | 0.34 ms/f | **4.141** *(peak 4.457)* | **3.101** |
| **Pokka-Mini v5 12L `B=1` (Q4)** | 196.0 MB | **36.8× RT** | **10–14 ms** | 1.76 ms/f | 0.34 ms/f | **3.874** *(peak 4.117)* | **3.074** |

*Note: On M4 Pro, keeping `flow_net` in FP32 (`flow_fp16=False`) is both cleaner and faster than FP16.*

## Causal Vocos v2 vs Vocos v1 Shootout (UTMOS22)

Evaluated on ground-truth Mimi latent round-trips (Kokoro 3-clip studio panel, 40-clip studio validation panel, 48-clip multilingual validation panel) and real TTS predicted latents from Flagship 421M and Mini 12L:

| Vocoder | Kokoro Studio GT (`GT=4.500`) | Studio-40 Val (`GT=3.622`) | Multi-48 Val (`GT=2.770`) | Flagship 421M EN | Flagship 421M CS | Mini 12L EN | Mini 12L CS |
|---|---:|---:|---:|---:|---:|---:|---:|
| Vocos v1 Q8 (`lookahead=0`) | 4.157 | 3.320 | 2.625 | 3.979 | 2.816 | 3.791 | 2.965 |
| Vocos v2 Stage 1 80k Q8 | 4.302 | 3.366 | 2.644 | 3.916 | 2.960 | 3.729 | 2.999 |
| **Vocos v2 Stage 2 10k EMA Q8** *(shipped)* | **4.417** (`+0.260`) | **3.391** | **2.716** | **4.141** (`+0.162`) | **3.101** (`+0.285`) | **3.874** (`+0.083`) | **3.074** (`+0.109`) |
| Vocos v2 Stage 2 20k FP32 | 4.417 | — | — | — | — | — | — |

- On `kokoro_05_studio_human`, Vocos v2 Stage 2 10k Q8 jumped from **`4.002` → `4.516`** (`+0.514` UTMOS22).
- Q8 quantization loss vs FP32: `0.002` UTMOS on Kokoro Studio GT (`4.415` vs `4.417` at 20k).
- Offline vs primed-streaming parity (FP32): `1.22e-05` max absolute error.

## Studio Voice Cast Mean UTMOS22 (Vocos v2 Q8)

Across all 40 bundled studio voice presets (`voices/`):
- **English (11 voices across `en-US`, `en-GB`, `en-AU`, `en-intl`):** mean **`4.111`** (peak **`4.44`** on `en-us-m`)
- **Shared-15 (30 voices across 15 languages):** mean **`3.549`**
- **All 40 presets (25 languages):** mean **`3.526`**
