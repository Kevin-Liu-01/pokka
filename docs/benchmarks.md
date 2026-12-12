# Pokka 1.0 Benchmarks

All release benchmarks were measured locally on an **Apple M4 Pro (48 GB)** at repository commit `25853a2` (with per-sentence chunking and zero-latency chunk-edge silence trimming enabled). Canonical machine-readable metrics live in `outputs/v5-release-benchmarks/benchmarks-release.json`.

- **MLX Inference Settings:** Q4 transformer, FP32 `flow_net` (`flow_fp16=False` is both cleaner and faster than FP16 on M4 Pro), Q8 **Pokka Vocos** (`0.34 ms/f`, `lookahead=2`), FP16 encoder-only Mimi, `mimi_chunk_frames=4`, `temp=0.25`.
- **Scoring Stack:** `mlx-community/whisper-large-v3-turbo` (WER for space-delimited languages; CER for `ar, hi, ja, ko, th, vi, yue, zh` with `opencc` Traditional→Simplified normalization for `zh`/`yue`), **UTMOS22 strong** (`tarepan/SpeechMOS:v1.2.0`), and **`microsoft/wavlm-base-plus-sv`** cosine similarity for zero-shot speaker preservation.

---

## 1. Pokka 1.0 vs. Kokoro-82M Head-to-Head

### Capabilities & Latency Matrix (Apple M4 Pro)

| Capability / Metric | Pokka (421M) | Pokka Mini (91M) | Kokoro-82M (MLX BF16) |
|---|---:|---:|---:|
| **Disk Size (MLX / Web Slim)** | 376.5 MB | **196.0 MB** *(103.1 MB slim)* | 169.0 MB |
| **Languages** | **25** *(en-US/GB/AU, 5 AR, pt-BR/PT)* | **15** *(Shared-15)* | 8 *(requires GPL `espeak-ng` for 5)* |
| **Zero-Shot Voice Cloning** | **Yes** *(5s clip + optional DeepFilterNet denoise)* | **Yes** *(5s clip + optional denoise)* | No *(54 fixed voices only)* |
| **Built-In Studio Voices** | **40** *(CC0 / CC-BY / Apache-2.0)* | **30** *(CC0 / CC-BY / Apache-2.0)* | 54 |
| **True Streaming Audio** | **Yes** *(frame-by-frame Pokka Vocos)* | **Yes** *(frame-by-frame Pokka Vocos)* | No *(per-utterance synthesis)* |
| **Warm TTFA (`10w` / `32w` / `3-sent`)** | **45.0 / 66.6 / 50.7 ms** | **17.1 / 22.1 / 19.5 ms** | 115.6 / 388.9 / 532.8 ms |
| **5-Prompt Median TTFA / Speed** | **51.2 ms** / **21.6× RT** | **19.0 ms** / **43.8× RT** | 222.9 ms / 32.5× RT |
| **Pure-Rust CPU (`pokka-rs`)** | **3.13× RT** | **10.48× RT** | N/A *(Python/ONNX)* |
| **In-Browser WASM SIMD128** | — | **2.47× RT** *(+ WebGPU)* | Supported (ONNX/WASM) |
| **License (Weights + Frontend)** | **Apache-2.0** *(zero GPL)* | **Apache-2.0** *(zero GPL)* | Apache-2.0 *(GPL `espeak-ng` non-EN)* |

### English Studio-Preset Quality Shootout (`N=50` sentences)

Evaluated on 50 diverse English sentences (`15` narration, `15` conversational, `15` technical/news, `5` real-world normalization with currencies, percentages, dates, and tricky pronunciations). Pokka models use 5 curated studio voices (`en-us-m`, `en-us-f2`, `en-gb-m`, `en-gb-f`, `en-gb-m2`); Kokoro-82M uses its 4 flagship voices (`af_heart`, `am_michael`, `bm_george`, `bf_emma`).

| Model | All 50 WER | Clean Prose 45 WER | Narration 15 WER | All 50 UTMOS22 | UTMOS Median / p90 | Peak Voice UTMOS | End-to-End Speed (50 clips) |
|---|---:|---:|---:|---:|---:|---:|---:|
| **Pokka (Q4)** | 1.44% | **0.54%** | **0.00%** | **4.236** `(±0.165)` | 4.260 / 4.426 | **4.361** (`en-us-m`, `0.00%` WER) | **21.6× RT** *(13.6s)* |
| **Pokka Mini (Q4)** | 1.32% | **0.40%** | **0.00%** | 3.877 `(±0.240)` | 3.812 / 4.192 | 3.968 (`en-gb-m2`) | **44.6× RT** *(6.8s)* |
| **Kokoro-82M (MLX BF16)** | **0.84%** | 0.67% | **0.00%** | **4.398** `(±0.092)` | 4.384 / 4.529 | **4.525** (`af_heart`) | 18.7× RT *(19.4s)* |

*Notes:*
- On the 45 clean prose sentences (`744` words), **Pokka Mini (`0.40%` WER)** and **Pokka (`0.54%` WER)** both edge out Kokoro (`0.67%` WER). On Pokka, 2 of the 4 diffs were Whisper transcribing British voices in UK spelling (`neighbourhood`, `centre`).
- Both Pokka models and Kokoro achieved **0 edits** on tricky pronunciation stress-tests (`Worcestershire`, `ophthalmologist`, `$1,482.50`, `quinoa hors d'oeuvres`, `37.5%`, `Q3`).

### Overlapping 8-Language MiniMax Shootout (`N=50/lang`, 400 clips each)

Pokka and Pokka Mini run **zero-shot voice cloning** from the official MiniMax native reference clips; Kokoro-82M uses its built-in gender-matched voices (no cloning).

| Language | Metric | Pokka | Pokka Mini | Kokoro-82M | GT Ref UTMOS |
|---|---|---:|---:|---:|---:|
| **English (`en`)** | WER | **0.80%** *(UTMOS 4.197)* | **0.46%** *(UTMOS 3.762)* | 1.03% *(UTMOS 4.514)* | 3.518 |
| **Spanish (`es`)** | WER | **1.65%** *(UTMOS 3.002)* | **1.65%** *(UTMOS 2.816)* | 1.77% *(UTMOS 3.702)* | 3.098 |
| **Portuguese (`pt`)** | WER | 2.80% *(UTMOS 3.248)* | **1.90%** *(UTMOS 2.963)* | 2.24% *(UTMOS 3.720)* | 2.558 |
| **Italian (`it`)** | WER | 2.03% *(UTMOS 2.675)* | 2.10% *(UTMOS 2.704)* | **1.22%** *(UTMOS 4.005)* | 2.247 |
| **French (`fr`)** | WER | 5.61% *(UTMOS 2.750)* | 5.94% *(UTMOS 2.955)* | **3.81%** *(UTMOS 3.669)* | 2.198 |
| **Mandarin (`zh`)** | CER | 5.67% *(UTMOS 2.878)* | 1.94% *(UTMOS 2.917)* | **1.49%** *(UTMOS 3.930)* | 2.709 |
| **Hindi (`hi`)** | CER | 5.53% *(UTMOS 3.128)* | 3.99% *(UTMOS 3.151)* | **3.52%** *(UTMOS 4.297)* | 3.171 |
| **Japanese (`ja`)** | CER | 9.37% *(UTMOS 3.015)* | 14.19% *(UTMOS 2.657)* | **5.84%** *(UTMOS 3.782)* | 2.937 |
| **8-Lang Macro Avg** | — | **4.18%** *(UTMOS 3.112)* | **4.02%** *(UTMOS 2.991)* | **2.61%** *(UTMOS 3.952)* | **2.805** |

*Why does UTMOS22 differ on non-English MiniMax?* UTMOS22 is trained solely on English MOS datasets, so it scores authentic native non-English human reference clips at `2.20–3.17` (`2.805` mean). Pokka preserves each native speaker's voice while actually **exceeding human reference UTMOS22 (`3.112` vs. `2.805`)**, whereas Kokoro emits fixed voices with stronger English acoustic priors.

---

## 2. Apple M4 Pro & Cross-Backend Speed Shootout

### Streaming Latency (`TTFA`) & Throughput Across Prompt Lengths (`commit 25853a2`)

| Engine / Model | Disk Size | `short_10w` TTFA / Speed | `long_32w` TTFA / Speed | `para_3sent` TTFA / Speed | 5-Prompt Median TTFA / Speed |
|---|---:|---:|---:|---:|---:|
| **Pokka Mini (MLX Q4, stream c=4)** | 196.0 MB | **17.1 ms** / **37.4× RT** | **22.1 ms** / **45.3× RT** | **19.5 ms** / **43.0× RT** | **19.0 ms** / **43.8× RT** |
| **Pokka Mini (MLX Q4, offline)** | 196.0 MB | — / **38.7× RT** | — / **47.2× RT** | — / **44.4× RT** | — |
| **Pokka (MLX Q4, stream c=4)** | 376.5 MB | **45.0 ms** / **17.9× RT** | **66.6 ms** / **22.7× RT** | **50.7 ms** / **21.8× RT** | **51.2 ms** / **21.6× RT** |
| **Pokka (MLX Q4, offline)** | 376.5 MB | — / **18.2× RT** | — / **23.4× RT** | — / **22.5× RT** | — |
| **Kokoro-82M (MLX BF16)** | 169.0 MB | 115.6 ms / 30.6× RT | 388.9 ms / 32.9× RT | 532.8 ms / 33.8× RT | 222.9 ms / 32.5× RT |
| **Pokka Mini (`pokka-rs` CPU Q4+Q8)** | 103.1 MB | — / **9.20× RT** | — / **10.75× RT** | — / **10.37× RT** | — / **10.48× RT** |
| **Pokka (`pokka-rs` CPU Q4+Q8)** | 376.5 MB | — / **3.00× RT** | — / **3.56× RT** | — / **3.44× RT** | — / **3.13× RT** |
| **Pokka Mini (`pokka-wasm` SIMD128)** | 103.1 MB | 512.2 ms / **2.34× RT** | 1246.7 ms / **2.49× RT** | 1617.0 ms / **2.47× RT** | — |

### M4 Pro Comparison vs. Open-Source TTS Baselines

| Model | Backend | Disk Size | Median Speed (`×RT`) | Median TTFA | Streaming | Voice Cloning |
|---|---|---:|---:|---:|:---:|:---:|
| **Pokka Mini (Q4)** | MLX (Q4 + Pokka Vocos Q8) | 196.0 MB | **43.8× RT** | **19.0 ms** | Yes | Yes |
| **Kokoro-82M** | MLX (BF16) | 169.0 MB | 32.5× RT | 222.9 ms | No | No |
| **Pokka (Q4)** | MLX (Q4 + Pokka Vocos Q8) | 376.5 MB | **21.6× RT** | **51.2 ms** | Yes | Yes |
| **Kyutai Pocket-TTS (100M)** | PyTorch CPU (4 threads) | 236.0 MB | 13.6× RT | 22.8 ms | Yes | Yes |
| **Kokoro-82M** | PyTorch CPU | 327.0 MB | 13.6× RT | 493.0 ms | No | No |
| **Pokka Mini (`pokka-rs`)** | Pure-Rust CPU (Q4+Q8) | **103.1 MB** | **10.5× RT** | — | Yes | Preset |
| **Qwen3-TTS 1.7B** | MLX (BF16) | 4,544.2 MB | 1.9× RT | 1,446.5 ms | No | Yes |
| **VoxCPM2** | MLX (BF16) | 4,959.0 MB | 1.7× RT | 1,993.5 ms | No | Yes |
| **OmniVoice** | MLX (BF16) | 2,042.3 MB | 1.4× RT | 2,491.2 ms | No | Yes |

*Note: On `para_3sent` (3-sentence paragraph), Pokka's per-sentence chunking keeps TTFA at **19.5 ms** (Pokka Mini) and **50.7 ms** (Pokka) — **27.3× and 10.5× faster** than Kokoro-82M (`532.8 ms`), and **75–125× faster** than non-streaming 1B+ LLM TTS baselines.*

---

## 3. Large-N Zero-Shot Voice Cloning: Seed-TTS-Eval (`200 EN + 200 ZH`)

Uniformly sampled across the full Seed-TTS-Eval test splits (`200 / 1,088` EN + `200 / 2,020` ZH = **400 unique unseen speakers**). Pokka models encode each 5-second prompt wav live via Mimi (included in aggregate throughput); Kokoro-82M is evaluated on fixed voices (`af_heart` / `zf_xiaobei`) as a non-cloning WER/CER reference.

| Model | EN WER (`N=200`) | EN UTMOS22 *(Ref: 3.531)* | EN WavLM SIM | ZH CER (`N=200`) | ZH UTMOS22 *(Ref: 2.792)* | ZH WavLM SIM | Mean SIM (`N=400`) | Throughput |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| **Pokka (Q4)** | 2.47% | **3.950** *(+0.419 vs ref)* | **0.9027** | 5.34% | 2.735 | **0.9252** | **0.9140** | **20.5× RT** |
| **Pokka Mini (Q4)** | **1.35%** | **3.865** *(+0.334 vs ref)* | 0.8804 | 5.53% | **2.885** *(+0.093 vs ref)* | 0.9157 | 0.8981 | **40.2× RT** |
| **Kokoro-82M** *(no cloning)* | 1.91% | 4.502 *(fixed voice)* | N/A | **4.87%** | 3.908 *(fixed voice)* | N/A | N/A | 32.1× RT |

- **Pokka Mini beats Kokoro-82M on Seed-TTS-Eval EN WER (`1.35%` vs. `1.91%`)** while zero-shot cloning 200 unseen Common Voice speakers at **`40.2× RT`** (including live Mimi voice encoding).
- **Pokka** achieves **`0.9140`** mean WavLM speaker similarity across all 400 unseen speakers while lifting noisy Common Voice EN acoustics from `3.531` → **`3.950`** UTMOS22 (`+0.419`).

---

## 4. Large-N Multilingual Benchmark: MiniMax 21 Languages (`N=50/lang`)

Deterministic `50` clips/language (`minimax:<lang>:000..049`) = **`1,050` clips** for Pokka (21 languages) and **`700` clips** for Pokka Mini (14 supported MiniMax languages). Both run zero-shot voice cloning on official MiniMax native reference clips.

| Language | Tier | Metric | Pokka Error | Pokka UTMOS | Pokka Mini Error | Pokka Mini UTMOS | GT Ref UTMOS |
|---|---|---|---:|---:|---:|---:|---:|
| **Arabic (`ar`)** | Shared-15 | CER | **0.42%** | 2.345 | 0.70% | 2.567 | 2.441 |
| **Ukrainian (`uk`)** | Shared-15 | WER | **0.75%** | 2.949 | 1.25% | 2.890 | 2.078 |
| **English (`en`)** | Shared-15 | WER | 0.80% | **4.197** | **0.46%** | 3.762 | 3.518 |
| **Spanish (`es`)** | Shared-15 | WER | **1.65%** | 3.002 | **1.65%** | 2.816 | 3.098 |
| **Italian (`it`)** | Shared-15 | WER | **2.03%** | 2.675 | 2.10% | 2.704 | 2.247 |
| **German (`de`)** | Shared-15 | WER | **2.64%** | 2.833 | 3.61% | 2.892 | 2.126 |
| **Portuguese (`pt`)** | Shared-15 | WER | 2.80% | 3.248 | **1.90%** | 2.963 | 2.558 |
| **Czech (`cs`)** | Shared-15 | WER | **4.26%** | 2.807 | 4.37% | 2.742 | 2.849 |
| **Hindi (`hi`)** | Shared-15 | CER | 5.53% | 3.128 | **3.99%** | 3.151 | 3.171 |
| **French (`fr`)** | Shared-15 | WER | **5.61%** | 2.750 | 5.94% | 2.955 | 2.198 |
| **Russian (`ru`)** | Shared-15 | WER | **5.63%** | 2.825 | 6.48% | 2.996 | 2.333 |
| **Mandarin (`zh`)** | Shared-15 | CER | 5.67% | 2.878 | **1.94%** | 2.917 | 2.709 |
| **Korean (`ko`)** | Shared-15 | CER | **8.42%** | 2.808 | 16.80% | 2.719 | 2.429 |
| **Japanese (`ja`)** | Shared-15 | CER | **9.37%** | 3.015 | 14.19% | 2.657 | 2.937 |
| **Shared-14 Macro Avg (`N=700`)** | **Shared-15** | — | **3.97%** *(1 cap-hit)* | **2.961** | **4.67%** *(2 cap-hits)* | **2.909** | **2.677** |
| **Indonesian (`id`)** | Pokka-Only | WER | **1.24%** | 2.395 | — | — | 2.321 |
| **Dutch (`nl`)** | Pokka-Only | WER | **1.55%** | 3.462 | — | — | 2.964 |
| **Turkish (`tr`)** | Pokka-Only | WER | **2.09%** | 3.019 | — | — | 2.871 |
| **Vietnamese (`vi`)** | Pokka-Only | CER | **5.37%** | 2.768 | — | — | 2.063 |
| **Polish (`pl`)**\* | Pokka-Only | WER | 29.27% | 2.458 | — | — | 2.363 |
| **Thai (`th`)**\* | Pokka-Only | CER | 34.70% | 2.828 | — | — | 3.146 |
| **Cantonese (`yue`)**\* | Pokka-Only | CER | 50.29% | 2.634 | — | — | 2.605 |
| **All-21 Macro Avg (`N=1,050`)** | **All-21** | — | **8.58%** *(20 cap-hits)* | **2.906** | — | — | **2.640** |

*\*Honesty note on tail languages:* Across all **14 Shared-15 languages (`700` clips)** plus `id`, `nl`, `tr`, `vi` (`900` clips total), Pokka has only 2 cap-hits (`0.2%`) and **`3.70%` macro error rate**. In three Pokka-Only tail languages (`pl`: 7/50, `th`: 6/50, `yue`: 5/50), occasional zero-shot silence cap-hits (`24.0s`) at `temp=0.25` inflate the unclipped mean error rate (and Whisper also frequently transcribes Cantonese prompts into Standard Written Chinese). Across all 21 languages, Pokka exceeds native human reference UTMOS22 (`2.906` vs. `2.640` GT ref).

---

## 5. Pokka Vocos Ablation Shootout (UTMOS22)

Evaluated on ground-truth Mimi latent round-trips (Kokoro 3-clip studio panel, 40-clip studio validation panel, 48-clip multilingual validation panel) and real TTS predicted latents from Pokka and Pokka Mini:

| Vocoder | Kokoro Studio GT (`GT=4.500`) | Studio-40 Val (`GT=3.622`) | Multi-48 Val (`GT=2.770`) | Pokka EN | Pokka CS | Pokka Mini EN | Pokka Mini CS |
|---|---:|---:|---:|---:|---:|---:|---:|
| Zero-lookahead baseline Q8 (`lookahead=0`) | 4.157 | 3.320 | 2.625 | 3.979 | 2.816 | 3.791 | 2.965 |
| Pokka Vocos Stage 1 80k Q8 | 4.302 | 3.366 | 2.644 | 3.916 | 2.960 | 3.729 | 2.999 |
| **Pokka Vocos Stage 2 10k EMA Q8** *(shipped)* | **4.417** (`+0.260`) | **3.391** | **2.716** | **4.141** (`+0.162`) | **3.101** (`+0.285`) | **3.874** (`+0.083`) | **3.074** (`+0.109`) |
| Pokka Vocos Stage 2 20k FP32 | 4.417 | — | — | — | — | — | — |

- On `kokoro_05_studio_human`, shipped **Pokka Vocos** Q8 jumped from **`4.002` → `4.516`** (`+0.514` UTMOS22).
- Q8 quantization loss vs. FP32: `0.002` UTMOS on Kokoro Studio GT (`4.415` vs. `4.417` at 20k).
- Offline vs. primed-streaming parity (FP32): `1.22e-05` max absolute error.

## 6. Studio Voice Cast Mean UTMOS22 (Pokka Vocos Q8)

Across all 40 bundled studio voice presets (`voices/`):
- **English (11 voices across `en-US`, `en-GB`, `en-AU`, `en-intl`):** mean **`4.111`** (peak **`4.44`** on `en-us-m`)
- **Shared-15 (30 voices across 15 languages):** mean **`3.549`**
- **All 40 presets (25 languages):** mean **`3.526`**
