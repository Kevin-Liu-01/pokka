# Pokka 1.0 Benchmarks

All release benchmarks were measured locally on an **Apple M4 Pro (16-core GPU, 48 GB unified RAM)** using the unified pure-Rust runtime (`pokka._native`) with per-sentence chunking and zero-latency chunk-edge silence trimming enabled.

- **Inference Settings:** Q8 transformer (`group_size=64`), pre-fused `Q8_64` `flow_net` (with FP32 activations/modulation/accumulation — `-63 MB` on disk vs FP32 with parity in 50-sentence A/B: `4.303` vs `4.314` UTMOS22, `29/50` clip wins), Q8 **Pokka Vocos** (`0.21 ms/f` on Metal `c=4`, `lookahead=2`), FP16 encoder-only Mimi (`7.6 ms` on Metal), `mimi_chunk_frames=4`, `temp=0.25`.
- **Scoring Stack:** `mlx-community/whisper-large-v3-turbo` for space-delimited & general multilingual WER/CER, official Seed-TTS-Eval **`funasr/paraformer-zh`** for Mandarin (`zh`) CER, **`FunAudioLLM/SenseVoiceSmall`** (`language="yue"`) for Cantonese (`yue`) CER & Jyutping PER, **UTMOS22 strong** (`tarepan/SpeechMOS:v1.2.0`), **Praat HNR** (`dB`) & **Pitch Curvature** (`cents`), and **`microsoft/wavlm-base-plus-sv`** cosine similarity for zero-shot speaker preservation.

---

## 1. Pokka 1.0 vs. Kokoro-82M Head-to-Head

### Capabilities & Latency Matrix (Apple M4 Pro)

| Capability / Metric | Pokka (`pokka-q8`) | Pokka Mini (`pokka-mini-q8`) | Pokka Mini Web (`pokka-mini-web`) | Kokoro-82M (MLX BF16) |
|---|---:|---:|---:|---:|
| **Disk Size (Weights / Total)** | `486.6 / 497.2 MB` | **`151.5 / 162.0 MB`** | **`132.0 / 142.5 MB`** | `327.1 / 355.3 MB`\* *(+84–436 MB frontends)* |
| **Languages** | **25** *(en-US/GB/AU, 5 AR, pt-BR/PT)* | **15** *(Shared-15)* | **15** *(Shared-15)* | 8 *(GPL `espeak-ng` for 5)* |
| **Zero-Shot Voice Cloning** | **Yes** *(`7.6 ms` Metal Mimi)* | **Yes** *(`7.6 ms` Metal Mimi)* | Presets / saved latents | No *(54 fixed voices only)* |
| **Built-In Studio Voices** | **40** *(CC0 / CC-BY / Apache-2.0)* | **30** *(CC0 / CC-BY / Apache-2.0)* | **30** *(CC0 / CC-BY / Apache-2.0)* | 54 |
| **True Streaming Audio** | **Yes** *(frame-by-frame Vocos)* | **Yes** *(frame-by-frame Vocos)* | **Yes** *(frame-by-frame Vocos)* | No *(per-utterance)* |
| **Metal `c=4` TTFA (`10w` / `32w` / `3-sent`)** | **29.1 / 53.8 / 37.0 ms** | **14.2 / 20.0 / 8.7 ms** | **14.7 / 19.7 / 8.3 ms** | 115.6 / 388.9 / 532.8 ms |
| **Metal `c=4` `panel_5` TTFA / Speed** | **35.5 ms** / **24.6× RT** | **15.1 ms** / **75.4× RT** | **14.0 ms** / **72.4× RT** | 222.9 ms / 32.5× RT |
| **Pure-Rust CPU `c=4` TTFA / Speed** | **122.8 ms** / **9.7× RT** | **27.5 ms** / **39.7× RT** | **27.5 ms** / **40.2× RT** | 493.0 ms / 13.6× *(PyTorch)* |
| **Rust WebGPU (`wgpu`) `c=4`** | Supported | Supported | **64.5 ms** / **17.6× RT** | Supported (ONNX) |
| **License (Weights + Frontend)** | **Apache-2.0** *(zero GPL)* | **Apache-2.0** *(zero GPL)* | **Apache-2.0** *(zero GPL)* | Apache-2.0 *(GPL non-EN)* |

### English Studio-Preset Quality Shootout (`N=50` sentences)

Evaluated on 50 diverse English sentences (`15` narration, `15` conversational, `15` technical/news, `5` real-world normalization with currencies, percentages, dates, and tricky pronunciations). Pokka models use 5 curated studio voices (`en-us-m`, `en-us-f2`, `en-gb-m`, `en-gb-f`, `en-gb-m2`); Kokoro-82M uses its 4 flagship voices (`af_heart`, `am_michael`, `bm_george`, `bf_emma`).

| Model | All-50 WER | Clean-45 WER | All-50 UTMOS22 | Praat HNR | Pitch Curv | Peak Voice UTMOS |
|---|---:|---:|---:|---:|---:|---:|
| **Pokka (`pokka-q8`)** | 1.32% | 0.81% | **4.325** | **11.85 dB** | **12.25 ¢** | **4.363** (`en-us-f2`) |
| **Pokka Mini (`pokka-mini-q8`)** | 1.20% | **0.54%** | **4.061** | 10.59 dB | 15.46 ¢ | **4.164** (`en-gb-m2`) |
| **Pokka Mini Web (`pokka-mini-web`)** | **1.08%** | **0.40%** | **4.027** | 10.55 dB | 15.61 ¢ | — |
| **Kokoro-82M (MLX BF16)** | **0.84%** | 0.67% | **4.398** | **11.96 dB** | 14.45 ¢ | **4.525** (`af_heart`) |

*Notes:*
- **Pokka (`pokka-q8`)** virtually ties Kokoro-82M on Praat HNR (`11.85` vs `11.96 dB`) while beating Kokoro on pitch smoothness (`12.25` vs `14.45 ¢`).
- **Pokka Mini (`pokka-mini-q8`)** and **Pokka Mini Web (`pokka-mini-web`)** both beat Kokoro-82M on Clean-45 prose WER (`0.54%` / `0.40%` vs `0.67%`).
- **Reliability gates:** Both `pokka-q8` and `pokka-mini-q8` pass **`0/24` EOS Probe** (`eos_threshold=-4.0`) and **`0/12` Edge Stress** (`0` caps; Pokka `3.755` UTMOS, Pokka Mini `3.510` UTMOS).

### Overlapping 8-Language MiniMax Shootout (`N=50/lang`, 400 clips each)

Pokka and Pokka Mini run **zero-shot voice cloning** from the official MiniMax native reference clips; Kokoro-82M uses its built-in gender-matched voices (no cloning).

| Language | Metric | Pokka (`pokka-q8`) | Pokka Mini (`pokka-mini-q8`) | Kokoro-82M | GT Ref UTMOS |
|---|---|---:|---:|---:|---:|
| **English (`en`)** | WER | 1.03% *(UTMOS 4.272)* | **0.68%** *(UTMOS 3.946)* | 1.03% *(UTMOS 4.514)* | 3.518 |
| **Spanish (`es`)** | WER | 3.17%\* *(UTMOS 3.222)* | **1.27%** *(UTMOS 3.140)* | 1.77% *(UTMOS 3.702)* | 3.098 |
| **Portuguese (`pt`)** | WER | 3.91% *(UTMOS 3.256)* | **2.24%** *(UTMOS 3.068)* | **2.24%** *(UTMOS 3.720)* | 2.558 |
| **Italian (`it`)** | WER | 1.49% *(UTMOS 3.132)* | 1.89% *(UTMOS 2.763)* | **1.22%** *(UTMOS 4.005)* | 2.247 |
| **French (`fr`)** | WER | 4.71% *(UTMOS 3.225)* | 4.26% *(UTMOS 2.876)* | **3.81%** *(UTMOS 3.669)* | 2.198 |
| **Mandarin (`zh`)** | CER | **1.42%** *(UTMOS 3.173)* | **0.75%** *(UTMOS 2.837)* | 1.49% *(UTMOS 3.930)* | 2.709 |
| **Hindi (`hi`)** | CER | 5.44% *(UTMOS 3.268)* | 4.92% *(UTMOS 2.745)* | **3.52%** *(UTMOS 4.297)* | 3.171 |
| **Japanese (`ja`)** | CER | 6.65% *(UTMOS 3.309)* | **5.72%** *(UTMOS 2.871)* | 5.84% *(UTMOS 3.782)* | 2.937 |
| **8-Lang Macro Avg** | — | **3.48%** *(UTMOS **3.357**, SIM **0.9582**)* | **2.72%** *(UTMOS 3.031, **0 caps**)* | **2.61%** *(UTMOS 3.952, no clone)* | **2.805** |

*Pokka Mini beats Kokoro-82M on **English (`0.68%` vs `1.03%`)**, **Spanish (`1.27%` vs `1.77%`)**, **Mandarin (`0.75%` vs `1.49%`)**, and **Japanese (`5.72%` vs `5.84%`)** while zero-shot cloning unseen native speakers (`0.9555` WavLM SIM, `0` caps).*

---

## 2. Apple M4 Pro & Cross-Backend Speed Shootout

### Streaming Latency (`TTFA`) & Throughput Across Prompt Lengths (Isolated Subprocesses)

| Engine / Model | Disk Size | Peak RSS | `short_10w` TTFA / Speed | `long_32w` TTFA / Speed | `para_3sent` TTFA / Speed | `panel_5` Median TTFA / Speed |
|---|---:|---:|---:|---:|---:|---:|
| **Pokka Mini (`pokka-mini-q8`, Metal `c=4`)** | 162.0 MB | 943 MiB | **14.2 ms** / **62.1× RT** | **20.0 ms** / **70.3× RT** | **8.7 ms** / **78.5× RT** | **15.1 ms** / **75.4× RT** |
| **Pokka Mini Web (`pokka-mini-web`, Metal `c=4`)** | 142.5 MB | 735 MiB | **14.7 ms** / **59.9× RT** | **19.7 ms** / **71.3× RT** | **8.3 ms** / **77.3× RT** | **14.0 ms** / **72.4× RT** |
| **Pokka Mini (`pokka-mini-q8`, Rust CPU `c=4`)** | 162.0 MB | 845 MiB | **28.9 ms** / **32.9× RT** | **45.3 ms** / **39.1× RT** | **18.7 ms** / **43.0× RT** | **27.5 ms** / **39.7× RT** |
| **Pokka Mini Web (`pokka-mini-web`, Rust CPU `c=4`)** | 142.5 MB | **637 MiB** | **27.5 ms** / **33.4× RT** | **43.8 ms** / **40.6× RT** | **18.6 ms** / **43.1× RT** | **27.5 ms** / **40.2× RT** |
| **Pokka Mini Web (`pokka-mini-web`, WebGPU `c=4`)** | 142.5 MB | 726 MiB | 69.8 ms / **12.4× RT** | 83.2 ms / **15.5× RT** | 37.8 ms / **19.8× RT** | **64.5 ms** / **17.6× RT** |
| **Pokka (`pokka-q8`, Metal `c=4`)** | 497.2 MB | 1,923 MiB | **29.1 ms** / **23.8× RT** | **53.8 ms** / **25.6× RT** | **37.0 ms** / **25.0× RT** | **35.5 ms** / **24.6× RT** |
| **Pokka (`pokka-q8`, Rust CPU `c=4`)** | 497.2 MB | 1,571 MiB | 89.0 ms / **8.9× RT** | 192.2 ms / **10.1× RT** | 114.7 ms / **10.0× RT** | **122.8 ms** / **9.7× RT** |
| *Optional Pokka Q4 (`export_bundle --mode q4`, Metal)* | *312.4 MB* | *~1,500 MiB* | — | — | — | *34.3 ms / 31.2× RT* |
| **Kokoro-82M (MLX BF16)** | 355.3 MB\* | — | 115.6 ms / 30.6× RT | 388.9 ms / 32.9× RT | 532.8 ms / 33.8× RT | 222.9 ms / 32.5× RT |

*\*`mlx-community/Kokoro-82M-bf16` on disk is `327.1 MB` weights (`kokoro-v1_0.safetensors`) + `28.2 MB` for 54 voices (`355.3 MB`), excluding external text frontends (`~84 MB` EN `misaki`/`spacy`/`en_core_web_sm`/`espeakng_loader`; `~436 MB` for all 8 languages adding `unidic_lite` `260.5 MB`, `pypinyin_dict` `44.9 MB`, `jieba` `39.5 MB` → `~791 MB` total assets) and MLX (`256 MB`) / PyTorch (`576 MB`). Pokka bundles are fully self-contained (weights, Vocos, Mimi encoder, POS tagger, dictionaries, and studio voices) with a `7.8 MB` native Rust runtime.*

*Metal Q8 Hardware Efficiency (16-Core M4 Pro, `273 GB/s` DRAM):*
- **`pokka-q8` 28L decode** runs at **`2,078 µs/frame` (`189.1 GB/s`)** — matching/beating Apple MPS's own 112-dispatch FP16 GEMV ceiling (`2,240 µs` scaled to `390 MB`), while fused `matmul_64x32_q8_swiglu` prefill (`12.15 ms` at `M=164`, `4.58 TFLOP/s` effective) runs **9–20% faster than Apple MPS FP16**.
- **`pokka-mini-q8`** runs at **`639 µs/frame`** decode (`75.4× RT` Metal, `39.7× RT` pure-Rust CPU — **faster on CPU alone than Kokoro-82M on Apple Silicon GPU**!).
- **Mimi voice encoding on Metal:** **`7.56 ms`** (`24×` faster than CPU `184 ms`).

### M4 Pro Comparison vs. Open-Source TTS Baselines

| Model | Backend | Disk Size | Median Speed (`×RT`) | Median TTFA | Streaming | Voice Cloning |
|---|---|---:|---:|---:|:---:|:---:|
| **Pokka Mini (`pokka-mini-q8`)** | **Rust Metal** (Q8 + Vocos Q8) | 162.0 MB | **75.4× RT** | **15.1 ms** | Yes | Yes |
| **Pokka Mini (`pokka-mini-q8`)** | **Pure-Rust CPU** (SIMD Q8) | 162.0 MB | **39.7× RT** | **27.5 ms** | Yes | Yes |
| **Kokoro-82M** | MLX (BF16) | 355.3 MB\* | 32.5× RT | 222.9 ms | No | No |
| **Pokka (`pokka-q8`)** | **Rust Metal** (Q8 + Vocos Q8) | 497.2 MB | **24.6× RT** | **35.5 ms** | Yes | Yes |
| **Kyutai Pocket-TTS (100M)** | PyTorch CPU (4 threads) | 236.0 MB | 13.6× RT | 22.8 ms | Yes | Yes |
| **Kokoro-82M** | PyTorch CPU | 355.4 MB\* | 13.6× RT | 493.0 ms | No | No |
| **Pokka (`pokka-q8`)** | **Pure-Rust CPU** (SIMD Q8) | 497.2 MB | **9.7× RT** | **122.8 ms** | Yes | Yes |
| **Qwen3-TTS 1.7B** | MLX (BF16) | 4,544.2 MB | 1.9× RT | 1,446.5 ms | No | Yes |
| **VoxCPM2** | MLX (BF16) | 4,959.0 MB | 1.7× RT | 1,993.5 ms | No | Yes |
| **OmniVoice** | MLX (BF16) | 2,042.3 MB | 1.4× RT | 2,491.2 ms | No | Yes |

---

## 3. Large-N Zero-Shot Voice Cloning: Seed-TTS-Eval (`200 EN + 200 ZH`)

Uniformly sampled across the full Seed-TTS-Eval test splits (`200 / 1,088` EN + `200 / 2,020` ZH = **400 unique unseen speakers**). Pokka models encode each 5-second prompt wav live via Metal Mimi (`~10 ms`); Kokoro-82M is evaluated on fixed voices (`af_heart` / `zf_xiaobei`) as a non-cloning WER/CER reference. Mandarin `test-zh` is scored with the official Seed-TTS-Eval **`paraformer-zh`** ASR (`whisper-large-v3-turbo` numbers shown in footnotes for continuity).

| Model | EN WER (`N=200`) | EN UTMOS22 *(Ref: 3.531)* | EN WavLM SIM | ZH CER (`N=200`, Paraformer) | ZH UTMOS22 *(Ref: 2.792)* | ZH WavLM SIM | Mean SIM (`N=400`) | Caps (`N=400`) |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| **Pokka (`pokka-q8`)** | **1.40%** | **4.083** *(+0.552 vs ref)* | **0.9305** | 2.65% | **3.072** *(+0.280 vs ref)* | **0.9371** | **0.9338** | 1 *(0 EN)* |
| **Pokka Mini (`pokka-mini-q8`)** | **1.49%** | **3.882** *(+0.351 vs ref)* | 0.9172 | **2.22%** | 2.791 | 0.9304 | 0.9238 | **0** |
| **Kokoro-82M** *(no cloning)* | 1.91% | 4.502 *(fixed voice)* | N/A | **1.70%** | 3.908 *(fixed voice)* | N/A | N/A | N/A |

- **Both Pokka (`1.40%`) and Pokka Mini (`1.49%`) beat Kokoro-82M (`1.91%`) on Seed-TTS-Eval EN WER** while zero-shot cloning 200 unseen Common Voice speakers.
- **Mandarin (`paraformer-zh`):** Scoring with official `paraformer-zh` brings `pokka-mini-q8` to **`2.22%`** and `pokka-q8` to **`2.65%`** (vs `5.79%`/`6.26%` under Whisper-turbo, which also inflated Kokoro from `1.70%` to `4.87%`). On a targeted 6-sentence Mandarin normalization & polyphone stress suite (`2026/05/12 14:30`, `-5°C`, `¥1,200`, `1/3`, `2个` vs `第2个`, `很长`, `练得`, `谁`, `白切`, `弹吉他`, `还鞘`), `pokka-q8` scores **`0.69%` CER** (`1/145`, single `得`/`的` homophone).
- **Pokka** achieves **`4.083`** EN UTMOS (`+0.552` above noisy Common Voice reference clips), **`3.072`** ZH UTMOS, and **`0.9338`** mean WavLM speaker similarity across all 400 unseen speakers.

---

## 4. Large-N Multilingual Benchmark: MiniMax 21 Languages (`N=50/lang`) + Extra-4

Deterministic `50` clips/language (`minimax:<lang>:000..049`) = **`1,050` clips** for Pokka (21 languages) and **`700` clips** for Pokka Mini (14 supported MiniMax languages). Both run zero-shot voice cloning on official MiniMax native reference clips.

| Language | Tier | Metric | Pokka Err | Pokka UTMOS | Pokka SIM | Mini Err | Mini UTMOS | Mini SIM | GT Ref UTMOS |
|---|---|---|---:|---:|---:|---:|---:|---:|---:|
| **Arabic (`ar`)** | Shared-15 | CER | 0.46% | **2.715** | **0.9592** | **0.42%** | 2.497 | 0.9539 | 2.441 |
| **Ukrainian (`uk`)** | Shared-15 | WER | **0.75%** | **2.984** | **0.9519** | **0.75%** | 2.973 | 0.9467 | 2.078 |
| **English (`en`)** | Shared-15 | WER | 1.03% | **4.272** | **0.9626** | **0.68%** | 3.946 | 0.9561 | 3.518 |
| **Spanish (`es`)** | Shared-15 | WER | 3.17%\* | **3.222** | 0.9451 | **1.27%** | 3.140 | **0.9622** | 3.098 |
| **Italian (`it`)** | Shared-15 | WER | **1.49%** | **3.132** | 0.9781 | 1.89% | 2.763 | **0.9796** | 2.247 |
| **German (`de`)** | Shared-15 | WER | 1.68% | **3.101** | 0.9461 | **0.48%** | 2.841 | **0.9467** | 2.126 |
| **Portuguese (`pt`)** | Shared-15 | WER | 3.91% | **3.256** | **0.9740** | **2.24%** | 3.068 | 0.9687 | 2.558 |
| **Czech (`cs`)** | Shared-15 | WER | **4.60%** | **3.117** | **0.9819** | 5.04% | 2.914 | 0.9759 | 2.849 |
| **Hindi (`hi`)** | Shared-15 | CER | 5.44% | **3.268** | **0.9746** | **4.92%** | 2.745 | 0.9605 | 3.171 |
| **French (`fr`)** | Shared-15 | WER | 4.71% | **3.225** | **0.9428** | **4.26%** | 2.876 | 0.9402 | 2.198 |
| **Russian (`ru`)** | Shared-15 | WER | **5.35%** | **2.972** | **0.9122** | **5.35%** | 2.720 | 0.9072 | 2.333 |
| **Mandarin (`zh`)**\*\* | Shared-15 | CER | **1.42%** | **3.173** | **0.9348** | **0.75%** | 2.837 | 0.9296 | 2.709 |
| **Korean (`ko`)** | Shared-15 | CER | 3.55% | **3.256** | 0.9745 | **2.91%** | 2.811 | **0.9751** | 2.429 |
| **Japanese (`ja`)** | Shared-15 | CER | 6.65% | **3.309** | **0.9535** | **5.72%** | 2.871 | 0.9473 | 2.937 |
| **Shared-14 Macro (`N=700`)** | **Shared-15** | — | 3.16% *(4c)* | **3.214** | **0.9565** | **2.62%** *(**0c**)* | **2.929** | 0.9536 | **2.677** |
| **Vietnamese (`vi`)** | Pokka-Only | CER | **0.37%** | 3.030 | 0.9128 | — | — | — | 2.063 |
| **Indonesian (`id`)** | Pokka-Only | WER | **0.62%** | 2.891 | 0.9583 | — | — | — | 2.321 |
| **Dutch (`nl`)** | Pokka-Only | WER | **1.21%** | **3.552** | 0.9627 | — | — | — | 2.964 |
| **Turkish (`tr`)** | Pokka-Only | WER | **1.26%** | **3.415** | 0.9428 | — | — | — | 2.871 |
| **Thai (`th`)** | Pokka-Only | CER | **5.03%** | 3.026 | 0.9610 | — | — | — | 3.146 |
| **Polish (`pl`)** | Pokka-Only | WER | **5.25%\*** | 2.485 | 0.9461 | — | — | — | 2.363 |
| **Cantonese (`yue`)**\*\* | Pokka-Only | CER | **2.06%** *(1.29% PER)* | **3.205** | 0.9579 | — | — | — | 2.605 |
| **Flagship-7 Macro (`N=350`)** | **Pokka-Only** | — | **2.26%** *(3c)* | **3.086** | **0.9488** | — | — | — | **2.567** |
| **All-21 Macro (`N=1,050`)** | **All-21** | — | **2.86%** *(7c)* | **3.172** | **0.9539** | — | — | — | **2.640** |

- **Extra-4 Flagship Languages (`bn`, `fa`, `sv`, `ur`, `N=24`, `0` caps):** `sv` **`0.00%`** (`3.569` UTMOS), `ur` **`1.23%`** (`3.554`), `fa` **`5.95%`** (`3.638`), `bn` `3.301` UTMOS (`0.9511` SIM; Whisper Bengali ASR baseline); Extra-4 macro **`3.515` UTMOS / `0.9557` SIM / `0` caps**.
- **Native Reference UTMOS Note:** UTMOS22 is trained on English MOS ratings and scores authentic native non-English reference clips at `2.640` mean; Pokka preserves speaker identity (`0.9539` SIM) while lifting acoustics to **`3.172`** (`+0.532` over GT ref).
- *\*`es` and `pl` each include 1 near-silent `24.0 s` cap-hit clip (`es:016`, `pl:022`) left unclipped in all means. \*\*Mandarin (`zh`) scored with `funasr/paraformer-zh`; Cantonese (`yue`) scored with `FunAudioLLM/SenseVoiceSmall` (`language="yue"`, `2.06%` CER / `1.29%` Jyutping PER after adding `normalize_yue` and the `110`-token Cantonese chunk budget; `0.88%` CER on our Cantonese normalization stress suite). Previous Whisper-turbo scoring inflated Cantonese to `30.07%` by rewriting colloquial Cantonese into Standard Written Chinese.*

---

## 5. Pokka Vocos Streaming Vocoder

**Pokka Vocos** is a 10-layer ConvNeXt streaming vocoder (`dim=640`, `2`-frame bounded lookahead = `160 ms`) trained with clean-anchored multi-tier + 12.5 Hz Nyquist latent jitter and `n_fft=4096` STFT / `2048` phase losses so it decodes predicted TTS Mimi latents cleanly without frame-boundary artifacts:

- **Speed (`Q8`, `group_size=64`):** **`0.21 ms/frame`** (`832 µs` per 4-frame chunk) on M4 Pro Metal.
- **Offline vs. Primed-Streaming Parity (FP32):** `1.22e-05` max absolute error.
- **TTS Acoustic Quality (`EN Studio N=50`):** **`4.325` UTMOS22 / `11.85 dB` HNR / `12.25 ¢` pitch curvature** on Pokka (`pokka-q8`) and **`4.061` UTMOS22 / `10.59 dB` HNR / `15.46 ¢`** on Pokka Mini (`pokka-mini-q8`), with **`3.198` UTMOS / `14.42 dB` HNR** across 21 languages.
