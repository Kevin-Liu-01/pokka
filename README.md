# Pokka 1.0

**Pokka** is a compact, fast, streaming multilingual text-to-speech family covering **25 languages** with **zero-shot voice cloning** and **40 built-in studio voices**.

The **Pokka 1.0** release comes in two sizes — **Pokka** (421M, all 25 languages, `376 MB` MLX Q4) and **Pokka Mini** (91M backbone / 120M with vocoder, top 15 languages, `196 MB` MLX Q4 / `103 MB` web slim) — along with canonical **PyTorch FP32** checkpoints and a standalone streaming **Pokka Vocos** vocoder for Kyutai Mimi latents on HuggingFace ([`bgub/pokka`](https://huggingface.co/bgub/pokka)).

## Why use Pokka?

- **Lightweight & self-contained:** `196 MB` (**Pokka Mini**) or `376 MB` (**Pokka**) on disk includes the quantized transformer, FP32 flow head, Q8 **Pokka Vocos** vocoder, Mimi voice encoder, tokenizer, pronunciation dictionaries, and built-in studio voices. Zero cloud calls, zero PyTorch dependency for MLX inference.
- **Very fast with low-latency streaming:** On an Apple Silicon M4 Pro, **Pokka Mini runs at ~44× real-time (`~19 ms` TTFA)** and **Pokka runs at ~22× real-time (`~50 ms` TTFA)** — **10–27× lower time-to-first-audio** than Kokoro-82M on paragraphs — plus **10.5× RT pure-Rust CPU** (`pokka-rs`) and **2.5× RT in-browser WASM SIMD128** (`103 MB` slim bundle).
- **Multilingual with clean pronunciation:** 25 languages (including `en-US` / `en-GB` / `en-AU`, `pt-BR` / `pt-PT`, and 5 Arabic varieties) backed by a lightweight, zero-GPL text normalizer and phonetic/stress frontend (handles numbers, currencies, abbreviations, and tricky English/French/Russian/CJK words cleanly).
- **Zero-shot voice cloning + 40 permissive studio voices:** Clone any voice from a 5-second clip (including cross-lingually), or pick from 40 pre-encoded `~8 KB` studio presets licensed strictly under `CC0-1.0`, `CC-BY-4.0`, and `Apache-2.0`.

## Where it doesn't try to compete

Pokka 1.0 is built for **fast, clean, everyday local speech** — reading articles/books, voice assistants, accessibility, and on-device apps. It is **not** trying to compete with frontier multi-billion-parameter cloud or voice-acting models on:

- **Theatrical emotion & acting control:** It reads naturally and conversationally, but does not take stage directions (`[whispering]`, `[crying]`, `[shouting]`), sing, or generate non-speech sound effects.
- **Full-duplex audio dialog:** It is a text-to-speech model, not an end-to-end speech-to-speech LLM.
- **Unbounded single-shot prompts:** Because English uses phonetic tokens (`~5.5` tokens/word), long paragraphs should go through `tts.generate(...)` / `tts.stream(...)` (which automatically chunk at sentence boundaries) rather than a single 1,000-token call.
- **Uniform parity across every language:** All 25 languages are intelligible and usable, but English and the major European/CJK languages have the highest naturalness compared to lower-resource tail languages.

## Quickstart (Apple Silicon MLX)

Install the package from GitHub:

```bash
pip install git+https://github.com/bgub/pokka.git
```

Synthesize speech (downloads just the single self-contained MLX bundle from `bgub/pokka`, or pass a local bundle path):

```python
import soundfile as sf
from pokka import PokkaTTS

# Downloads just pokka-mlx-q4/ (376 MB); use variant="mini" for Pokka Mini (196 MB, ~44x RT)
tts = PokkaTTS.from_pretrained("bgub/pokka", variant="pokka")

# Use a built-in studio voice (by ID, language, or variety like "en-GB" / "en-AU")
wav, info = tts.generate(
    "In 2026, lightweight speech models can finally run locally at real-time speed.",
    lang="en",
    voice="en-gb-m",
    variety="en-GB",
    temp=0.25,
)
sf.write("out.wav", wav, tts.SAMPLE_RATE)

# Or clone any voice from a 5-second clip (pass denoise=True for noisy mic recordings):
# custom_voice = tts.encode_voice("my_voice.wav", max_seconds=5.0, denoise=True)
# wav, info = tts.generate("Hello in my cloned voice!", lang="en", voice=custom_voice)
```

Or download a bundle explicitly with `huggingface-cli`:

```bash
# Pokka (25 languages, 376 MB)
huggingface-cli download bgub/pokka --include "pokka-mlx-q4/*" --local-dir ./weights

# Or Pokka Mini (15 languages, 196 MB, ~44x RT)
huggingface-cli download bgub/pokka --include "pokka-mini-mlx-q4/*" --local-dir ./weights
```

## Model Variants (`bgub/pokka`)

| Subfolder | Format | Size | Languages | Notes |
|---|---|---:|---|---|
| `pokka-mlx-q4/` | MLX Q4 + Pokka Vocos Q8 | **376 MB** | All **25** | Best quality on Apple Silicon (`~22× RT`, `~50 ms` TTFA, 40 voices) |
| `pokka-mini-mlx-q4/` | MLX Q4 + Pokka Vocos Q8 | **196 MB** | Top **15** | Fastest on Apple Silicon (`~44× RT`, `~19 ms` TTFA, 30 voices) |
| `pokka-mini-web/` | Slim Q4 + Pokka Vocos Q8 | **103 MB** | Top **15** | Pure-Rust CPU (`10.5× RT`) & browser WASM/WebGPU (`2.5× RT`) bundle |
| `pokka-pytorch/` | PyTorch FP32 | **1.6 GB** | All **25** | CUDA/CPU inference, fine-tuning, custom export |
| `pokka-mini-pytorch/` | PyTorch FP32 | **423 MB** | Top **15** | Lightweight PyTorch / custom export |
| `pokka-vocos/` | PyTorch FP32 | **109 MB** | Universal | Standalone streaming Pokka Vocos vocoder for 32-dim Mimi latents |
| `voices/` | `.safetensors` | **364 KB** | All **25** | All 40 studio voice presets + `voices.json` + attribution |
| `frontend/` | Tokenizer + dicts | **9.0 MB** | All **25** | Shared tokenizer, pin metadata, and phonetic dictionaries |

## Benchmarks at a Glance (Apple M4 Pro)

| Model | Size | Languages | Voice Cloning | M4 TTFA (`3-sent`) | M4 Speed | EN Studio (`N=50`) WER / UTMOS | Seed-TTS-Eval (`200+200`) EN WER / WavLM SIM | MiniMax Shared-14 (`N=700`) Macro Error |
|---|---:|---:|:---:|---:|---:|---:|---:|---:|
| **Pokka** | 376 MB | **25** | **Yes** | **50.7 ms** | **21.6× RT** | 1.44% *(0.54% prose)* / **4.236** | 2.47% / **0.9140** | **3.97%** |
| **Pokka Mini** | **196 MB** | **15** | **Yes** | **19.5 ms** | **43.8× RT** | 1.32% *(0.40% prose)* / 3.877 | **1.35%** / 0.8981 | **4.67%** |
| **Kokoro-82M (MLX BF16)** | 169 MB | 8 | No | 532.8 ms | 32.5× RT | **0.84%** *(0.67% prose)* / **4.398** | 1.91% / N/A | N/A *(8 langs)* |

See **[`docs/benchmarks.md`](docs/benchmarks.md)** for full 21-language MiniMax (`N=50/lang`), Seed-TTS-Eval (`200 EN + 200 ZH`), Rust CPU (`10.5× RT`) / WASM SIMD128 (`2.5× RT`), and Pokka Vocos shootouts.

**Languages:**
- **Shared 15 (Pokka + Pokka Mini):** `en` (`en-US`, `en-GB`, `en-AU`), `es`, `fr`, `de`, `it`, `pt` (`pt-BR`, `pt-PT`), `ru`, `ar` (`ar-MSA`, `ar-EG`, `ar-LEV`, `ar-GLF`, `ar-MAG`), `zh`, `ja`, `ko`, `hi`, `cs`, `uk`, `fa`.
- **Pokka-Only 10:** `tr`, `id`, `pl`, `nl`, `vi`, `yue`, `sv`, `ur`, `th`, `bn`.

## Repository Layout

```text
pokka/           # Installable library: inference (MLX), multilingual frontend, vocoder, data, train_lib
rust/            # Pure-Rust CPU (pokka-rs) & browser WASM/WebGPU (pokka-wasm) runtimes
training/        # Stage 1–2A pretraining, dataset consolidation, YAML configs, Slurm scripts
post-training/   # Annealing, CFG sweep, B=1 & Mini distillation, voice optimization, MLX & HF export
tests/           # Unit, PyTorch/MLX parity, frontend, vocoder, and consolidation tests
docs/            # Architecture, benchmarks, training guide, voice cast & attributions
```

## Documentation

- **[Architecture](docs/architecture.md)** — Pokka (421M), Pokka Mini (91M backbone), Prefix-LM + LSD flow head, Pokka Vocos, and unified multilingual frontend.
- **[Benchmarks](docs/benchmarks.md)** — M4 Pro MLX latency/throughput, Seed-TTS-Eval, MiniMax 21-language eval, Rust/WASM speed, and Pokka Vocos shootouts.
- **[Training & Export Guide](docs/training.md)** — Full 6-stage training, clean-data annealing, `B=1` & Mini distillation, Pokka Vocos training, soft-prompt voice optimization, and custom MLX export.
- **[Voice Cast & Licensing](docs/voices.md)** — Complete 40-voice studio preset table, scores, and attributions ([`docs/voice-attribution.md`](docs/voice-attribution.md)).

## License

Model weights and code are released under **[Apache-2.0](LICENSE)**. Built on [Kyutai Mimi](https://huggingface.co/kyutai/mimi) (`CC-BY-4.0`), with strictly permissive (`CC0-1.0` / `CC-BY-4.0` / `Apache-2.0` / `MIT`) frontend assets and studio voice presets.
