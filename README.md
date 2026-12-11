# Pokka v5

**Pokka v5** is a compact, fast, streaming multilingual text-to-speech family covering **25 languages** with **zero-shot voice cloning** and **40 built-in studio voices**.

It comes in two sizes — **Pokka v5 421M** (all 25 languages, `376 MB` MLX Q4) and **Pokka-Mini v5 12L** (top 15 languages, `196 MB` MLX Q4) — along with canonical **PyTorch FP32** checkpoints and a standalone streaming **Causal Vocos v2** vocoder for Kyutai Mimi latents on HuggingFace ([`bgub/pokka`](https://huggingface.co/bgub/pokka)).

## Why use Pokka v5?

- **Lightweight & self-contained:** `196 MB` (Mini) or `376 MB` (Flagship) on disk includes the quantized transformer, FP32 flow head, Q8 Causal Vocos v2 vocoder, Mimi voice encoder, tokenizer, pronunciation dictionaries, and built-in studio voices. Zero cloud calls, zero PyTorch dependency for MLX inference.
- **Very fast with low-latency streaming:** On an Apple Silicon M4 Pro, **Mini 12L runs at ~36× real-time (`~12 ms` TTFA)** and **Flagship 421M runs at ~20× real-time (`~30 ms` TTFA)**, streaming 24 kHz audio as it generates.
- **Multilingual with clean pronunciation:** 25 languages (including `en-US` / `en-GB` / `en-AU`, `pt-BR` / `pt-PT`, and 5 Arabic varieties) backed by a lightweight, zero-GPL text normalizer and phonetic/stress frontend (handles numbers, currencies, abbreviations, and tricky English/French/Russian/CJK words cleanly).
- **Zero-shot voice cloning + 40 permissive studio voices:** Clone any voice from a 5-second clip (including cross-lingually), or pick from 40 pre-encoded `~8 KB` studio presets licensed strictly under `CC0-1.0`, `CC-BY-4.0`, and `Apache-2.0`.

## Where it doesn't try to compete

Pokka v5 is built for **fast, clean, everyday local speech** — reading articles/books, voice assistants, accessibility, and on-device apps. It is **not** trying to compete with frontier multi-billion-parameter cloud or voice-acting models on:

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

# Downloads just pokka-v5-421m-mlx-q4/ (376 MB); use variant="mini" for 196 MB (~36x RT)
tts = PokkaTTS.from_pretrained("bgub/pokka", variant="flagship")

# Use a built-in studio voice (by ID, language, or variety like "en-GB" / "en-AU")
wav, info = tts.generate(
    "In 2026, lightweight speech models can finally run locally at real-time speed.",
    lang="en",
    voice="en-gb-m",
    variety="en-GB",
    temp=0.25,
)
sf.write("out.wav", wav, tts.SAMPLE_RATE)

# Or clone any voice from a 5-second 24 kHz wav:
# ref_wav, _ = sf.read("my_voice_24k.wav", dtype="float32")
# custom_voice = tts.encode_voice(ref_wav, max_seconds=5.0)
# wav, info = tts.generate("Hello in my cloned voice!", lang="en", voice=custom_voice)
```

Or download a bundle explicitly with `huggingface-cli`:

```bash
# Flagship 421M (25 languages, 376 MB)
huggingface-cli download bgub/pokka --include "pokka-v5-421m-mlx-q4/*" --local-dir ./weights

# Or Pokka-Mini 12L (15 languages, 196 MB, ~36x RT)
huggingface-cli download bgub/pokka --include "pokka-mini-v5-12l-mlx-q4/*" --local-dir ./weights
```

## Model Variants (`bgub/pokka`)

| Subfolder | Format | Size | Languages | Notes |
|---|---|---:|---|---|
| `pokka-v5-421m-mlx-q4/` | MLX Q4 + Vocos v2 Q8 | **376 MB** | All **25** | Best quality on Apple Silicon (`~20× RT`, `~30 ms` TTFA, 40 voices) |
| `pokka-mini-v5-12l-mlx-q4/` | MLX Q4 + Vocos v2 Q8 | **196 MB** | Top **15** | Fastest on Apple Silicon (`~36× RT`, `~12 ms` TTFA, 30 voices) |
| `pokka-v5-421m-pytorch/` | PyTorch FP32 | **1.6 GB** | All **25** | CUDA/CPU inference, fine-tuning, custom export |
| `pokka-mini-v5-12l-pytorch/` | PyTorch FP32 | **423 MB** | Top **15** | Lightweight PyTorch / custom export |
| `vocos-v2/` | PyTorch FP32 | **109 MB** | Universal | Standalone streaming Causal Vocos v2 for 32-dim Mimi latents |
| `voices/` | `.safetensors` | **364 KB** | All **25** | All 40 studio voice presets + `voices.json` + attribution |
| `frontend/` | Tokenizer + dicts | **9.0 MB** | All **25** | Shared `tokenizer-v5.json`, `frontend-pin.json`, `assets/` |

**Languages:**
- **Shared 15 (Flagship + Mini):** `en` (`en-US`, `en-GB`, `en-AU`), `es`, `fr`, `de`, `it`, `pt` (`pt-BR`, `pt-PT`), `ru`, `ar` (`ar-MSA`, `ar-EG`, `ar-LEV`, `ar-GLF`, `ar-MAG`), `zh`, `ja`, `ko`, `hi`, `cs`, `uk`, `fa`.
- **Flagship-Only 10:** `tr`, `id`, `pl`, `nl`, `vi`, `yue`, `sv`, `ur`, `th`, `bn`.

## Repository Layout

```text
pokka/           # Installable library: inference (MLX), unified v5 frontend, vocoder, data, train_lib
training/        # Stage 1–2A pretraining, dataset consolidation, YAML configs, Slurm scripts
post-training/   # Annealing, CFG sweep, B=1 & Mini distillation, voice optimization, MLX & HF export
tests/           # Unit, PyTorch/MLX parity, frontend, vocoder, and consolidation tests
docs/            # Architecture, benchmarks, training guide, voice cast & attributions
```

## Documentation

- **[Architecture](docs/architecture.md)** — Flagship 421M, Mini 12L (`z_proj`), Prefix-LM + LSD flow head, Causal Vocos v2, and unified v5 frontend.
- **[Benchmarks](docs/benchmarks.md)** — M4 Pro MLX latency/throughput and Vocos v2 vs v1 UTMOS22 shootout results.
- **[Training & Export Guide](docs/training.md)** — Full 6-stage training, clean-data annealing, `B=1` & Mini distillation, Vocos v2 training, soft-prompt voice optimization, and custom MLX export.
- **[Voice Cast & Licensing](docs/voices.md)** — Complete 40-voice studio preset table, scores, and attributions ([`docs/voice-attribution.md`](docs/voice-attribution.md)).

## License

Model weights and code are released under **[Apache-2.0](LICENSE)**. Built on [Kyutai Mimi](https://huggingface.co/kyutai/mimi) (`CC-BY-4.0`), with strictly permissive (`CC0-1.0` / `CC-BY-4.0` / `Apache-2.0` / `MIT`) frontend assets and studio voice presets.
