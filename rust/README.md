# `pokka-rs` — CPU, Metal, WASM SIMD128 & WebGPU Runtimes for Pokka 1.0

Zero PyTorch, zero MLX, zero ONNX Runtime. One Rust workspace with these backends:

- **Native CPU (`pokka-core` / `pokka-cli`):** Fused `Q4_64` & `Q8_64` GEMV/GEMM kernels with explicit **ARM64 NEON**, **x86_64 AVX2+FMA**, **WASM SIMD128**, and a lightweight internal thread pool (`39.7× RT` Mini / `9.7× RT` Flagship on M4 Pro).
- **Python extension (`pokka-py`):** PyO3 bindings for text processing (including the pure-Rust `en_pos.bin.gz` English POS heteronym tagger), audio trimming, fades, Mimi encoding and CPU/GPU inference. The Python package loads `pokka._native` and keeps `import pokka_rs` for compatibility.
- **Browser WASM + WebGPU (`pokka-wasm`):** `simd128` CPU streaming (`>2× RT` single-threaded, no COOP/COEP headers) + `wgpu` WGSL WebGPU compute shaders (`AudioWorklet` streaming demo in `pokka-wasm/web/`).
- **Native Metal** on Apple Silicon uses vectorized 8B/16B Q8/Q4 decode GEMVs, FP16 transformer activations and KV caches, upload-time `Q8_16` FlowNet with FP32 activations/modulation, SIMD-group fused prefill `up+swiglu`, GPU Mimi voice encoding (`7.6 ms`), and `BK=64` GPU Pokka Vocos + 960-point inverse FFT (`75.4× RT` Mini / `24.6× RT` Flagship on M4 Pro).
- **Portable GPU (`wgpu-gpu` / `wgpu-web`)** runs speaker projection, prefix attention, autoregressive decoding and streaming Vocos on the GPU. Native and browser builds share the same Rust driver and WGSL shaders.

## Quickstart

### 1. Export a Slim Browser/Edge Bundle (`~143 MB` for Pokka Mini)
```bash
python post-training/export_web_bundle.py \
  --checkpoint outputs/hf-release-pokka-1.0/pokka-mini-pytorch/model.safetensors \
  --vocos outputs/hf-release-pokka-1.0/pokka-vocos/pokka-vocos.safetensors \
  --voices-dir outputs/hf-release-pokka-1.0/voices \
  --all-dicts \
  --out-dir outputs/hf-release-pokka-1.0/pokka-mini-web
```

### 2. Native CLI (CPU, Metal and wgpu)
```bash
cd rust
cargo build --release -p pokka-cli
./target/release/pokka-cli ../outputs/hf-release-pokka-1.0/pokka-mini-q8 "11968,12089,12033" --voice en-us-f --out out.wav
# Prefer native Metal on Apple Silicon and use wgpu elsewhere.
./target/release/pokka-cli ../outputs/hf-release-pokka-1.0/pokka-mini-q8 "11968,12089,12033" --voice en-us-f --gpu
```

`--gpu` tries native Metal on Apple Silicon and falls back to wgpu if initialization fails. Use `--metal` to require the native kernels or `--wgpu` to force the portable path. Without these flags the CLI uses CPU inference. Metal shader sources are embedded into the binary and compiled by the device at initialization. The Python backend selection is unchanged.

Both paths keep the prefix KV cache and generated latents on the device. The first batch covers Vocos lookahead. Subsequent batches contain up to eight frames (four by default). For native Metal, reuse a `pokka_core::MetalEngine` per stream. Its `stream_tokens` method takes the same sentence, voice and generation inputs as the model's CPU method. The engine owns two output slots. It prepares the next command buffers during decoding, checks EOS while the GPU synthesizes audio, then submits the next batch before delivering PCM. The tail is reconstructed from the accepted frames with zero padding. The callback borrows each output slice until it returns.

The CLI reports wall-clock time to first PCM and total time for all engines. Native Metal per-stage times measure GPU command execution. The portable engine includes host synchronization in its stage timings.

#### Check accuracy and speed

From the repository root, with a GPU and local release bundles, run the hardware tests against each model. They compare PCM with Rust CPU, check chunk sizes and EOS inside a batch, and repeat synthesis on the same engine. On Apple Silicon the filter includes both native Metal and wgpu.

```bash
for model in pokka-mini pokka; do
  POKKA_GPU_BUNDLE="$PWD/outputs/hf-release-pokka/$model-mlx-q4" \
    cargo test --release --manifest-path rust/Cargo.toml -p pokka-core \
    --features wgpu-gpu stream_parity -- --ignored --test-threads=1
done
```

On Apple Silicon with MLX installed, build the release CLI above and compare warm streaming on native Metal, wgpu and MLX. Add `--baseline /path/to/previous/pokka-cli` to measure a previous build alongside it.

```bash
.venv/bin/python rust/pokka-cli/bench_gpu.py outputs/hf-release-pokka
```

The harness reports median time to first PCM, streaming speed relative to real time, and generated duration. It uses the same Q4 bundles, token IDs, voice, four-frame chunks and noise vectors across the runtimes. It excludes model loading, tokenization and silence trimming. Small numerical differences can change the end-of-speech frame.

For stage timings, run the ignored `metal_stage_profile` test with the same bundle and flags. This test samples GPU timestamp counters around separate transformer and flow encoders. Production packs both stages together.

#### Public streaming and quality evaluation

From the project root, run each model and backend in a fresh Python process while the GPU is otherwise idle. The streaming probe includes frontend processing and uses the language fixtures, with one warmup and three timed streams per prompt.

```bash
for model in mini pokka; do
  for backend in mlx metal; do
    /usr/bin/time -l .venv/bin/python post-training/bench_streaming.py "$backend" "$model"
  done
done
```

On the M4 Pro, the median across 15 Mini language prompts was 11.5 ms to first audio at 51.3× real time with Metal and 12.3 ms at 48.5× with MLX. Across 25 full-model prompts it was 43.9 ms at 24.3× with Metal and 44.6 ms at 24.2× with MLX. These measurements use one prompt per language. The separate fixed-noise benchmark still favored MLX on the longer full-model prompt.

For the larger quality comparison, the local release manifests, reference audio and scoring scripts must be available in `outputs/v5-release-benchmarks`. Install the MLX extra for the reference run. The scorer expects Whisper in `.venv-asr` and the release UTMOS and WavLM dependencies in `.venv`. Use a fresh output directory after changing the model or kernels. Completed manifests and scores are reused.

```bash
.venv/bin/python post-training/bench_runtime_parity.py mlx
.venv/bin/python post-training/bench_runtime_parity.py metal
.venv/bin/python post-training/score_runtime_parity.py
```

The Rust runtimes now draw one Threefry noise vector per frame, using the same key progression as MLX. Existing Rust seeds produce different samples than the former xorshift generator. Floating-point differences can still change the generated speech and stopping point.

### 3. Python extension

Build from the repository root with Rust and Python 3.12+. Reinstall after Rust changes.

```bash
python -m pip install -e .
python -m pytest -q tests/test_shared_runtime.py
```

```python
from pokka import PokkaTTS

tts = PokkaTTS.from_pretrained("bgub/pokka", variant="mini", backend="cpu")
wav, stats = tts.generate("Hello from Rust.", lang="en", variety="en-US")
```

Python defaults to `backend="auto"`. It tries native Metal on Apple Silicon, a hardware wgpu device, then CPU. Explicit backend requests fail if unavailable. GPU engines own one stream at a time. Closing an iterator cancels generation before the next stream can reuse the cache. Synthesis and reference encoding release the GIL.

On Apple Silicon, the Metal backend runs Mimi voice encoding on the GPU (`~7.6 ms`). CPU and WebGPU use the portable CPU encoder. Full Q8 bundles include the Mimi encoder; `pokka-mini-web` omits it.

The frontend loads pinned tokenizer and dictionary assets. Mandarin and Cantonese fallback readings are compiled from the tables in [pokka-core/data](pokka-core/data). The regeneration script names the source versions. Mandarin uses the bundle’s phrase overrides when present. Japanese requires a contextual reading provider. Python supplies Open JTalk via `pyopenjtalk-plus`. Standalone Rust hosts can call `encode_japanese` with a provider. Without one, the default Rust and browser text paths encode Japanese literally.

The wheel workflow builds CPython 3.12+ stable-ABI artifacts for macOS arm64, Linux x86-64 and Windows x86-64. It uploads workflow artifacts only.

### 4. Browser WASM SIMD128 + WebGPU Demo
```bash
cd rust
RUSTFLAGS="-C target-feature=+simd128" \
cargo build --release --target wasm32-unknown-unknown -p pokka-wasm
wasm-bindgen target/wasm32-unknown-unknown/release/pokka_wasm.wasm \
  --target web --out-dir pokka-wasm/web/pkg

# Symlink the slim web bundle and serve locally:
ln -sfn ../../../outputs/pokka-mini-v5-12l-web pokka-wasm/web/bundle
python3 -m http.server 8080 --directory pokka-wasm/web
# Open http://localhost:8080
```
