# `pokka-rs` — Portable Pure-Rust CPU, WASM SIMD128 & WebGPU Runtime for Pokka v5

Zero PyTorch, zero MLX, zero ONNX Runtime. One pure-Rust workspace targeting:

- **Native CPU (`pokka-core` / `pokka-cli`):** Fused `Q4_64` & `Q8_64` GEMV/GEMM kernels with explicit **ARM64 NEON**, **x86_64 AVX2+FMA**, **WASM SIMD128**, and Rayon multi-core threading.
- **Python Extension (`pokka-py` / `import pokka_rs`):** PyO3 bindings with GIL release (`allow_threads`) and zero-dependency pure-Rust v5 frontend (ByteLevel BPE + EN/FR/RU/KO G2P + text normalizer).
- **Browser WASM + WebGPU (`pokka-wasm`):** `410 KB` gzipped `.wasm` binary with `simd128` CPU streaming (`>2× RT` single-threaded, no COOP/COEP headers) + `wgpu` WGSL WebGPU compute shaders (`AudioWorklet` streaming demo in `pokka-wasm/web/`).
- **Universal GPU (`wgpu-gpu` / `wgpu-web`):** Single-`CommandEncoder` B=1 decode step (all 12L/28L transformer layers + KV cache + 50% Partial RoPE + Value Residual + GQA SDPA + SwiGLU + fused 1-step `flow_net`) across Metal, Vulkan, DX12, and browser WebGPU.

## Quickstart

### 1. Export a Slim Browser/Edge Bundle (`~103 MB` for Mini-12L)
```bash
python post-training/export_web_bundle.py \
  outputs/pokka-mini-v5-12l-mlx-q4 \
  outputs/pokka-mini-v5-12l-web
```

### 2. Native CLI (CPU & `wgpu` GPU)
```bash
cd rust
cargo build --release -p pokka-cli
./target/release/pokka-cli ../outputs/pokka-mini-v5-12l-web "11968,12089,12033" --voice en-us-f --out out.wav
# Add --gpu to run on Metal / Vulkan / DX12 via wgpu:
./target/release/pokka-cli ../outputs/pokka-mini-v5-12l-web "11968,12089,12033" --voice en-us-f --gpu
```

### 3. Python Extension (`pokka_rs`)
```bash
cd rust
PYO3_PYTHON=../.venv/bin/python \
RUSTFLAGS="-C link-arg=-undefined -C link-arg=dynamic_lookup" \
cargo build --release -p pokka-py
cp target/release/libpokka_rs.dylib ../.venv/lib/python3.12/site-packages/pokka_rs.so
```
```python
import pokka_rs
eng = pokka_rs.PokkaEngine("outputs/pokka-mini-v5-12l-web")
wav, stats = eng.generate("Hello from pure Rust!", lang="en", variety="en-US")
```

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
