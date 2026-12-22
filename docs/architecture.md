# Architecture

**Pokka 1.0** operates directly on continuous 32-dim [Kyutai Mimi](https://huggingface.co/kyutai/mimi) audio latents (`12.5 Hz`, `80 ms/frame`, `24 kHz`), pairing an autoregressive Prefix-LM + Flow Matching backbone with a fast streaming **Pokka Vocos** waveform decoder inside a single unified **Rust runtime** (`pokka-core`: Metal, WebGPU, CPU SIMD, and browser WASM).

## Pokka (421M)

Config: `training/configs/model_421m_v51.yaml`

- **Transformer Backbone:** 28 layers, `d_model=1024`, 16Q / 4KV Grouped-Query Attention (`head_dim=64`), SwiGLU (`dim_feedforward=3072`), RMSNorm, QK-Norm, Gated Attention, Value Residual.
- **Full RoPE:** `rotary_dim_fraction=1.0` across all 64 dimensions per attention head for sharp alignment and reliable EOS stopping across short and multi-sentence multilingual utterances.
- **4-Norm Gemma-3 Sandwich Blocks:** `norm1`, `norm1_post`, `norm2`, `norm2_post` around attention and FFN sublayers.
- **Prefix-LM Attention:** `[BOS_v, voice_latents, text_tokens]` attend bidirectionally; `x_bos` (step 0) and generated audio frames are strictly causal.
- **Flow Head & EOS:** 6-layer `d=768` Lagrangian Self-Distillation (LSD) flow matching head (`lsd_decode_steps=1` single-step sampling) + linear EOS head, `B=1` CFG-distilled from the `cfg=1.7` annealed teacher.

## Pokka Mini (91M)

91M backbone, 120M with the vocoder. Config: `training/configs/model_mini_12l_native_v2.yaml`

- **Native Architecture:** 12 layers, `d_model=640`, 10Q / 2KV GQA (`head_dim=64`), SwiGLU (`dim_feedforward=1920`), 4-norm sandwich blocks, **Full RoPE (`rotary_dim_fraction=1.0`)**, Prefix-LM.
- **Direct Flow Head (`z_dim=null`):** Trained natively from scratch over the Shared-15 languages with its own `d=640`-conditioned 6-layer `d=768` LSD flow head and EOS head, then `B=1` CFG-distilled at `cfg=1.9`.

## Pokka Vocos

Code: `pokka/vocoder/`, `rust/pokka-core/src/vocos.rs`

- **Generator:** 10 ConvNeXt blocks (`dim=640`, `mult=3`, `kernel_size=7`, `upsample_factor=8`, `n_fft=960`, `hop_length=240`, `24 kHz`).
- **Bounded Lookahead (`2` Mimi frames = `160 ms`):** `pre_right_pad=1`, `block_right_pads=[1,1,1,1,1,1,0,0,0,0]`, `istft_lookahead_hops=2`.
- **Exact Streaming Parity:** Primed streaming (`prime = lookahead + 1`) matches offline decoding to `1.22e-05` max absolute error in FP32.
- **Quantization & Speed:** `Q8` (`group_size=64`) runs at **`0.21 ms/frame`** (`832 µs` per 4-frame chunk) on M4 Pro Metal with `<= 0.002` UTMOS difference vs FP32.

## Rust runtime

Code: `rust/`

- **Single weight format across every platform:** Pure-NumPy/PyTorch Q8 (or optional Q4) `model.safetensors` bundles run directly on:
  - **Apple Silicon Metal (`metal_backend/`):** Vectorized 8B/16B Q8 decode GEMV, double-buffered fused RMSNorm+Q8, upload-time `Q8_16` FlowNet + fused `flow_norm` (`142 µs/frame`), fused prefill `up+swiglu` (9–20% faster than Apple MPS FP16 at `M=164`), GPU Mimi voice encoding (`7.6 ms`), and `BK=64` Q8 Vocos.
  - **WebGPU (`wgpu_backend/`):** Cross-platform GPU inference for desktop and browser.
  - **CPU SIMD (`pokka-core`):** NEON/AVX2 Q8/Q4 kernels running Pokka Mini at **`39.7× RT`** and Pokka at **`9.7× RT`** on M4 Pro CPU.
  - **Browser WASM (`pokka-wasm`):** `143 MB` slim bundle (`pokka-mini-web`) with zero server calls.

## Text processing

Code: `pokka/frontend/`, `rust/pokka-core/src/{frontend,normalizer,pos_tagger}.rs`

- **Vocabulary:** `12,160` tokens (`tokenizer-v5.json`), verified against `frontend-pin.json`.
- **Normalizer (`NORMALIZER_VERSION = "5.0.2"`):** Deterministic rule-based expansion of numbers, decimals, currencies, percentages, dates, context-gated calendar abbreviations (`Mon, Oct. 15, 2026`, `Mon–Fri`), alphanumeric unit codes (`Suite 402B`), acronyms, and abbreviations — bit-exact between Python and Rust.
- **English POS Heteronym Tagger (`en_pos.bin.gz`, `1.29 MB`):** Pure-Rust and pure-Python Averaged Perceptron tagger distilled from MIT-licensed `spaCy en_core_web_sm` (`97.31%` dev POS, `98.90%` on 731 Misaki heteronyms like *read*, *live*, *lead*, *wound*, *close*, *tear*, *record*, *Polish*/*polish*). Zero runtime dependencies and `0.005 ms` Rust overhead (`0 ms` lazy-skip when no heteronym appears).
- **Language-Specific Phonetics & Stress (zero GPL):**
  - English (`en-US`, `en-GB`, `en-AU`) & French IPA phoneme tokens (`<en:*>`, `<fr:*>`).
  - Russian lexical stress marking.
  - Arabic MSA vocalization + dialect variety tags (`ar-MSA`, `ar-EG`, `ar-LEV`, `ar-GLF`, `ar-MAG`).
  - CJK G2P (`<zh:*>`, `<ja:*>`, `<ko:*>`, `<yue:*>`).
- **Long-Form Chunking:** `tts.generate(...)` / `tts.stream(...)` (and `model.generate_text(...)` / `model.stream_text(...)`) split text via `split_text_for_tts(..., max_tokens=280, min_tokens_per_chunk=25)`, preserving abbreviations (`Dr.`), decimals/currency (`$1,482.50`), and multilingual punctuation (`。！？؟।`) for 0% skipped words at constant TTFA.
