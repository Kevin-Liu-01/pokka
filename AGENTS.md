# AGENTS.md — Pokka Agent & Contributor Guide

Local Python environment: `.venv/bin/python` (installed editable via `pip install -e .`).

## Repository Layout

- `pokka/` — Installable Python package (`pip install -e .`, no `PYTHONPATH=.` needed):
  - `pokka/inference/` — Unified Rust runtime wrapper (`tts.py`, `rust.py`, `synthesis.py`, `voices.py`) and pure-NumPy/PyTorch Q4/Q8 bundle exporter (`export.py`)
  - `pokka/frontend/` — Self-contained multilingual frontend (`frontend.py`, `normalizer.py`, `pos_tagger.py`, `cjk.py`, `dictionaries.py`, `tokenizer-v5.json`, `frontend-pin.json`, `assets/` incl. `en_pos.bin.gz`)
  - `pokka/vocoder/` — Pokka Vocos PyTorch model & dataset (`models.py`, `dataset.py`)
  - `pokka/data/` — Mmap shard cache, sampler, dataset consolidation, v5.2 data controls (`data_controls_v52.py`), token overlay & accent classification
  - `pokka/train_lib/` — Pretraining, annealing, `B=1` & Mini distillation, soft-prompt voice optimization, Vocos training
- `rust/` — Unified Rust Metal, WebGPU, CPU (`pokka-core`), CLI (`pokka-cli`), PyO3 bindings (`pokka-py` / `pokka._native`), and browser WASM (`pokka-wasm`) runtimes.
- `training/` — Stage 1–2A pretraining & data-prep CLI scripts, YAML configs (`training/configs/`), and Slurm templates (`training/slurm/`). *(Keep free of `__init__.py` so it never shadows `external/pocket-tts/training`.)*
- `post-training/` — Stage 2B–3 annealing, CFG sweep, `B=1` distillation, Vocos training, English POS tagger builder (`build_en_pos_tagger.py`), voice curation/optimization, bundle export (`export_bundle.py`, `export_web_bundle.py`), HF staging (`stage_hf_release.py`), and Slurm templates.
- `tests/` — Full unit, bundle export, frontend/POS heteronym, vocoder, Rust, and consolidation test suite (run `.venv/bin/pytest -v tests/`).
- `docs/` — Single source of truth for Pokka 1.0 documentation (`getting-started.md`, `python.md`, `cli.md`, `languages.md`, `architecture.md`, `benchmarks.md`, `training.md`, `voices.md`, `voice-attribution.md`), shared verbatim with HuggingFace `bgub/pokka`. `site/scripts/docs.mjs` renders them at pokka.bgub.dev/docs.

## Architecture Overview (Pokka 1.0)

Pokka 1.0 is a 25-language multilingual TTS family built on continuous 32-dim Mimi latents (12.5 Hz, 80 ms/frame, 24 kHz) with a **Pokka Vocos Q8** waveform decoder (`0.21 ms/f` on Metal `c=4`, `lookahead_frames=2`):

- **Pokka (`421M`, `training/configs/model_421m_v51.yaml`):** 28L × `d=1024`, 16Q/4KV GQA, SwiGLU `ff=3072`, QK-Norm, Gated Attention, Value Residual, **Full RoPE** (`rotary_dim_fraction=1.0`), **4-norm Gemma-3 sandwich blocks** (`norm1_post`, `norm2_post`), **Prefix-LM** (`[BOS_v, voice, text]` bidirectional; `x_bos` + audio strictly causal), `12,160`-token unified vocabulary, 6-layer `d=768` LSD flow head, `B=1` distilled at `cfg=1.7`.
- **Pokka Mini (`91M` backbone / `120M` w/ vocoder, `training/configs/model_mini_12l_native_v2.yaml`):** Native 12L × `d=640`, 10Q/2KV, `ff=1920`, Full RoPE (`rotary_dim_fraction=1.0`), trained from scratch over Shared-15 (`z_dim=null`, direct `d=640` into `flow_net` & `out_eos`), `B=1` distilled at `cfg=1.9`. *(Legacy `rotary_dim_fraction=0.5` and `z_dim=1024` bundles remain supported.)*
- **Unified Frontend (`pokka/frontend/` & `rust/pokka-core/src/{frontend,normalizer,pos_tagger}.rs`):** Deterministic EN (`en-US`/`en-GB`/`en-AU`) & FR IPA phonemes (`<en:*>`, `<fr:*>`), `1.29 MB` pure-Rust/Python Averaged Perceptron English POS tagger (`en_pos.bin.gz`, 731 Misaki heteronyms), RU lexical stress, AR-MSA vocalization + dialects, CJK G2P (`<zh:*>`, `<ja:*>`, `<ko:*>`, `<yue:*>`), and rule-based text normalization (`NORMALIZER_VERSION = "5.0.2"`).

## Critical Inference Rules (Rust `pokka._native`)

1. **Always use sentence-chunked synthesis for long text (`PokkaTTS.generate` / `stream`, or `model.generate_text` / `stream_text`):**
   - Passing `> 400–600` text tokens in a single unchunked `generate()` call risks skipping words near the start of Sentence 1.
   - `split_text_for_tts(..., max_tokens=280, min_tokens_per_chunk=25)` protects abbreviations (`Dr.`), decimals/currency (`$1,482.50`), and multilingual punctuation (`。！？؟।`) for clean chunk boundaries and constant low TTFA.
2. **Prefix-LM invariant:** `x_bos` (step 0) is ALWAYS in the **causal audio region**, never inside the bidirectional prefix.
3. **Optimal bundle settings (Pokka 1.0):** `mode="q8"` for both Flagship (`pokka-q8`, `497 MB`) and Pokka Mini (`pokka-mini-q8`, `162 MB`), `mimi_fp16=True`, pre-fused `Q8_64` `flow_net` (default `flow_mode="q8"` for quantized modes; `flow_mode="fp32"` opt-in), `vocos_mode="q8"`, `drop_mimi_decoder=True`, and `mimi_chunk_frames=4`. Optional `mode="q4"` Flagship export (`312 MB`) remains supported via `post-training/export_bundle.py`.
4. **Self-contained bundle export:** Use `post-training/export_bundle.py` (wraps `pokka.inference.export.export_bundle`; pure NumPy/PyTorch, zero MLX dependency) and `post-training/export_web_bundle.py` for the slim WebGPU/WASM bundle.

## Slurm & Repo Conventions

- **Slurm scripts:** `training/slurm/*.sbatch` and `post-training/slurm/*.sbatch` are templates; pass `--account=<account>` (or `SBATCH_ACCOUNT`) and set `POKKA_DATA_ROOT` / `POKKA_SCRATCH_ROOT` / `POKKA_REPO_ROOT` for your cluster.
- **Login-node CPU tests on GPU clusters:** Pass `CUDA_VISIBLE_DEVICES=""` when running `pytest` on a login node.
- **Git sub-repos:** `external/*` and `vendor/*` are gitignored separate git repos — run git commands inside the specific repo you modify.

## Verification

```bash
.venv/bin/pytest -v tests/
```
