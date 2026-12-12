# AGENTS.md — Pokka Agent & Contributor Guide

Local Python environment: `.venv/bin/python` (installed editable via `pip install -e .`).

## Repository Layout

- `pokka/` — Installable Python package (`pip install -e .`, no `PYTHONPATH=.` needed):
  - `pokka/inference/` — MLX runtime (`mlx_model.py`, `mlx_backbone.py`, `mlx_vocos.py`, high-level `PokkaTTS` in `tts.py`)
  - `pokka/frontend/` — Self-contained multilingual frontend (`frontend.py`, `normalizer.py`, `cjk.py`, `dictionaries.py`, `tokenizer-v5.json`, `frontend-pin.json`, `assets/`)
  - `pokka/vocoder/` — Pokka Vocos PyTorch model & dataset (`models.py`, `dataset.py`)
  - `pokka/data/` — Mmap shard cache, sampler, dataset consolidation, token overlay & accent classification
  - `pokka/train_lib/` — Pretraining, annealing, `B=1` & Mini distillation, soft-prompt voice optimization, Vocos training
  - `pokka/mlx_{mini,v4,vocos}.py` — Thin backwards-compat re-exports to `pokka.inference.*`
- `rust/` — Pure-Rust CPU (`pokka-rs`), PyO3 bindings (`pokka-py`), and browser WASM/WebGPU (`pokka-wasm`) runtimes.
- `training/` — Stage 1–2A pretraining & data-prep CLI scripts, YAML configs (`training/configs/`), and Slurm templates (`training/slurm/`). *(Keep free of `__init__.py` so it never shadows `external/pocket-tts/training`.)*
- `post-training/` — Stage 2B–3 annealing, CFG sweep, distillation, voice curation/optimization, MLX bundle export, HF staging (`stage_hf_release.py`), and Slurm templates.
- `tests/` — Full unit, PyTorch/MLX parity, frontend, vocoder, Rust, and consolidation test suite (run `.venv/bin/pytest -v tests/`).
- `docs/` — Single source of truth for Pokka 1.0 documentation (`architecture.md`, `benchmarks.md`, `training.md`, `voices.md`, `voice-attribution.md`), shared verbatim with HuggingFace `bgub/pokka`.

## Architecture Overview (Pokka 1.0)

Pokka 1.0 is a 25-language multilingual TTS family built on continuous 32-dim Mimi latents (12.5 Hz, 80 ms/frame, 24 kHz) with a **Pokka Vocos Q8** waveform decoder (`0.34 ms/f`, `lookahead_frames=2`):

- **Pokka (`421M`, `training/configs/model_421m.yaml`):** 28L × `d=1024`, 16Q/4KV GQA, SwiGLU `ff=3072`, QK-Norm, Gated Attention, Value Residual, **50% Partial RoPE** (`rotary_dim_fraction=0.5`, rotating dims `0:32` of `head_dim=64`), **4-norm Gemma-3 sandwich blocks** (`norm1_post`, `norm2_post`), **Prefix-LM** (`[BOS_v, voice, text]` bidirectional; `x_bos` + audio strictly causal), `12,160`-token unified vocabulary, 6-layer `d=768` LSD flow head.
- **Pokka Mini (`91M` backbone / `120M` w/ vocoder, `training/configs/model_mini_12l.yaml`):** 12L × `d=640`, 10Q/2KV, `ff=1920`, basis-aligned `z_proj (640 -> 1024)` into frozen `flow_net` & `out_eos`, distilled from the annealed teacher (`B=2, cfg*`) into single-pass `B=1` over the Shared-15 languages.
- **Unified Frontend (`pokka/frontend/`):** Deterministic EN (`en-US`/`en-GB`/`en-AU`) & FR IPA phonemes (`<en:*>`, `<fr:*>`), RU lexical stress, AR-MSA vocalization + dialects, CJK G2P (`<zh:*>`, `<ja:*>`, `<ko:*>`, `<yue:*>`), and rule-based text normalization (`NORMALIZER_VERSION = "5.0.2"`).

## Critical Inference Rules (MLX)

1. **Always use sentence-chunked synthesis for long text (`PokkaTTS.generate` / `stream`, or `model.generate_text` / `stream_text`):**
   - Passing `> 400–600` text tokens in a single unchunked `generate()` call risks skipping words near the start of Sentence 1.
   - `split_text_for_tts(..., max_tokens=280, min_tokens_per_chunk=25)` protects abbreviations (`Dr.`), decimals/currency (`$1,482.50`), and multilingual punctuation (`。！？؟।`) for clean chunk boundaries and constant low TTFA.
2. **Prefix-LM invariant:** `x_bos` (step 0) is ALWAYS in the **causal audio region**, never inside the bidirectional prefix.
3. **Optimal M4 Pro settings:** `mode="q4"`, `mimi_fp16=True`, `flow_fp16=False` (fp32 `flow_net` is both cleaner and faster than fp16 on M4 Pro), `vocos_mode="q8"`, `drop_mimi_decoder=True`, and `mimi_chunk_frames=4`.
4. **Self-contained MLX bundle export:** Use `post-training/export_mlx_bundle.py` (wraps `save_mini_mlx_package` / `load_mini_mlx_package`).

## Slurm & Repo Conventions

- **Slurm scripts:** `training/slurm/*.sbatch` and `post-training/slurm/*.sbatch` are templates; pass `--account=<account>` (or `SBATCH_ACCOUNT`) and set `POKKA_DATA_ROOT` / `POKKA_SCRATCH_ROOT` / `POKKA_REPO_ROOT` for your cluster.
- **Login-node CPU tests on GPU clusters:** Pass `CUDA_VISIBLE_DEVICES=""` when running `pytest` on a login node.
- **Git sub-repos:** `external/*` and `vendor/*` are gitignored separate git repos — run git commands inside the specific repo you modify.

## Verification

```bash
.venv/bin/pytest -v tests/
```
