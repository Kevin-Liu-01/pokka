# AGENTS.md — Pokka Agent & Contributor Guide

Repository working directory: `/Users/bgub/code/pokka` (Apple Silicon M4 Pro Mac mini; local venv `.venv/bin/python`).
Remote GPU cluster (BYU RC): `/home/bgubler7/dev/pokka-h200/pocket-tts`, accessed via `scripts/rc-ssh.sh` (ControlMaster at `/Users/bgub/.cache/pokka/rc-control`).

## Repository Layout

- `pokka/` — Installable Python package (`pip install -e .`, no `PYTHONPATH=.` needed):
  - `pokka/inference/` — MLX runtime (`mlx_model.py`, `mlx_backbone.py`, `mlx_vocos.py`, high-level `PokkaTTS` in `tts.py`)
  - `pokka/frontend/` — Self-contained v5 frontend (`frontend.py`, `normalizer.py`, `cjk.py`, `dictionaries.py`, `tokenizer-v5.json`, `frontend-pin.json`, `assets/`)
  - `pokka/vocoder/` — Causal Vocos v2 PyTorch model & dataset (`models.py`, `dataset.py`)
  - `pokka/data/` — Mmap shard cache, sampler, dataset consolidation, token overlay & accent classification
  - `pokka/train_lib/` — Pretraining, annealing, `B=1` & Mini distillation, soft-prompt voice optimization, Vocos v2 training
  - `pokka/mlx_{mini,v4,vocos}.py` — Thin backwards-compat re-exports to `pokka.inference.*`
- `training/` — Stage 1–2A pretraining & data-prep CLI scripts, YAML configs (`training/configs/`), and Slurm scripts (`training/slurm/`). *(Keep free of `__init__.py` so it never shadows `external/pocket-tts/training`.)*
- `post-training/` — Stage 2B–3 annealing, CFG sweep, distillation, voice curation/optimization, MLX bundle export, HF staging (`stage_hf_release.py`), and Slurm scripts.
- `tests/` — Full unit, PyTorch/MLX parity, frontend, vocoder v2, and consolidation test suite (run `.venv/bin/pytest -v tests/`).
- `docs/` — Single source of truth for v5 documentation (`architecture.md`, `benchmarks.md`, `training.md`, `voices.md`, `voice-attribution.md`), shared verbatim with HuggingFace `bgub/pokka`.

## Architecture Overview (Pokka v5)

Pokka v5 is a 25-language multilingual TTS family built on continuous 32-dim Mimi latents (12.5 Hz, 80 ms/frame, 24 kHz) with a **Causal Vocos v2 Q8** waveform decoder (`0.34 ms/f`, `lookahead_frames=2`):

- **Flagship 421M (`training/configs/model_421m.yaml`):** 28L × `d=1024`, 16Q/4KV GQA, SwiGLU `ff=3072`, QK-Norm, Gated Attention, Value Residual, **50% Partial RoPE** (`rotary_dim_fraction=0.5`, rotating dims `0:32` of `head_dim=64`), **4-norm Gemma-3 sandwich blocks** (`norm1_post`, `norm2_post`), **Prefix-LM** (`[BOS_v, voice, text]` bidirectional; `x_bos` + audio strictly causal), `12,160`-token unified v5 vocabulary, 6-layer `d=768` LSD flow head.
- **Pokka-Mini v5 (`12L` & `8L`, `training/configs/model_mini_{12l,8l}.yaml`):** `d=640`, 10Q/2KV, `ff=1920`, basis-aligned `z_proj (640 -> 1024)` into frozen v5 `flow_net` & `out_eos`, distilled from `v5-anneal` (`B=2, cfg*`) into single-pass `B=1` over the Shared-15 languages.
- **Unified v5 Frontend (`pokka/frontend/`):** Deterministic EN (`en-US`/`en-GB`/`en-AU`) & FR IPA phonemes (`<en:*>`, `<fr:*>`), RU lexical stress, AR-MSA vocalization + dialects, CJK G2P (`<zh:*>`, `<ja:*>`, `<ko:*>`, `<yue:*>`), and rule-based text normalization (`NORMALIZER_VERSION = "5.0.2"`).

## Critical Inference Rules (MLX)

1. **Always use sentence-chunked synthesis for long text (`PokkaTTS.generate` / `stream`, or `model.generate_text` / `stream_text`):**
   - Passing `> 400–600` text tokens in a single unchunked `generate()` call risks skipping words near the start of Sentence 1.
   - `split_text_for_tts(..., max_tokens=280)` protects abbreviations (`Dr.`), decimals/currency (`$1,482.50`), and multilingual punctuation (`。！？؟।`) for 0% skipped words and constant low TTFA.
2. **Prefix-LM invariant:** `x_bos` (step 0) is ALWAYS in the **causal audio region**, never inside the bidirectional prefix.
3. **Optimal M4 Pro settings:** `mode="q4"`, `mimi_fp16=True`, `flow_fp16=False` (fp32 `flow_net` is both cleaner and faster than fp16 on M4 Pro), `vocos_mode="q8"`, `drop_mimi_decoder=True`, and `mimi_chunk_frames=4`.
4. **Self-contained MLX bundle export:** Use `post-training/export_mlx_bundle.py` (wraps `save_mini_mlx_package` / `load_mini_mlx_package`).

## Canonical Local & RC Assets

- **Canonical Vocoder (Vocos v2 Stage 2 10k EMA):** `outputs/pokka-v5-vocoder-v2/vocos-v2-best.safetensors`
- **Staged Unified HF Release (`bgub/pokka`):** `outputs/hf-release-pokka/` (built via `post-training/stage_hf_release.py`)
- **Permanent Consolidated v5 Dataset (RC, no autodelete):** `/home/bgubler7/pokka-dataset-v5/` (`114.34 GiB`, 100 balanced `fp16` shards, `14,481,527` clips / 26,870 hrs)

## BYU RC & Repo Conventions

- **Partitions & NCCL:**
  - `4× B200`: `--account=ca65 --partition=cs3 --qos=cs --gpus=b200:4`
  - `4× H200`: `--account=ca65 --partition=m13h --qos=gpu --gpus=h200:4` — **always** export `NCCL_IB_DISABLE=1 NCCL_NVLS_ENABLE=0` on `m13h`.
  - CPU jobs: `--account=ca65 --partition=m9,m12,m8`.
- **Login-node CPU tests on RC:** Always pass `CUDA_VISIBLE_DEVICES=""` when running `pytest` on a login node.
- **Read-only preservation:** Never edit local `rc/multilingual_v4/`, `runs/rc-multilingual25-v4*`, or `rc/pokka_v5_vocoder/`.
- **Git sub-repos:** `external/*` and `vendor/*` are gitignored separate git repos — run git commands inside the specific repo you modify.

## Verification

```bash
.venv/bin/pytest -v tests/
```
