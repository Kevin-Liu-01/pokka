# Pokka 1.0 Training, Distillation & Export Guide

**Pokka 1.0** was trained from scratch on a 25-language corpus of pre-encoded 32-dim continuous Kyutai Mimi latents (`pokka-dataset-v52-globe`) with five data-quality controls using `4× NVIDIA H100 / H200 / B200` nodes at BYU Research Computing.

## Setup (Training & Voice Optimization)

Inference (`pip install pokka-tts`) uses the self-contained Rust runtime and needs neither PyTorch nor `pocket-tts`.

Training, distillation, Vocos training, and soft-prompt voice optimization (`post-training/optimize_voice.py`) use Pokka's fork of Kyutai's `pocket-tts` ([`bgub/pocket-tts`](https://github.com/bgub/pocket-tts), default branch `pokka`), which adds Full RoPE, 4-norm sandwich blocks, Prefix-LM attention (`_build_prefix_lm_dense_mask` / `make_prefix_lm_block_mask`), Native Mini support, and v5.2 training controls:

```bash
git clone https://github.com/bgub/pokka.git
cd pokka
git clone https://github.com/bgub/pocket-tts.git external/pocket-tts
pip install -e external/pocket-tts
pip install -e ".[train]"   # or `pip install pokka-tts torch sphn` to skip building Rust from source
```

Installing `external/pocket-tts` in editable mode (`-e`) puts both `pocket_tts` and its `training` package on `sys.path` (`pokka`'s top-level `training/` directory intentionally omits `__init__.py` so it does not shadow `external/pocket-tts/training`).

## Data-Quality Controls (`pokka/data/data_controls_v52.py`)
1. **Quiet-reference blocklist & silence-crop retry masks** (`reference_blocklist`, `reference_masks`): filters dead/near-silent voice references before batching.
2. **Per-language source rebalancing + single-speaker share caps** (`lang_source_weights`, `lang_source_max_share`): downweights noisy web corpora (`pl/yodas3`, `th/gigaspeech2`) and upweights clean studio/FLEURS-R/GLOBE-v2 data while bounding any single speaker's share.
3. **On-the-fly target edge silence trimming** (`target_trim_v52.npz`, `>=12` frames preserved): removes `-62%` dead leading/trailing silence without clipping speech (`0/60` false-clip audit).
4. **Verified exclusions** (`exclusions-tier1.jsonl`, `exclusions-wrong-script.jsonl`): removes verified loop corruptions and wrong-script transcripts.
5. **EOS calibration & Full RoPE (`rotary_dim_fraction=1.0`, `eos_pos_weight=8.0`):** stabilizes end-of-speech logits across short and multi-sentence utterances.

## Stage 1 — Pokka Vocos Streaming Vocoder (`pokka/vocoder/`, `post-training/vocos_v3/`)
- **Base + Studio Training:** `training/train_vocoder_v2.py` (`80k` base + `20k` studio polish) followed by `30k`-step studio-weighted EMA fine-tuning (`4× H100`).
- **Key recipe:** Clean-anchored two-tier + 12.5 Hz Nyquist latent jitter (matching real autoregressive TTS latent noise), high-resolution **`n_fft=4096` STFT / `2048` phase** losses, discriminator warmup, and 2-frame bounded lookahead (`160 ms`) for exact streaming parity (`1.22e-05` FP32 max abs diff) at **`0.21 ms/frame`** in Q8 on M4 Pro Metal.

## Stage 2 — Pokka (`421M`, From-Scratch)
- **Stage 2A Pretraining (`700k` steps, `4× H100`):** `training/train_v5.py` with `training/configs/pretrain_421m_v52.yaml` & `training/configs/model_421m_v51.yaml` (Muon + AdamW, `flow_batch_multiplier=4`, `frame_budget=32768`, `text_dropout=0.2`, `voice_dropout=0.1`, `input_latent_noise_std=0.15`, `eos_pos_weight=8.0`, `15%` word / `5%` sentence phonetic dropout, `20%` Arabic diacritic stripping, `15%` utterance stitching).
- **Stage 2B Clean-Data Cosine Anneal (`40k` steps):** `post-training/anneal.py` (`training/configs/anneal_421m_v52.yaml`) upsampling clean studio/audiobook sources with `voice_frames >= 40` and target long-edge exclusions (`muon_lr=0.0006`, `lr=2.5e-5`, cosine decay, `ema_decay=0.9985`).
- **Stage 2B.5 25-Language CFG Sweep:** `post-training/sweep_cfg.py` over `cfg ∈ {1.5, 1.7, 1.9, 2.1}` followed by blind A/B listening; **`cfg=1.7`** selected for the best balance of English naturalness and 25-language stability.
- **Stage 2C `B=1` CFG Self-Distillation (`30k` steps):** `post-training/distill_b1.py` distills the `B=2` (`cfg=1.7`) annealed teacher into a single-pass `B=1` (`cfg=1.0`) student with frozen `flow_net` and `out_eos`, removing the 2× CFG batch overhead at inference time.

## Stage 3 — Pokka Mini (`91M` Native, From-Scratch)
**Pokka Mini** is trained natively from scratch over the Shared-15 languages:
- **Stage 3A Pretraining (`400k` steps):** `training/train_v5.py` with `training/configs/pretrain_mini_native_v52.yaml` & `training/configs/model_mini_12l_native_v2.yaml` (`12L × d=640`, Full RoPE, `z_dim=null`, direct `d=640`-conditioned flow & EOS heads).
- **Stage 3B Clean-Data Anneal (`20k` steps):** `training/configs/anneal_mini_native_v52.yaml`.
- **Stage 3C `B=1` CFG Self-Distillation (`25k` steps):** Distilled at **`cfg=1.9`** into a single-pass `B=1` student (`0` cap-hits across all `1,194` evaluation clips).

## Rebuilding the English POS Heteronym Tagger
```bash
python post-training/build_en_pos_tagger.py
```
Distills MIT-licensed `spaCy en_core_web_sm` over 105,914 public-domain sentences into the `1.29 MB` quantized Averaged Perceptron table `pokka/frontend/assets/en_pos.bin.gz` (`97.31%` held-out POS, `98.90%` on 731 Misaki heteronyms).

## Exporting Custom Bundles (`q8` / `q4` / `fp16` / Web)

`post-training/export_bundle.py` is pure NumPy/PyTorch with zero MLX dependency:

```bash
# Self-contained Q8 bundle (default for Pokka and Pokka Mini)
python post-training/export_bundle.py \
  --checkpoint pokka-pytorch/model.safetensors \
  --model-config pokka-pytorch/model.yaml \
  --vocos pokka-vocos/pokka-vocos.safetensors \
  --voices-dir voices \
  --voices-scope all \
  --mode q8 \
  --vocos-mode q8 \
  --out-dir ./pokka-q8

# Optional compact Q4 Flagship bundle (377 MB)
python post-training/export_bundle.py \
  --checkpoint pokka-pytorch/model.safetensors \
  --model-config pokka-pytorch/model.yaml \
  --vocos pokka-vocos/pokka-vocos.safetensors \
  --voices-dir voices \
  --voices-scope all \
  --mode q4 \
  --vocos-mode q8 \
  --out-dir ./pokka-q4

# Slim WebGPU/WASM/CPU bundle for Pokka Mini (143 MB, all 5 dicts + POS tagger)
python post-training/export_web_bundle.py \
  --checkpoint pokka-mini-pytorch/model.safetensors \
  --vocos pokka-vocos/pokka-vocos.safetensors \
  --voices-dir voices \
  --all-dicts \
  --out-dir ./pokka-mini-web
```

For Pokka Mini Q8, pass `--checkpoint pokka-mini-pytorch/model.safetensors --voices-scope shared15`.

## Optional Multi-Model Soft-Prompt Voice Optimization

To optimize a custom `(62, 32)` `~8.4 KB` voice preset from multiple clips of a speaker (jointly across Pokka and Pokka Mini so one preset works for both):

```bash
python post-training/optimize_voice.py \
  --checkpoint pokka-pytorch/model.safetensors \
  --model-config training/configs/model_421m_v51.yaml \
  --checkpoint pokka-mini-pytorch/model.safetensors \
  --model-config training/configs/model_mini_12l_native_v2.yaml \
  --clips-npz my_speaker_clips.npz \
  --out my_voice.safetensors \
  --steps 240 --lr 0.015 --min-lr 0.002 --anchor-weight 0.08
```
