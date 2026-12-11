# Pokka v5 Training, Distillation & Export Guide

Pokka v5 was trained from scratch on a **26,870-hour (`14,481,527` clips)** 25-language corpus of pre-encoded 32-dim continuous Mimi latents using `4× NVIDIA B200` and `4× NVIDIA H200` nodes at BYU Research Computing.

## Stage 1 — Causal Vocos v2 Vocoder (`4× B200`)
- **Scripts:** `training/train_vocoder_v2.py` (Stage 1: `training/slurm/train_vocoder_stage1_b200.sbatch`; Stage 2: `post-training/slurm/train_vocoder_stage2_studio.sbatch`).
- **Stage 1 Base (`80k` steps):** Trained on 25-language Mimi latents with multi-resolution STFT loss, phase-aware complex discriminator, and MPD/MSD GAN losses (`dim=640`, 10 ConvNeXt blocks, 2-frame lookahead, `best_val_mel=0.4966`).
- **Stage 2 Studio Polish (`20k` steps, selected `10k` EMA):** Fine-tuned on 50% HiFiTTS-2 studio English + studio multilingual clips with AR(1) latent jitter (`std=0.12`, `rho=0.5`) to match real TTS-predicted latent distributions (`best_val_mel=0.4598`).

## Stage 2A — Flagship 421M Pretraining (`485k` steps, `4× B200`)
- **Script:** `training/train_v5.py` with `training/configs/pretrain.yaml` & `training/configs/model_421m.yaml`.
- **Key settings:**
  - Optimizer: Muon + AdamW, `flow_batch_multiplier=4`.
  - Conditioning dropout: `text_dropout=0.2`, `voice_dropout=0.1` (enables CFG during Stage 2A/2B).
  - Prompt & utterance augmentation: random voice cropping (`25–75` frames) and utterance stitching (`15%`).
  - Frontend dropout: `15%` word-level / `5%` sentence-level phonetic dropout (`en`, `fr`, `ru`) and `20%` Arabic diacritic stripping so the model stays robust to raw text.

## Stage 2B — Clean-Data Cosine Anneal (`30k–40k` steps, `4× B200`)
- **Script:** `post-training/anneal.py` (`training/configs/anneal.yaml`).
- Warm-started from Stage 2A EMA weights, upsampling clean studio/audiobook sources with `voice_frames >= 40`:
  - `muon_lr=0.0006`, `lr=2.5e-5`, cosine decay to `lr_min_ratio=0.04`, `warmup_steps=1000`, `ema_decay=0.9985`.
  - `eos_loss_weight=0.15`, `input_latent_noise_std=0.10`, reduced phonetic dropout (`10%` word / `2%` sentence).
- Follow with `post-training/sweep_cfg.py` over `cfg ∈ {1.5, 1.8, 2.0, 2.2}` to choose `cfg*`.

## Stage 2C — Flagship `B=1` CFG Self-Distillation (`12k` steps, `4× H200`)
- **Script:** `post-training/distill_b1.py`
- Distills the `B=2` (`cfg*`) annealed teacher into a single-pass `B=1` (`cfg=1.0`) student with frozen `flow_net` and `out_eos`:
  - Loss: `MSE(z_student, z_target) + 0.1 * MSE(out_eos(z_student), out_eos(z_target))`
- Eliminates the 2× CFG batch overhead at inference time without losing CFG clarity or prosody.

## Stage 3 — Pokka-Mini 12L Distillation (`50k` steps, `4× H200`)
- **Script:** `post-training/distill_mini.py` with `training/configs/model_mini_12l.yaml`.
- Initialized from the Flagship teacher via `shrink_v5_teacher_to_student` (4-norm + `z_proj`), distilled from the `v5-anneal` `B=2` teacher into single-pass `B=1` over the Shared-15 languages (`alpha=0.6`, `en_boost=1.20`) with explicit EOS-logit MSE matching and frozen `flow_net` / `out_eos`.

## Exporting Custom MLX Bundles (`q4` / `q8` / `fp16`)

From the PyTorch checkpoints in `bgub/pokka`, export any quantization mode for Apple Silicon MLX:

```bash
python post-training/export_mlx_bundle.py \
  --checkpoint pokka-v5-421m-pytorch/model.safetensors \
  --vocos vocos-v2/vocos-v2.safetensors \
  --voices-dir voices \
  --voices-scope all \
  --mode q8 \
  --vocos-mode q8 \
  --out-dir ./pokka-v5-421m-mlx-q8 \
  --benchmark
```

For Mini 12L, pass `--checkpoint pokka-mini-v5-12l-pytorch/model.safetensors --voices-scope shared15`.

## Optional Multi-Model Soft-Prompt Voice Optimization

To optimize a custom `(62, 32)` `~8.4 KB` voice preset from multiple clips of a speaker (jointly across Flagship 421M and Mini 12L so one preset works for both):

```bash
python post-training/optimize_voice.py \
  --checkpoint pokka-v5-421m-pytorch/model.safetensors \
  --model-config training/configs/model_421m.yaml \
  --checkpoint pokka-mini-v5-12l-pytorch/model.safetensors \
  --model-config training/configs/model_mini_12l.yaml \
  --clips-npz my_speaker_clips.npz \
  --out my_voice.safetensors \
  --steps 240 --lr 0.015 --min-lr 0.002 --anchor-weight 0.08
```
