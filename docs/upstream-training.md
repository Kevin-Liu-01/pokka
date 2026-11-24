# Published training code review

Reviewed 2026-11-23 at revision bc4d640c925a3782092a841e9bc7ba442a65a838 of https://github.com/kyutai-labs/pocket-tts.

## Scratch training

`training/modules/builders.py` loads pretrained Mimi weights even when `start_from_pretrained: false`. It initializes the generator, puts Mimi in evaluation mode, and disables codec gradients. The tokenizer vocabulary is reused; its generator embeddings train.

`training/modules/model.py` builds a voice/text prefix and teacher-forces previous audio latents through a causal transformer. The objective combines per-frame flow loss and weighted EOS loss, with padding masked. `training/modules/samplers.py` supports ordinary flow matching, Lagrangian Self Distillation (LSD), and drifting. The reference scratch config uses LSD.

The inspected English config has a 6-layer, width-1024 transformer with 16 heads, 4000 text vocabulary entries, and a depth-6, width-512 flow head. Audio latents have 32 channels at 12.5 Hz (80 ms each); decoded audio is 24 kHz. This revision uses Hugging Face Tokenizers, not the older SentencePiece description. No phoneme input is required.

## Teacher and student

`training/configs/scratch.yaml` overrides depth to 24 layers and requests 400,000 steps at effective batch 64. Its memory-constrained suggestion is batch 16 with accumulation 4.

`training/configs/depth_distill.yaml` trains a 6-layer student from that teacher. The builder copies non-backbone weights, seeds selected transformer layers, and freezes flow and EOS heads. This student is not randomly initialized. Direct 6-layer scratch training is supported, but the authors report lower quality.

A small inference model does not establish that equivalent quality is cheap to train from scratch. Benchmark before selecting the final architecture and budget.

## Data and runtime

`training/dataloader/encode.py` encodes audio under no-grad with frozen Mimi. Cached latents are supported. Word-aligned transcripts support cropping; word timing is not phoneme input.

`training/train.py` supports gradient accumulation, EMA, validation, generated samples, checkpoint retention, and automatic resume from the run directory. Use a fresh run directory for independent experiments.

`training/distributed.py` selects CUDA or an explicitly enabled CPU fallback, not Apple MPS. Use the Mac mini for development and a Linux NVIDIA GPU for the published training recipe.

Upstream throughput and quality figures are author measurements, not verified estimates for this project. Include preprocessing, validation, and any distillation when estimating cost.

## Attribution

Upstream includes an MIT permission notice; retain it with copied code. Check weight and dataset terms separately. No upstream implementation has been copied into Pokka's tracked files.

## Sources

- [Training guide](https://github.com/kyutai-labs/pocket-tts/blob/bc4d640c925a3782092a841e9bc7ba442a65a838/training/README.md)
- [Builder](https://github.com/kyutai-labs/pocket-tts/blob/bc4d640c925a3782092a841e9bc7ba442a65a838/training/modules/builders.py)
- [Objective](https://github.com/kyutai-labs/pocket-tts/blob/bc4d640c925a3782092a841e9bc7ba442a65a838/training/modules/model.py)
