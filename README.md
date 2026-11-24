# Pokka

CS 470 research project: compact text-to-speech from text tokens and continuous audio latents, inspired by Pocket TTS.

Train the generator from random initialization, reusing a frozen pretrained audio codec and an existing tokenizer. Target: 20 hours of project effort and at most $200 paid compute.

Development host: mac-mini. Training target: Linux with an NVIDIA GPU, preferably BYU after account renewal. GPU access and costs remain unverified.

## Starting point

- [Published training code review](docs/upstream-training.md)
- [Experiment plan](docs/experiment-plan.md)
- [Upstream pin](upstream.json)

Run `python3 scripts/fetch_upstream.py` to fetch the reviewed reference into ignored `external/pocket-tts`. This downloads source only. Follow its training README for CUDA dependencies: inference installation can select CPU-only PyTorch.

No training has run yet. This repository currently contains project scaffolding, not a new model implementation.
