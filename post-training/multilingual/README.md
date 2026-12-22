# Multilingual benchmark

Runs Pokka, Pokka Mini, Qwen3-TTS, Pocket TTS and Kokoro on the first 50 prompts per
language of `MiniMaxAI/TTS-Multilingual-Test-Set`. Every prompt in that range uses the
language's female reference speaker. All models except Kokoro clone that speaker.

1. `generate.py MODEL [SEED ...]` writes WAVs and a manifest, one process per model
   (or `generate_qwen_rc.py` + `qwen_rc.sbatch` + `sync_qwen_rc.py` to run official
   `Qwen/Qwen3-TTS-12Hz-0.6B-Base` BF16 across 10 CUDA GPUs on RC).
2. `transcribe.py whisper|funasr` runs `mlx-community/whisper-large-v3-turbo`
   (Paraformer for Mandarin `zh`, SenseVoiceSmall for Cantonese `yue`).
3. `score.py` adds WER/CER, UTMOS22, WavLM similarity and audio energy stats to every clip.
4. `summarize.py` pools edits per language, bootstraps 95% prompt intervals, diagnoses
   Pokka vs Mini failures, and writes `summary.json`.
5. `validate.py` compares Pokka, Mini and Kokoro against the first published run.
6. `export_site.py` writes the per-language scores the website uses.

Set `POKKA_MULTILINGUAL_ROOT` to choose where audio and scores go. Finished steps are skipped.
