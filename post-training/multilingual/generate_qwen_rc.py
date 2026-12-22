"""Run official Qwen/Qwen3-TTS-12Hz-0.6B-Base (BF16 CUDA, batched) for one or more languages on RC."""

import os
import sys
import time
from pathlib import Path

import numpy as np
import soundfile as sf
import torch
from common import LANGS, ROOT, SEEDS, SUPPORTED, prompts, write

MODEL_ID = "Qwen/Qwen3-TTS-12Hz-0.6B-Base"
QWEN_MAX_TOKENS = 2048
BATCH_SIZE = int(os.getenv("QWEN_BATCH_SIZE", "10"))


def _resolve_model():
    from huggingface_hub import snapshot_download

    try:
        return snapshot_download(MODEL_ID, local_files_only=True)
    except Exception:
        return snapshot_download(MODEL_ID)


def main():
    from qwen_tts import Qwen3TTSModel

    langs = os.getenv("LANGS", " ".join(SUPPORTED["qwen"])).split()
    seeds = [int(s) for s in sys.argv[1:]] or list(SEEDS)
    count = int(os.getenv("COUNT", "50"))

    model_path = _resolve_model()
    print(f"Loading {model_path} on CUDA BF16 (batch_size={BATCH_SIZE})...", flush=True)
    model = Qwen3TTSModel.from_pretrained(
        model_path,
        device_map="cuda:0",
        dtype=torch.bfloat16,
        attn_implementation="sdpa",
    )

    voice_prompts = {}
    for lang in langs:
        rows_prompts = list(prompts(lang, count))
        ref_wav = rows_prompts[0]["ref_wav"]
        if ref_wav not in voice_prompts:
            wav_ref, sr_ref = sf.read(ref_wav, dtype="float32")
            if wav_ref.ndim > 1:
                wav_ref = wav_ref.mean(axis=-1)
            voice_prompts[ref_wav] = model.create_voice_clone_prompt(
                ref_audio=(wav_ref, sr_ref),
                ref_text=rows_prompts[0]["ref_transcript"],
                x_vector_only_mode=False,
            )

        for seed in seeds:
            dest = ROOT / "qwen" / str(seed) / lang
            if (dest / "manifest.json").exists():
                continue
            dest.mkdir(parents=True, exist_ok=True)
            rows = []
            for start_i in range(0, len(rows_prompts), BATCH_SIZE):
                batch = rows_prompts[start_i : start_i + BATCH_SIZE]
                batch_seed = seed + start_i
                torch.manual_seed(batch_seed)
                torch.cuda.manual_seed_all(batch_seed)
                t0 = time.perf_counter()
                wavs, sr = model.generate_voice_clone(
                    text=[r["text"] for r in batch],
                    language=LANGS[lang],
                    voice_clone_prompt=voice_prompts[ref_wav],
                    max_new_tokens=QWEN_MAX_TOKENS,
                )
                elapsed = time.perf_counter() - t0
                per_clip_s = elapsed / max(len(batch), 1)
                for offset, (row, raw_w) in enumerate(zip(batch, wavs, strict=True)):
                    i = start_i + offset
                    wave = np.asarray(raw_w, dtype=np.float32).reshape(-1)
                    assert np.isfinite(wave).all(), f"Non-finite audio for qwen {seed} {row['id']}"
                    audio_s = len(wave) / sr
                    # At 12.5 Hz, 2048 tokens = 163.84s.
                    capped = audio_s >= (QWEN_MAX_TOKENS - 8) / 12.5
                    path = dest / f"{i:03}.wav"
                    sf.write(path, wave, sr, subtype="PCM_16")
                    rows.append(
                        dict(
                            row,
                            model="qwen",
                            seed=seed,
                            wav_path=str(path.resolve()),
                            audio_s=audio_s,
                            gen_s=per_clip_s,
                            hit_cap=bool(capped),
                            qwen_backend="pytorch_bf16_cuda",
                        )
                    )
            write(dest / "manifest.json", rows)
            audio = sum(r["audio_s"] for r in rows)
            gen = sum(r["gen_s"] for r in rows)
            print(
                "qwen",
                seed,
                lang,
                f"{audio / len(rows):.1f}s/clip, {audio / max(gen, 1e-6):.1f}x,",
                sum(r["hit_cap"] for r in rows),
                "capped",
                flush=True,
            )


if __name__ == "__main__":
    main()
