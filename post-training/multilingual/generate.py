"""Synthesize every supported prompt with one model: generate.py MODEL [SEED ...]"""

import logging
import os
import sys
import time
from pathlib import Path

import numpy as np
import soundfile as sf
from common import LANGS, ROOT, SEEDS, SUPPORTED, prompts, write

RELEASE = Path(os.getenv("POKKA_RELEASE", "outputs/hf-release-pokka-1.0"))
KOKORO = dict(
    en=("af_heart", "a"),
    es=("ef_dora", "e"),
    fr=("ff_siwis", "f"),
    hi=("hf_alpha", "h"),
    it=("if_sara", "i"),
    ja=("jf_alpha", "j"),
    pt=("pf_dora", "p"),
    zh=("zf_xiaobei", "z"),
)
QWEN_MAX_TOKENS = 2048


class _CapWatcher(logging.Handler):
    """Detect Pocket TTS max-generation-length warnings without modifying pocket_tts."""

    def __init__(self):
        super().__init__(level=logging.WARNING)
        self.hit_cap = False

    def emit(self, record):
        if "Maximum generation length reached without EOS" in record.getMessage():
            self.hit_cap = True


def pokka(key):
    from pokka import PokkaTTS

    tts = PokkaTTS.from_pretrained(
        RELEASE / f"pokka{'-mini' if key == 'mini' else ''}-q8", backend="metal"
    )
    voices = {}

    def run(row, seed):
        ref = row["ref_wav"]
        if ref not in voices:
            voices[ref] = tts.encode_voice(ref, max_seconds=5)
        wave, info = tts.generate(row["text"], row["language"], voice=voices[ref], temp=0.25, seed=seed)
        chunks = [
            dict(tokens=c["tokens"], seconds=round(float(c["seconds"]), 3), hit_cap=bool(c["hit_cap"]))
            for c in info["chunks"]
        ]
        return wave, any(c["hit_cap"] for c in chunks), dict(num_chunks=len(chunks), chunks=chunks)

    return run, 24000


def pocket(_):
    import torch
    from pocket_tts import TTSModel

    torch.set_num_threads(4)
    loaded = {}
    pocket_logger = logging.getLogger("pocket_tts.models.tts_model")

    def run(row, seed):
        lang = row["language"]
        if lang not in loaded:
            loaded.clear()
            model = TTSModel.load_model(language=LANGS[lang])
            loaded[lang] = model, model.get_state_for_audio_prompt(row["ref_wav"])
        model, state = loaded[lang]
        assert model.sample_rate == 24000
        watcher = _CapWatcher()
        pocket_logger.addHandler(watcher)
        try:
            torch.manual_seed(seed)
            wave = model.generate_audio(state, row["text"]).cpu().numpy().reshape(-1)
        finally:
            pocket_logger.removeHandler(watcher)
        return wave, watcher.hit_cap, {}

    return run, 24000


def qwen(_):
    import mlx.core as mx
    from mlx_audio.tts.utils import load_model
    from mlx_audio.utils import load_audio

    model = load_model("mlx-community/Qwen3-TTS-12Hz-0.6B-Base-8bit")
    refs = {}

    def run(row, seed):
        ref = row["ref_wav"]
        if ref not in refs:
            refs[ref] = load_audio(ref, sample_rate=model.sample_rate)
        mx.random.seed(seed)
        parts = list(
            model.generate(
                row["text"],
                lang_code=LANGS[row["language"]],
                ref_audio=refs[ref],
                ref_text=row["ref_transcript"],
                max_tokens=QWEN_MAX_TOKENS,
            )
        )
        if parts:
            wave = np.concatenate([np.asarray(p.audio.astype(mx.float32)).reshape(-1) for p in parts])
        else:
            wave = np.empty(0, dtype=np.float32)
        capped = any(p.token_count >= QWEN_MAX_TOKENS for p in parts)
        return wave, capped, dict(qwen_tokens=[int(p.token_count) for p in parts])

    return run, model.sample_rate


def kokoro(_):
    import mlx.core as mx
    from mlx_audio.tts.utils import load_model

    model = load_model("mlx-community/Kokoro-82M-bf16")

    def run(row, seed):
        voice, code = KOKORO[row["language"]]
        parts = list(model.generate(row["text"], voice=voice, lang_code=code))
        if parts:
            wave = np.concatenate([np.asarray(p.audio.astype(mx.float32)).reshape(-1) for p in parts])
        else:
            wave = np.empty(0, dtype=np.float32)
        return wave, False, {}

    return run, model.sample_rate


def main(key, seeds):
    if not seeds:
        seeds = (SEEDS[0],) if key == "kokoro" else SEEDS
    generate = rate = None
    for seed in seeds:
        for lang in os.getenv("LANGS", " ".join(SUPPORTED[key])).split():
            dest = ROOT / key / str(seed) / lang
            if (dest / "manifest.json").exists():
                continue
            if generate is None:
                load = {"pocket": pocket, "qwen": qwen, "kokoro": kokoro}.get(key, pokka)
                generate, rate = load(key)
            dest.mkdir(parents=True, exist_ok=True)
            rows = []
            for i, row in enumerate(prompts(lang, int(os.getenv("COUNT", 50)))):
                start = time.perf_counter()
                wave, capped, extra = generate(row, seed + i if key in ("qwen", "pocket") else seed)
                elapsed = time.perf_counter() - start
                assert np.isfinite(wave).all(), f"Non-finite audio for {key} {seed} {row['id']}"
                path = dest / f"{i:03}.wav"
                sf.write(path, wave, rate, subtype="PCM_16")
                entry = dict(
                    row,
                    model=key,
                    seed=seed,
                    wav_path=str(path.resolve()),
                    audio_s=len(wave) / rate,
                    gen_s=elapsed,
                    hit_cap=bool(capped),
                )
                entry.update(extra)
                rows.append(entry)
            write(dest / "manifest.json", rows)
            audio = sum(r["audio_s"] for r in rows)
            gen = sum(r["gen_s"] for r in rows)
            print(
                key,
                seed,
                lang,
                f"{audio / len(rows):.1f}s/clip, {audio / max(gen, 1e-6):.1f}x,",
                sum(r["hit_cap"] for r in rows),
                "capped",
                flush=True,
            )


if __name__ == "__main__":
    main(sys.argv[1], [int(s) for s in sys.argv[2:]])
