"""Transcribe every clip that has no transcript yet: transcribe.py whisper|funasr

Whisper handles most languages. Paraformer (Mandarin) and SenseVoice (Cantonese) run in a
separate environment with funasr installed.
"""

import re
import sys
from math import gcd

import numpy as np
import soundfile as sf
from common import ROOT, read, write
from scipy.signal import resample_poly

FUNASR = {
    "zh": ("funasr/paraformer-zh", {}),
    "yue": ("FunAudioLLM/SenseVoiceSmall", dict(language="yue", use_itn=False)),
}


def load_16k(path):
    wav, sr = sf.read(path, dtype="float32")
    if wav.ndim > 1:
        wav = wav.mean(axis=-1)
    if len(wav) == 0 or sr == 16000:
        return wav.astype(np.float32, copy=False)
    g = gcd(sr, 16000)
    return resample_poly(wav, 16000 // g, sr // g).astype(np.float32)


def _resolve_repo(repo):
    from huggingface_hub import snapshot_download

    try:
        return snapshot_download(repo, local_files_only=True)
    except Exception:
        return snapshot_download(repo)


def whisper():
    import mlx.core as mx
    import mlx_whisper
    from mlx_whisper.audio import N_FRAMES, N_SAMPLES, log_mel_spectrogram, pad_or_trim
    from mlx_whisper.decoding import DecodingOptions, decode
    from mlx_whisper.load_models import load_model
    from mlx_whisper.whisper import MultiHeadAttention

    # Fused Metal SDPA (matching the release transcription wrapper; ~3x faster, no alignment needed).
    def _sdpa_attention(self, q, k, v, mask=None):
        batch, n, width = q.shape
        dim = width // self.n_head

        def heads(x):
            return x.reshape(batch, -1, self.n_head, dim).transpose(0, 2, 1, 3)

        y = mx.fast.scaled_dot_product_attention(
            heads(q),
            heads(k),
            heads(v),
            scale=dim**-0.5,
            mask="causal" if mask is not None and n > 1 else None,
        )
        return y.transpose(0, 2, 1, 3).reshape(batch, n, width), None

    MultiHeadAttention.qkv_attention = _sdpa_attention

    model_path = _resolve_repo("mlx-community/whisper-large-v3-turbo")
    model = load_model(model_path, dtype=mx.float16)

    def run(rows, lang):
        options = DecodingOptions(
            task="transcribe", language=lang, temperature=0.0, without_timestamps=True, fp16=True
        )
        texts = {}
        short = []
        for row in rows:
            wav = load_16k(row["wav_path"])
            if len(wav) == 0:
                texts[row["id"]] = ""
            elif len(wav) <= 29.5 * 16000:
                mel = log_mel_spectrogram(wav, n_mels=model.dims.n_mels, padding=N_SAMPLES)
                short.append((len(wav), row["id"], pad_or_trim(mel, N_FRAMES, axis=-2)))
            else:
                out = mlx_whisper.transcribe(
                    row["wav_path"],
                    path_or_hf_repo=model_path,
                    language=lang,
                    temperature=0.0,
                    condition_on_previous_text=False,
                )
                texts[row["id"]] = out.get("text") or ""
        short.sort(key=lambda item: item[0])
        for i in range(0, len(short), 16):
            _, ids, mels = zip(*short[i : i + 16])
            res = decode(model, mx.stack(mels), options)
            if not isinstance(res, list):
                res = [res]
            texts.update(zip(ids, (r.text or "" for r in res)))
        return texts

    return run


def funasr():
    from funasr import AutoModel

    models = {}

    def run(rows, lang):
        repo, options = FUNASR[lang]
        if lang not in models:
            models[lang] = AutoModel(
                model=_resolve_repo(repo), device="cpu", disable_update=True, disable_pbar=True
            )
        texts = {}
        for r in rows:
            wav = load_16k(r["wav_path"])
            if len(wav) == 0:
                texts[r["id"]] = ""
                continue
            res = models[lang].generate(input=wav, fs=16000, **options)
            raw = res[0].get("text", "") if res else ""
            texts[r["id"]] = re.sub(r"<\|[^|]*\|>", "", raw)
        return texts

    return run


if __name__ == "__main__":
    engine = sys.argv[1]
    run = None
    for manifest in sorted(ROOT.glob("*/*/*/manifest.json")):
        out = manifest.with_name("transcripts.json")
        lang = manifest.parent.name
        if out.exists() or (lang in FUNASR) != (engine == "funasr"):
            continue
        run = run or {"whisper": whisper, "funasr": funasr}[engine]()
        texts = run(read(manifest), lang)
        write(out, {k: v.strip() for k, v in texts.items()})
        print(engine, manifest.parent.relative_to(ROOT), flush=True)
