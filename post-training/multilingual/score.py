"""Add error counts, UTMOS22, WavLM voice similarity, and audio energy stats to every transcribed clip."""

import importlib.machinery
import importlib.util
import re
import sys
import types
import unicodedata
from math import gcd

import numpy as np
import opencc
import soundfile as sf
import torch
from common import CER, ROOT, read, write
from scipy.signal import resample_poly

from pokka.frontend.normalizer import normalize_yue, normalize_zh

T2S = opencc.OpenCC("t2s")
AR_MARKS = re.compile(r"[ً-ٰٟـ]")
AR_LETTERS = str.maketrans("أإآىة", "ااايه")


def units(text, lang):
    """Characters for CER languages, words otherwise, ignoring case and punctuation."""
    # The Chinese recognizers write numbers as words, so the prompt must too.
    if lang in ("zh", "yue"):
        text = (normalize_zh if lang == "zh" else normalize_yue)(text)
    text = unicodedata.normalize("NFKC", text or "").strip()
    if lang in ("zh", "yue"):
        text = T2S.convert(text)
    if lang == "ar":
        text = AR_MARKS.sub("", text).translate(AR_LETTERS)
    text = re.sub("[’‘`]", "'", text).lower()
    text = re.sub(r"[-—–/]", " ", text)
    if lang in CER:
        return [c for c in text if unicodedata.category(c)[0] in "LNM"]
    text = "".join(c if unicodedata.category(c)[0] in "LNM" or c == "'" else " " for c in text)
    return [w.strip("'") for w in text.split() if w.strip("'")]


def edits(a, b):
    prev = list(range(len(b) + 1))
    for i, x in enumerate(a, 1):
        row = [i]
        for j, y in enumerate(b, 1):
            row.append(min(prev[j] + 1, row[-1] + 1, prev[j - 1] + (x != y)))
        prev = row
    return prev[-1]


def load_16k(path):
    wav, sr = sf.read(path, dtype="float32")
    if wav.ndim > 1:
        wav = wav.mean(axis=-1)
    if len(wav) == 0 or sr == 16000:
        return wav.astype(np.float32, copy=False)
    g = gcd(sr, 16000)
    return resample_poly(wav, 16000 // g, sr // g).astype(np.float32)


def audio_stats(wav, sr=16000):
    """Overall RMS, peak amplitude, and active speech seconds (20 ms frames > -46 dBFS)."""
    if len(wav) == 0:
        return dict(rms=0.0, peak=0.0, active_s=0.0)
    rms = float(np.sqrt(np.mean(np.square(wav, dtype=np.float64))))
    peak = float(np.max(np.abs(wav)))
    hop = sr // 50  # 20 ms
    n_frames = len(wav) // hop
    if n_frames > 0:
        frames = wav[: n_frames * hop].reshape(n_frames, hop)
        frame_rms = np.sqrt(np.mean(np.square(frames, dtype=np.float64), axis=1))
        active_s = float(np.sum(frame_rms > 0.005) * (hop / sr))
    else:
        active_s = float(len(wav) / sr) if rms > 0.005 else 0.0
    return dict(rms=round(rms, 6), peak=round(peak, 6), active_s=round(active_s, 3))


def load_utmos():
    # SpeechMOS only uses torchaudio to resample, and our input is already at 16 kHz.
    if importlib.util.find_spec("torchaudio") is None:
        for name in ("torchaudio", "torchaudio.functional"):
            sys.modules[name] = types.ModuleType(name)
            sys.modules[name].__spec__ = importlib.machinery.ModuleSpec(name, None)
        sys.modules["torchaudio"].functional = sys.modules["torchaudio.functional"]
        sys.modules["torchaudio.functional"].resample = lambda wav, *_, **__: wav
    return torch.hub.load("tarepan/SpeechMOS:v1.2.0", "utmos22_strong", trust_repo=True).to("mps").eval()


@torch.inference_mode()
def main():
    from transformers import AutoFeatureExtractor, WavLMForXVector

    name = "microsoft/wavlm-base-plus-sv"
    try:
        features = AutoFeatureExtractor.from_pretrained(name, local_files_only=True)
        wavlm = WavLMForXVector.from_pretrained(name, local_files_only=True).to("mps").eval()
    except Exception:
        features = AutoFeatureExtractor.from_pretrained(name)
        wavlm = WavLMForXVector.from_pretrained(name).to("mps").eval()
    utmos = load_utmos()

    def embed(wav):
        x = features(wav, sampling_rate=16000, return_tensors="pt").to("mps")
        v = wavlm(**x).embeddings[0].cpu().numpy().astype(np.float32)
        return v / max(float(np.linalg.norm(v)), 1e-8)

    refs = {}
    for transcripts in sorted(ROOT.glob("*/*/*/transcripts.json")):
        out = transcripts.with_name("scored.json")
        if out.exists():
            continue
        texts = read(transcripts)
        rows = read(transcripts.with_name("manifest.json"))
        for r in rows:
            lang = r["language"]
            want, got = units(r["text"], lang), units(texts[r["id"]], lang)
            wav = load_16k(r["wav_path"])
            r.update(
                transcript=texts[r["id"]],
                edits=edits(want, got),
                units=len(want),
                heard=len(got),
                **audio_stats(wav),
            )
            r["utmos"] = (
                float(utmos(torch.from_numpy(wav)[None].to("mps"), 16000)) if len(wav) >= 1600 else None
            )
            if r["model"] != "kokoro" and len(wav) >= 8000:
                if r["ref_wav"] not in refs:
                    refs[r["ref_wav"]] = embed(load_16k(r["ref_wav"]))
                r["sim"] = float(refs[r["ref_wav"]] @ embed(wav))
            else:
                r["sim"] = None
        write(out, rows)
        err = 100 * sum(r["edits"] for r in rows) / max(sum(r["units"] for r in rows), 1)
        print(transcripts.parent.relative_to(ROOT), f"{err:.2f}%", flush=True)


if __name__ == "__main__":
    main()
