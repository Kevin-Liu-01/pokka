"""Sharded CUDA Whisper large-v3-turbo transcription + UTMOS22 + WavLM + audio stats on RC."""

from math import gcd
import os
from pathlib import Path
import sys
import time

import numpy as np
import soundfile as sf
import torch
from scipy.signal import resample_poly
from common import LANGS, dataset, read, write

FUNASR_LANGS = {"zh", "yue"}


def load_16k(path):
    wav, sr = sf.read(path, dtype="float32")
    if wav.ndim > 1:
        wav = wav.mean(axis=-1)
    if len(wav) == 0 or sr == 16000:
        return wav.astype(np.float32, copy=False)
    g = gcd(sr, 16000)
    return resample_poly(wav, 16000 // g, sr // g).astype(np.float32)


def audio_stats(wav, sr=16000):
    if len(wav) == 0:
        return dict(rms=0.0, peak=0.0, active_s=0.0)
    rms = float(np.sqrt(np.mean(np.square(wav, dtype=np.float64))))
    peak = float(np.max(np.abs(wav)))
    hop = sr // 50
    n_frames = len(wav) // hop
    if n_frames > 0:
        frames = wav[: n_frames * hop].reshape(n_frames, hop)
        frame_rms = np.sqrt(np.mean(np.square(frames, dtype=np.float64), axis=1))
        active_s = float(np.sum(frame_rms > 0.005) * (hop / sr))
    else:
        active_s = float(len(wav) / sr) if rms > 0.005 else 0.0
    return dict(rms=round(rms, 6), peak=round(peak, 6), active_s=round(active_s, 3))


@torch.inference_mode()
def main():
    import whisper
    from transformers import AutoFeatureExtractor, WavLMForXVector

    roots = [Path(p) for p in sys.argv[1:]]
    shard_id = int(os.getenv("SLURM_ARRAY_TASK_ID", "0"))
    n_shards = int(os.getenv("N_SHARDS", "10"))
    whisper_cache = os.getenv(
        "WHISPER_CACHE",
        os.path.expanduser("~/.cache/whisper"),
    )

    manifests = []
    for root in roots:
        if root.exists():
            manifests.extend(sorted(root.glob("*/*/*/manifest.json")))
    my_manifests = [m for i, m in enumerate(manifests) if i % n_shards == shard_id]
    print(f"Shard {shard_id}/{n_shards}: {len(my_manifests)} / {len(manifests)} manifests", flush=True)
    if not my_manifests:
        return

    t0 = time.perf_counter()
    device = "cuda"
    w_model = whisper.load_model("turbo", device=device, download_root=whisper_cache)
    n_mels = int(w_model.dims.n_mels)

    wavlm_name = "microsoft/wavlm-base-plus-sv"
    features = AutoFeatureExtractor.from_pretrained(wavlm_name, local_files_only=True)
    wavlm = WavLMForXVector.from_pretrained(wavlm_name, local_files_only=True).to(device).eval()
    utmos = torch.hub.load("tarepan/SpeechMOS:v1.2.0", "utmos22_strong", trust_repo=True).to(device).eval()

    data_dir = dataset()
    ref_embeds = {}

    def embed(wav):
        x = features(wav, sampling_rate=16000, return_tensors="pt")
        x = {k: v.to(device) for k, v in x.items()}
        v = wavlm(**x).embeddings[0].detach().cpu().numpy().astype(np.float32)
        return v / max(float(np.linalg.norm(v)), 1e-8)

    for manifest in my_manifests:
        t_out = manifest.with_name("transcripts_rc.json")
        a_out = manifest.with_name("acoustics_rc.json")
        lang = manifest.parent.name
        model_key = manifest.parent.parent.parent.name
        need_t = (lang not in FUNASR_LANGS) and (not t_out.exists())
        need_a = not a_out.exists()
        if not need_t and not need_a:
            continue

        rows = read(manifest)
        wavs = {}
        for i, r in enumerate(rows):
            wav_path = manifest.parent / f"{i:03}.wav"
            wavs[r["id"]] = load_16k(wav_path)

        if need_t:
            opts = whisper.DecodingOptions(
                task="transcribe",
                language=lang,
                temperature=0.0,
                without_timestamps=True,
                fp16=True,
            )
            texts = {}
            short = []
            for r in rows:
                wav = wavs[r["id"]]
                if len(wav) == 0:
                    texts[r["id"]] = ""
                elif len(wav) <= 29.5 * 16000:
                    padded = whisper.pad_or_trim(wav)
                    mel = whisper.log_mel_spectrogram(padded, n_mels=n_mels)
                    short.append((len(wav), r["id"], mel))
                else:
                    res = w_model.transcribe(
                        wav,
                        language=lang,
                        temperature=0.0,
                        condition_on_previous_text=False,
                        fp16=True,
                    )
                    texts[r["id"]] = (res.get("text") or "").strip()
            short.sort(key=lambda item: item[0])
            for i in range(0, len(short), 16):
                _, ids, mels = zip(*short[i : i + 16])
                batch_mel = torch.stack(list(mels)).to(device)
                results = whisper.decode(w_model, batch_mel, opts)
                if not isinstance(results, list):
                    results = [results]
                for cid, res in zip(ids, results, strict=True):
                    texts[cid] = (res.text or "").strip()
            write(t_out, texts)

        if need_a:
            acoustics = {}
            for r in rows:
                wav = wavs[r["id"]]
                stats = audio_stats(wav)
                u_val = float(utmos(torch.from_numpy(wav)[None].to(device), 16000).item()) if len(wav) >= 1600 else None
                s_val = None
                if model_key != "kokoro" and len(wav) >= 8000:
                    spk_key = (lang, r["speaker"])
                    if spk_key not in ref_embeds:
                        [ref_file] = sorted((data_dir / "speaker" / LANGS[lang] / r["speaker"]).glob("*.mp3"))
                        ref_embeds[spk_key] = embed(load_16k(ref_file))
                    s_val = float(ref_embeds[spk_key] @ embed(wav))
                acoustics[r["id"]] = dict(utmos=u_val, sim=s_val, **stats)
            write(a_out, acoustics)

        print(f"[s{shard_id}] done {model_key}/{manifest.parent.parent.name}/{lang}", flush=True)

    print(f"Shard {shard_id} finished in {time.perf_counter() - t0:.1f}s", flush=True)


if __name__ == "__main__":
    main()
