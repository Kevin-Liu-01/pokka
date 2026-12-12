"""GPU-native speaker-level English accent classification (en-US / en-GB / en-AU) for Pokka v5.

Mirrors rc/multilingual_v4/classify_pt_accents.py:
  - Selects up to `--clips-per-voice` clean medium-length English clips per voice_key
    from V4_ROOT (strictly read-only).
  - Decodes 24 kHz waveforms on GPU directly from V4_ROOT Mimi latent shards using
    frozen rc/assets/mimi.safetensors (100% coverage of all 1,538 EN speakers).
  - Resamples 24 kHz -> 16 kHz on GPU and runs BF16 Wav2Vec2 accent classification
    (dima806/english_accents_classification: us, england, australia, indian, canada).
  - Aggregates speaker-level probabilities into calibrated en-US / en-GB / en-AU tags,
    leaving ambiguous / Indian / Canadian / other accents untagged.
"""

from __future__ import annotations

import argparse
import json
import os
import sqlite3
import time
from collections import Counter, defaultdict
from pathlib import Path

import numpy as np
import torch
from safetensors.numpy import load_file as load_np_safetensors

from pokka.constants import V4_ROOT, V5_ROOT

DEFAULT_MODEL_DIR = Path(
    os.environ.get("POKKA_ACCENT_MODEL_DIR", "data/assets/en_accent_classifier")
)
DEFAULT_MIMI_PATH = Path("rc/assets/mimi.safetensors")

_MAX_FRAMES = 75  # 6.0s at 12.5 Hz Mimi frame rate
_MIN_SAMPLES_16K = 4000

# Merge General North American English (us + canada) into en-US since both share
# General American rhotic / trap-bath / flapping phonetics and CommonVoice classifiers
# split North American probability mass across us & canada (~50/50).
LABEL_TO_VARIETY = {
    "us": "en-US",
    "canada": "en-US",
    "england": "en-GB",
    "australia": "en-AU",
}

VARIETY_BUCKETS = ("en-US", "en-GB", "en-AU")


def _select_en_clips(
    v4_root: Path, clips_per_voice: int
) -> tuple[list[dict], dict[str, dict]]:
    """Select up to `clips_per_voice` clean 3-12s clips per English voice_key."""
    catalog = json.loads((v4_root / "catalog.json").read_text())
    shard_paths = [s["path"] for s in catalog["shards"]]

    db = sqlite3.connect(f"file:{v4_root / 'catalog.sqlite'}?mode=ro", uri=True)
    by_voice: dict[str, list[tuple]] = defaultdict(list)
    voice_meta: dict[str, dict] = {}

    for row in db.execute(
        "SELECT id, source, speaker, voice_key, shard, local_idx, frames, duration "
        "FROM clips WHERE language='en' AND voice_key != ''"
    ):
        cid, src, spk, vk, shard_i, local_idx, frames, dur = row
        by_voice[vk].append((cid, shard_i, local_idx, int(frames), float(dur)))
        m = voice_meta.get(vk)
        if m is None:
            voice_meta[vk] = {
                "source": src,
                "speaker": spk,
                "total_seconds": float(dur),
                "total_clips": 1,
            }
        else:
            m["total_seconds"] += float(dur)
            m["total_clips"] += 1
    db.close()

    selected: list[dict] = []
    for vk, rows in sorted(by_voice.items()):
        rows.sort(
            key=lambda r: (
                0 if 3.0 <= r[4] <= 12.0 else 1,
                abs(r[4] - 6.0),
                r[0],
            )
        )
        for cid, shard_i, local_idx, frames, dur in rows[:clips_per_voice]:
            selected.append(
                {
                    "id": cid,
                    "voice_key": vk,
                    "shard_idx": shard_i,
                    "shard_path": shard_paths[shard_i],
                    "local_idx": local_idx,
                    "frames": frames,
                    "duration": dur,
                }
            )
    return selected, voice_meta


def aggregate_en_voice_predictions(
    voice_probs: dict[str, list[np.ndarray]],
    voice_meta: dict[str, dict],
    id2label: dict[int, str],
    *,
    min_confidence: float = 0.85,
    min_non_us_confidence: float = 0.80,
    min_clips: int = 2,
    single_clip_threshold: float = 0.95,
    min_agreement: float = 0.65,
) -> tuple[dict[str, dict], dict]:
    """Aggregate clip-level accent probability vectors into speaker-level tags.

    Combines `us` + `canada` probability mass into General North American `en-US`
    so clip-level agreement and confidence reflect North American vs GB vs AU vs other.
    """
    preds: dict[str, dict] = {}
    summary: dict[str, dict] = defaultdict(
        lambda: {"voices": 0, "hours": 0.0, "clips": 0}
    )
    top_label_counts = Counter()

    # Map raw model classes -> collapsed accent buckets ("en-US", "en-GB", "en-AU", "other_<lbl>")
    bucket_names: list[str] = []
    bucket_to_raw: dict[str, list[int]] = defaultdict(list)
    for idx, raw_lbl in sorted(id2label.items()):
        b = LABEL_TO_VARIETY.get(raw_lbl.lower(), f"other_{raw_lbl.lower()}")
        if b not in bucket_to_raw:
            bucket_names.append(b)
        bucket_to_raw[b].append(idx)

    for vk, plist in sorted(voice_probs.items()):
        if not plist:
            continue
        meta = voice_meta[vk]
        hrs = meta["total_seconds"] / 3600.0
        n = len(plist)
        raw_mat = np.stack(plist, axis=0)  # [n, C_raw]
        # Collapse raw classes into accent buckets per clip
        b_mat = np.stack(
            [raw_mat[:, bucket_to_raw[b]].sum(axis=1) for b in bucket_names], axis=1
        )  # [n, B]
        mean_b = b_mat.mean(axis=0)
        best_bi = int(np.argmax(mean_b))
        best_bucket = bucket_names[best_bi]
        conf = float(mean_b[best_bi])
        agree = float((np.argmax(b_mat, axis=1) == best_bi).mean())
        top_label_counts[best_bucket] += 1

        if best_bucket not in VARIETY_BUCKETS:
            summary["unlabeled_" + best_bucket.removeprefix("other_")]["voices"] += 1
            summary["unlabeled_" + best_bucket.removeprefix("other_")]["hours"] += hrs
            summary["unlabeled_" + best_bucket.removeprefix("other_")]["clips"] += meta["total_clips"]
            continue

        var = best_bucket
        thr = min_confidence if var == "en-US" else min_non_us_confidence
        accepted = (
            conf >= thr
            and agree >= min_agreement
            and (n >= min_clips or conf >= single_clip_threshold)
        )
        mean_raw = raw_mat.mean(axis=0)
        if accepted:
            preds[vk] = {
                "variety": var,
                "confidence": round(conf, 5),
                "n_clips": n,
                "agreement": round(agree, 4),
                "bucket_probs": {
                    b: round(float(mean_b[i]), 4) for i, b in enumerate(bucket_names)
                },
                "mean_probs": {
                    id2label[i]: round(float(mean_raw[i]), 4)
                    for i in range(len(mean_raw))
                },
                "source": meta["source"],
            }
            summary[var]["voices"] += 1
            summary[var]["hours"] += hrs
            summary[var]["clips"] += meta["total_clips"]
        else:
            summary["unlabeled_ambiguous"]["voices"] += 1
            summary["unlabeled_ambiguous"]["hours"] += hrs
            summary["unlabeled_ambiguous"]["clips"] += meta["total_clips"]

    report = {
        "thresholds": {
            "min_confidence": min_confidence,
            "min_non_us_confidence": min_non_us_confidence,
            "min_clips": min_clips,
            "single_clip_threshold": single_clip_threshold,
            "min_agreement": min_agreement,
        },
        "total_voices_evaluated": len(voice_probs),
        "total_predicted_voices": len(preds),
        "top_raw_label_voice_counts": dict(top_label_counts),
        "summary": {
            k: {
                "voices": v["voices"],
                "hours": round(v["hours"], 2),
                "clips": v["clips"],
            }
            for k, v in sorted(summary.items())
        },
    }
    return preds, report


def _write_json(path: Path, obj: object) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_suffix(path.suffix + ".tmp")
    tmp.write_text(json.dumps(obj, indent=2, ensure_ascii=False) + "\n")
    tmp.replace(path)


@torch.inference_mode()
def main() -> None:
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--v4-root", type=Path, default=V4_ROOT)
    p.add_argument("--model-dir", type=Path, default=DEFAULT_MODEL_DIR)
    p.add_argument("--mimi-path", type=Path, default=DEFAULT_MIMI_PATH)
    p.add_argument("--out-dir", type=Path, default=V5_ROOT)
    p.add_argument("--clips-per-voice", type=int, default=10)
    p.add_argument("--batch-size", type=int, default=64)
    p.add_argument("--min-confidence", type=float, default=0.85)
    p.add_argument("--min-non-us-confidence", type=float, default=0.80)
    p.add_argument("--min-agreement", type=float, default=0.65)
    p.add_argument(
        "--reaggregate-only",
        action="store_true",
        help="Re-aggregate existing en-voice-raw-scores.json without re-running GPU inference",
    )
    args = p.parse_args()

    t0 = time.perf_counter()
    if args.reaggregate_only:
        raw_path = args.out_dir / "en-voice-raw-scores.json"
        raw = json.loads(raw_path.read_text())
        _, voice_meta = _select_en_clips(args.v4_root, args.clips_per_voice)
        sample_keys = sorted(next(iter(raw.values()))["mean_probs"].keys())
        id2label = {i: k for i, k in enumerate(sample_keys)}
        voice_probs_re: dict[str, list[np.ndarray]] = {}
        for vk, info in raw.items():
            vec = np.array([info["mean_probs"][id2label[i]] for i in range(len(id2label))], dtype=np.float32)
            # Use n_clips copies of speaker mean vector (agreement checked via raw scores if clip_probs present)
            n_c = max(1, int(info.get("n_clips", 1)))
            if "clip_probs" in info:
                voice_probs_re[vk] = [np.array(p, dtype=np.float32) for p in info["clip_probs"]]
            else:
                voice_probs_re[vk] = [vec] * n_c
        preds, report = aggregate_en_voice_predictions(
            voice_probs_re,
            voice_meta,
            id2label,
            min_confidence=args.min_confidence,
            min_non_us_confidence=args.min_non_us_confidence,
            min_agreement=args.min_agreement,
        )
        _write_json(args.out_dir / "en-accent-preds.json", preds)
        _write_json(args.out_dir / "en-accent-report.json", report)
        print(json.dumps(report, indent=2), flush=True)
        return
    selected, voice_meta = _select_en_clips(args.v4_root, args.clips_per_voice)
    print(
        f"Selected {len(selected):,} clips across {len(voice_meta):,} EN voices in "
        f"{time.perf_counter() - t0:.1f}s",
        flush=True,
    )

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    use_bf16 = device.type == "cuda" and torch.cuda.is_bf16_supported()
    print(f"Loading Mimi + {args.model_dir} on {device} (bf16={use_bf16})...", flush=True)

    # Load Mimi decoder via repo helper (same as rc/multilingual_v4/samples.py)
    import torchaudio
    from pocket_tts.modules.stateful_module import init_states
    from transformers import AutoModelForAudioClassification
    from training.modules.builders import build_models
    from pokka.train_lib.pretrain import load_args

    mimi_args = load_args("training/configs/pretrain.yaml")
    _, mimi, _ = build_models(mimi_args)
    mimi = mimi.float().eval().to(device)

    model = (
        AutoModelForAudioClassification.from_pretrained(
            str(args.model_dir), local_files_only=True
        )
        .eval()
        .to(device)
    )
    id2label = {int(k): v.lower() for k, v in model.config.id2label.items()}
    print(f"Classifier id2label={id2label}", flush=True)

    resampler = torchaudio.transforms.Resample(24000, 16000).to(device)

    # Group selected clips by shard so each safetensors shard is read only once!
    by_shard: dict[int, list[dict]] = defaultdict(list)
    for item in selected:
        by_shard[item["shard_idx"]].append(item)

    latents_queue: list[tuple[str, np.ndarray]] = []
    for shard_idx in sorted(by_shard):
        items = by_shard[shard_idx]
        shard = load_np_safetensors(items[0]["shard_path"])
        offs = shard["latent_offsets"]
        lat_arr = shard["latent"]
        for it in items:
            j = it["local_idx"]
            lo, hi = int(offs[j]), int(offs[j + 1])
            z = lat_arr[lo:hi]
            if len(z) > _MAX_FRAMES:
                off = (len(z) - _MAX_FRAMES) // 2
                z = z[off : off + _MAX_FRAMES]
            latents_queue.append((it["voice_key"], np.array(z, dtype=np.float32, copy=True)))

    # Sort by frame length for minimal padding waste during batched GPU decode + inference.
    latents_queue.sort(key=lambda pair: len(pair[1]))

    voice_probs: dict[str, list[np.ndarray]] = defaultdict(list)
    infer_t0 = time.perf_counter()
    scored = 0

    for b_start in range(0, len(latents_queue), args.batch_size):
        batch = latents_queue[b_start : b_start + args.batch_size]
        B = len(batch)
        lens_frames = [len(z) for _, z in batch]
        max_f = max(lens_frames)
        z_pad = torch.zeros((B, max_f, 32), dtype=torch.float32, device=device)
        for bi, (_, z) in enumerate(batch):
            z_pad[bi, : len(z)] = torch.from_numpy(z)

        # Batched Mimi decode -> [B, 1, T_24k]
        st = init_states(
            mimi, B, (max_f + 8) * round(mimi.encoder_frame_rate / mimi.frame_rate)
        )
        wav_24k = mimi.decode_from_latent(z_pad, st)[:, 0, :]  # [B, T_24k]
        wav_16k = resampler(wav_24k)  # [B, T_16k]

        lens_16k = torch.tensor(
            [max(1, int(round(f * 16000.0 / 12.5))) for f in lens_frames],
            device=device,
            dtype=torch.long,
        ).clamp(max=wav_16k.shape[1])

        if wav_16k.shape[1] < _MIN_SAMPLES_16K:
            wav_16k = torch.nn.functional.pad(
                wav_16k, (0, _MIN_SAMPLES_16K - wav_16k.shape[1])
            )

        T = wav_16k.shape[1]
        pos = torch.arange(T, device=device)[None, :]
        attn_mask = (pos < lens_16k[:, None]).long()
        mask_f = attn_mask.float()
        denom = mask_f.sum(dim=1, keepdim=True).clamp(min=1.0)
        mean = (wav_16k * mask_f).sum(dim=1, keepdim=True) / denom
        var = (((wav_16k - mean) * mask_f) ** 2).sum(dim=1, keepdim=True) / denom
        x = ((wav_16k - mean) / torch.sqrt(var + 1e-7)) * mask_f

        if use_bf16:
            with torch.amp.autocast("cuda", dtype=torch.bfloat16):
                logits = model(input_values=x, attention_mask=attn_mask).logits
        else:
            logits = model(input_values=x, attention_mask=attn_mask).logits
        probs = torch.softmax(logits.float(), dim=-1).cpu().numpy()

        for (vk, _), p_vec in zip(batch, probs, strict=True):
            voice_probs[vk].append(p_vec)
        scored += B
        if scored % 2048 < args.batch_size or scored == len(latents_queue):
            dt = time.perf_counter() - infer_t0
            print(
                f"Scored {scored}/{len(latents_queue)} clips ({scored / max(dt, 1e-6):.0f} clips/s)",
                flush=True,
            )

    preds, report = aggregate_en_voice_predictions(
        voice_probs,
        voice_meta,
        id2label,
        min_confidence=args.min_confidence,
        min_non_us_confidence=args.min_non_us_confidence,
        min_agreement=args.min_agreement,
    )
    report["clips_scored"] = scored
    report["elapsed_seconds"] = round(time.perf_counter() - t0, 2)

    raw_summary = {
        vk: {
            "source": voice_meta[vk]["source"],
            "speaker": voice_meta[vk]["speaker"],
            "total_seconds": round(voice_meta[vk]["total_seconds"], 2),
            "n_clips": len(plist),
            "mean_probs": {
                id2label[i]: round(float(np.mean([p[i] for p in plist])), 4)
                for i in range(len(id2label))
            },
        }
        for vk, plist in voice_probs.items()
    }

    _write_json(args.out_dir / "en-voice-raw-scores.json", raw_summary)
    _write_json(args.out_dir / "en-accent-preds.json", preds)
    _write_json(args.out_dir / "en-accent-report.json", report)
    print(json.dumps(report, indent=2), flush=True)


if __name__ == "__main__":
    main()
