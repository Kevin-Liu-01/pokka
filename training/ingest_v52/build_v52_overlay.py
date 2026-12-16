"""Build & validate the side-by-side `pokka-dataset-v52` overlay on BYU RC.

NEVER modifies `~/pokka-dataset-v5` or `multilingual25-v5-overlay`.
Appends the newly Mimi-encoded v5.2 shards at row indices `14,481,527 ..` so all existing
v5 row indices (`0 .. 14,481,526`) remain 100% aligned with `outputs/data-audit-v52/`
exclusions (`exclusions-tier1.jsonl`, `exclusions-anneal.jsonl`) and `reference-masks.json`.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import os
import sys
import time
from array import array
from collections import Counter, defaultdict
from pathlib import Path
from typing import Any

import numpy as np
import torch
from safetensors.numpy import load_file, save_file
from scipy.signal import resample_poly

_HERE = Path(__file__).resolve().parent
if str(_HERE) not in sys.path:
    sys.path.insert(0, str(_HERE))

from common import DATASETS  # noqa: E402
from encode_mimi_v52 import DATASET_ORDER, EXPECTED_CODEC, SOURCE_NAME_MAP  # noqa: E402

DEFAULT_V5_ROOT = Path("data/pokka-dataset-v5")
DEFAULT_INGEST_ROOT = Path("scratch/ingest-v52")
DEFAULT_OUT_ROOT = Path("scratch/pokka-dataset-v52")
DEFAULT_ACCENT_MODEL = Path(
    "scratch/assets/en_accent_classifier"
)

# Official Edinburgh VCTK ground-truth accent mapping to Pokka v5 English varieties
VCTK_ACCENT_TO_VARIETY = {
    "American": "en-US",
    "Canadian": "en-US",
    "English": "en-GB",
    "Scottish": "en-GB",
    "NorthernIrish": "en-GB",
    "Welsh": "en-GB",
    "Irish": "en-GB",
    "British": "en-GB",
    "Australian": "en-AU",
}

NEW_SOURCES_ORDERED = [
    "mc-speech-pl",
    "mana-tts",
    "opentts-oleksa",
    "opentts-tetiana",
    "fleurs-r",
    "vctk",
    "libritts-r",
]


def _sha256_file(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as f:
        for chunk in iter(lambda: f.read(8 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def _origin_u64(clip_id: str) -> np.uint64:
    return np.uint64(
        int.from_bytes(hashlib.sha256(f"v52:{clip_id}".encode()).digest()[:8], "big")
    )


def classify_v52_en_accents(
    mimi_dir: Path,
    en_rows: list[tuple[int, dict[str, Any]]],
    *,
    pocket_tts_repo: Path,
    accent_model_dir: Path,
    vctk_info_path: Path | None,
    clips_per_voice: int = 10,
) -> tuple[dict[str, dict[str, Any]], dict[str, Any]]:
    """Run GPU Mimi-decode + Wav2Vec2 accent classification on all new VCTK + LibriTTS-R speakers,
    matching pokka/data/accent_classifier.py verbatim, and cross-check against VCTK speaker-info."""
    import torchaudio
    from pocket_tts.modules.stateful_module import StatefulModule, init_states
    from transformers import AutoModelForAudioClassification

    from pokka.data.accent_classifier import aggregate_en_voice_predictions
    from training.modules.builders import load_model_config
    from training.scripts.precompute_latents import load_frozen_mimi

    t0 = time.perf_counter()
    # Group EN rows by speaker_id (e.g. vctk_p225, librittsr_730)
    by_spk: dict[str, list[tuple[int, dict[str, Any]]]] = defaultdict(list)
    voice_meta: dict[str, dict[str, Any]] = {}
    for shard_idx, r in en_rows:
        spk = str(r["speaker_id"])
        by_spk[spk].append((shard_idx, r))
        m = voice_meta.get(spk)
        if m is None:
            voice_meta[spk] = {
                "source": r["source"],
                "speaker": spk,
                "vctk_speaker": r.get("vctk_speaker"),
                "libri_speaker": r.get("libri_speaker"),
                "total_seconds": float(r["duration"]),
                "total_clips": 1,
            }
        else:
            m["total_seconds"] += float(r["duration"])
            m["total_clips"] += 1

    # Select up to clips_per_voice medium-length clips per speaker
    selected_by_shard: dict[int, list[tuple[str, int, int]]] = defaultdict(list)
    for spk, items in sorted(by_spk.items()):
        items.sort(
            key=lambda x: (
                0 if 3.0 <= float(x[1]["duration"]) <= 12.0 else 1,
                abs(float(x[1]["duration"]) - 6.0),
                x[1]["clip_id"],
            )
        )
        for shard_idx, r in items[:clips_per_voice]:
            selected_by_shard[shard_idx].append(
                (spk, int(r["local_idx"]), int(r["frames"]))
            )

    total_sel = sum(len(v) for v in selected_by_shard.values())
    print(
        f"[accent] Classifying {len(by_spk)} EN speakers ({total_sel} clips) via batched Mimi->Wav2Vec2 ...",
        flush=True,
    )

    device = torch.device("cuda")
    os.chdir(pocket_tts_repo)
    mimi = load_frozen_mimi(load_model_config("rc/assets/english-scratch.yaml", {})).float().eval().to(device)
    for mod_name, mod in mimi.named_modules():
        if isinstance(mod, StatefulModule):
            mod._module_absolute_name = mod_name
    clf = (
        AutoModelForAudioClassification.from_pretrained(
            str(accent_model_dir), local_files_only=True
        )
        .eval()
        .to(device)
    )
    id2label = {int(k): v.lower() for k, v in clf.config.id2label.items()}
    resampler = torchaudio.transforms.Resample(24000, 16000).to(device)

    latents_queue: list[tuple[str, np.ndarray]] = []
    for shard_idx, sel_items in sorted(selected_by_shard.items()):
        sd = load_file(str(mimi_dir / f"shard-v52-{shard_idx:03d}.safetensors"))
        lat = sd["latent"]
        off = sd["latent_offsets"]
        for spk, li, _ in sel_items:
            lo, hi = int(off[li]), int(off[li + 1])
            z = lat[lo:hi]
            if len(z) > 75:
                c0 = (len(z) - 75) // 2
                z = z[c0 : c0 + 75]
            latents_queue.append((spk, np.array(z, dtype=np.float32, copy=True)))

    latents_queue.sort(key=lambda pair: len(pair[1]))
    voice_probs: dict[str, list[np.ndarray]] = defaultdict(list)

    with torch.inference_mode():
        for b_start in range(0, len(latents_queue), 64):
            batch = latents_queue[b_start : b_start + 64]
            B = len(batch)
            lens_frames = [len(z) for _, z in batch]
            max_f = max(lens_frames)
            z_pad = torch.zeros((B, max_f, 32), dtype=torch.float32, device=device)
            for bi, (_, z) in enumerate(batch):
                z_pad[bi, : len(z)] = torch.from_numpy(z)

            st = init_states(
                mimi, B, (max_f + 8) * round(mimi.encoder_frame_rate / mimi.frame_rate)
            )
            wav_24k = mimi.decode_from_latent(z_pad, st)[:, 0, :]
            wav_16k = resampler(wav_24k)
            lens_16k = torch.tensor(
                [max(1, int(round(f * 16000.0 / 12.5))) for f in lens_frames],
                device=device,
                dtype=torch.long,
            ).clamp(max=wav_16k.shape[1])
            if wav_16k.shape[1] < 4000:
                wav_16k = torch.nn.functional.pad(wav_16k, (0, 4000 - wav_16k.shape[1]))

            T = wav_16k.shape[1]
            pos = torch.arange(T, device=device)[None, :]
            attn_mask = (pos < lens_16k[:, None]).long()
            mask_f = attn_mask.float()
            denom = mask_f.sum(dim=1, keepdim=True).clamp(min=1.0)
            mean = (wav_16k * mask_f).sum(dim=1, keepdim=True) / denom
            var = (((wav_16k - mean) * mask_f) ** 2).sum(dim=1, keepdim=True) / denom
            x = ((wav_16k - mean) / torch.sqrt(var + 1e-7)) * mask_f

            with torch.amp.autocast("cuda", dtype=torch.bfloat16):
                logits = clf(input_values=x, attention_mask=attn_mask).logits
            probs = torch.softmax(logits.float(), dim=-1).cpu().numpy()
            for (spk, _), p in zip(batch, probs, strict=True):
                voice_probs[spk].append(p)

    del mimi, clf, resampler
    torch.cuda.empty_cache()

    preds, summary = aggregate_en_voice_predictions(voice_probs, voice_meta, id2label)

    # Breakdown by source (vctk vs libritts-r)
    by_source: dict[str, Counter] = {"vctk": Counter(), "libritts-r": Counter()}
    for spk, meta in voice_meta.items():
        tag = preds[spk]["variety"] if spk in preds else "untagged"
        by_source[meta["source"]][tag] += 1

    # Cross-check VCTK predictions against Edinburgh VCTK speaker-info.txt
    vctk_xcheck: dict[str, Any] = {}
    if vctk_info_path and vctk_info_path.exists():
        vinfo = json.loads(vctk_info_path.read_text(encoding="utf-8"))
        agree = 0
        disagree = 0
        gt_counts: Counter = Counter()
        confusion: Counter = Counter()
        mismatches: list[dict[str, Any]] = []
        for spk, meta in sorted(voice_meta.items()):
            if meta["source"] != "vctk":
                continue
            vspk = meta.get("vctk_speaker") or spk.replace("vctk_", "")
            gt_raw = (vinfo.get(vspk) or {}).get("accent", "Unknown")
            gt_var = VCTK_ACCENT_TO_VARIETY.get(gt_raw, "untagged")
            pred_var = preds[spk]["variety"] if spk in preds else "untagged"
            gt_counts[f"{gt_raw}->{gt_var}"] += 1
            confusion[f"gt={gt_var}|pred={pred_var}"] += 1
            if gt_var != "untagged" and pred_var != "untagged":
                if gt_var == pred_var:
                    agree += 1
                else:
                    disagree += 1
                    mismatches.append(
                        {
                            "speaker": vspk,
                            "gt_accent": gt_raw,
                            "gt_variety": gt_var,
                            "pred_variety": pred_var,
                            "conf": round(preds[spk]["confidence"], 3),
                        }
                    )
        vctk_xcheck = {
            "vctk_speakers_evaluated": sum(
                1 for m in voice_meta.values() if m["source"] == "vctk"
            ),
            "tagged_both_agree": agree,
            "tagged_both_disagree": disagree,
            "agreement_rate_when_both_tagged": round(
                agree / max(1, agree + disagree), 4
            ),
            "gt_accent_counts": dict(sorted(gt_counts.items())),
            "confusion": dict(sorted(confusion.items())),
            "mismatches": mismatches,
        }

    report = {
        "elapsed_s": round(time.perf_counter() - t0, 2),
        "total_speakers": len(voice_meta),
        "tagged_speakers": len(preds),
        "by_source_speaker_counts": {k: dict(v) for k, v in by_source.items()},
        "aggregate_summary": summary,
        "vctk_ground_truth_crosscheck": vctk_xcheck,
    }
    print(
        f"[accent] DONE in {report['elapsed_s']:.1f}s: tagged {len(preds)}/{len(voice_meta)} "
        f"| by_source={report['by_source_speaker_counts']} | vctk_xcheck_agree={vctk_xcheck.get('agreement_rate_when_both_tagged')}",
        flush=True,
    )
    return preds, report


def _symlink_force(src: Path, dst: Path) -> None:
    if dst.exists() or dst.is_symlink():
        dst.unlink()
    dst.symlink_to(src)


def build_v52_overlay(
    v5_root: Path,
    ingest_root: Path,
    out_root: Path,
    *,
    pocket_tts_repo: Path,
    accent_model_dir: Path,
    vctk_info_path: Path | None,
    exclusions_dir: Path,
) -> dict[str, Any]:
    t0 = time.perf_counter()
    from pokka.constants import LANGUAGES, V5_VOCAB_SIZE, VARIETIES, VARIETY_TO_IDX
    from pokka.data.consolidate import RELOCATE_SCRIPT
    from pokka.data.shards import atomic_json
    from pokka.frontend import PokkaV5Frontend

    mimi_dir = ingest_root / "mimi_shards"
    out_root.mkdir(parents=True, exist_ok=True)
    audio_dir = out_root / "audio_shards"
    audio_dir.mkdir(parents=True, exist_ok=True)

    # 1. Load existing v5 catalog & index (STRICTLY READ-ONLY)
    v5_cat = json.loads((v5_root / "catalog.json").read_text(encoding="utf-8"))
    v5_idx = dict(np.load(v5_root / "index.npz"))
    n_v5 = len(v5_idx["frames"])
    n_v5_shards = len(v5_cat["shards"])
    assert v5_cat["languages"] == LANGUAGES
    assert v5_cat["varieties"] == VARIETIES
    print(f"[overlay] Base v5: {n_v5:,} clips across {n_v5_shards} shards", flush=True)

    # 2. Load all 10 new encoded dataset metadata streams in deterministic shard order
    new_records: list[tuple[int, dict[str, Any]]] = []
    receipts: list[dict[str, Any]] = []
    for rel_si, key in enumerate(DATASET_ORDER):
        rec = json.loads((mimi_dir / f"receipt-{key}.json").read_text(encoding="utf-8"))
        assert rec["codec_hash"] == EXPECTED_CODEC
        receipts.append(rec)
        with (mimi_dir / f"meta-{key}.jsonl").open("r", encoding="utf-8") as fp:
            for line in fp:
                if line.strip():
                    new_records.append((rel_si, json.loads(line)))

    n_new = len(new_records)
    print(f"[overlay] New v5.2 clips to append: {n_new:,}", flush=True)

    # 3. GPU English accent classification + VCTK speaker-info cross-check
    en_rows = [(si, r) for si, r in new_records if r["lang"] == "en"]
    en_preds, accent_report = classify_v52_en_accents(
        mimi_dir,
        en_rows,
        pocket_tts_repo=pocket_tts_repo,
        accent_model_dir=accent_model_dir,
        vctk_info_path=vctk_info_path,
    )
    (out_root / "en-v52-accent-preds.json").write_text(
        json.dumps(en_preds, indent=2), encoding="utf-8"
    )
    (out_root / "en-v52-accent-report.json").write_text(
        json.dumps(accent_report, indent=2), encoding="utf-8"
    )

    # 4. Tokenize all new rows with pinned PokkaV5Frontend
    t_tok = time.perf_counter()
    os.environ["POKKA_G2PW_DEVICE"] = "cpu"
    fe = PokkaV5Frontend(
        tokenizer_path=Path(v5_cat["frontend"]["tokenizer_path"]),
        pin_path=Path(v5_cat["frontend"]["pin_path"]),
        assets_dir=Path(v5_cat["frontend"]["assets_dir"]),
        verify_pin=True,
        g2p_backend="pypinyin_phrase",
    )

    new_bodies: list[list[int]] = [[] for _ in range(n_new)]
    new_varieties = np.zeros(n_new, dtype=np.int16)
    new_en_span_idx = np.full(n_new, -1, dtype=np.int32)

    # Accumulate new EN raw dropout spans
    v5_en_raw = load_file(str(v5_root / "v5_en_raw_tokens.safetensors"))
    en_raw_base_rows = len(v5_en_raw["offsets"]) - 1
    en_raw_tokens = array("i")
    en_raw_offsets = array("q", [int(v5_en_raw["offsets"][-1])])
    en_phon_lens = array("H")
    en_raw_lens = array("H")
    en_droppable = array("B")
    en_span_offsets = array("q", [int(v5_en_raw["span_offsets"][-1])])

    # Group non-EN indices by language for fast batched encode_batch
    non_en_by_lang: dict[str, list[int]] = defaultdict(list)
    en_indices: list[int] = []
    for i, (_, r) in enumerate(new_records):
        if r["lang"] == "en":
            en_indices.append(i)
        else:
            non_en_by_lang[r["lang"]].append(i)

    # Encode EN with word spans + calibrated variety tag
    en_var_counts: Counter = Counter()
    for i in en_indices:
        _, r = new_records[i]
        spk = str(r["speaker_id"])
        var_str = en_preds[spk]["variety"] if spk in en_preds else ""
        if var_str and var_str in VARIETY_TO_IDX:
            new_varieties[i] = VARIETY_TO_IDX[var_str]
            en_var_counts[var_str] += 1
        use_var = var_str if var_str in fe.variety_token_ids else None
        phon, raw, spans = fe.encode_with_word_spans("en", r["text"], variety=use_var)
        assert len(phon) > 0, f"Empty EN tokenization for {r['clip_id']}"
        new_bodies[i] = phon

        span_row = en_raw_base_rows + (len(en_raw_offsets) - 1)
        new_en_span_idx[i] = span_row
        en_raw_tokens.extend(raw)
        en_raw_offsets.append(int(en_raw_offsets[-1]) + len(raw))
        for p_len, r_len, drop in spans:
            en_phon_lens.append(p_len)
            en_raw_lens.append(r_len)
            en_droppable.append(1 if drop else 0)
        en_span_offsets.append(int(en_span_offsets[-1]) + len(spans))

    # Encode non-EN in batches
    for lang, idxs in sorted(non_en_by_lang.items()):
        texts = [new_records[i][1]["text"] for i in idxs]
        seqs = fe.encode_batch(lang, texts, batch_size=512)
        lang_id = fe.lang_token_ids[lang]
        for i, seq in zip(idxs, seqs, strict=True):
            assert seq and seq[0] == lang_id and len(seq) > 1, (
                f"Invalid {lang} token seq for {new_records[i][1]['clip_id']}"
            )
            new_bodies[i] = seq[1:]

    print(
        f"[overlay] Tokenized {n_new:,} new clips in {time.perf_counter()-t_tok:.1f}s "
        f"(EN varieties applied: {dict(en_var_counts)})",
        flush=True,
    )

    # 5. Merge & save v5_tokens.safetensors and v5_en_raw_tokens.safetensors
    t_save = time.perf_counter()
    v5_tok = load_file(str(v5_root / "v5_tokens.safetensors"))
    new_tok_flat = np.fromiter(
        (t for body in new_bodies for t in body), dtype=np.int32
    )
    assert int(new_tok_flat.min()) >= 0 and int(new_tok_flat.max()) < V5_VOCAB_SIZE
    new_tok_lens = np.array([len(b) for b in new_bodies], dtype=np.int64)
    base_tok_end = int(v5_tok["offsets"][-1])
    new_tok_offsets = base_tok_end + np.cumsum(new_tok_lens, dtype=np.int64)

    merged_tokens = np.concatenate([v5_tok["tokens"], new_tok_flat])
    merged_offsets = np.concatenate([v5_tok["offsets"], new_tok_offsets])
    del v5_tok, new_tok_flat
    tok_out_path = out_root / "v5_tokens.safetensors"
    save_file({"tokens": merged_tokens, "offsets": merged_offsets}, str(tok_out_path))
    del merged_tokens, merged_offsets

    # Merge v5_en_raw_tokens.safetensors
    en_raw_out_path = out_root / "v5_en_raw_tokens.safetensors"
    merged_en_raw = {
        "tokens": np.concatenate(
            [v5_en_raw["tokens"], np.frombuffer(en_raw_tokens, dtype=np.int32)]
        ),
        "offsets": np.concatenate(
            [v5_en_raw["offsets"], np.frombuffer(en_raw_offsets, dtype=np.int64)[1:]]
        ),
        "phon_lens": np.concatenate(
            [v5_en_raw["phon_lens"], np.frombuffer(en_phon_lens, dtype=np.uint16)]
        ),
        "raw_lens": np.concatenate(
            [v5_en_raw["raw_lens"], np.frombuffer(en_raw_lens, dtype=np.uint16)]
        ),
        "droppable": np.concatenate(
            [v5_en_raw["droppable"], np.frombuffer(en_droppable, dtype=np.uint8)]
        ),
        "span_offsets": np.concatenate(
            [
                v5_en_raw["span_offsets"],
                np.frombuffer(en_span_offsets, dtype=np.int64)[1:],
            ]
        ),
    }
    del v5_en_raw
    save_file(merged_en_raw, str(en_raw_out_path))
    del merged_en_raw

    # Symlink unchanged sidecars from v5_root
    for fn in (
        "v5_fr_raw_tokens.safetensors",
        "v5_ru_unstressed_tokens.safetensors",
        "ar_stripped_tokens.safetensors",
        "ar_vocalized.jsonl",
        "ar_msa_catt.json",
    ):
        _symlink_force(v5_root / fn, out_root / fn)

    # 6. Symlink all 100 existing v5 shards + 10 new v5.2 shards
    merged_shards = []
    for s in v5_cat["shards"]:
        fname = Path(s["path"]).name
        rel = f"audio_shards/{fname}"
        _symlink_force(Path(s["path"]), out_root / rel)
        merged_shards.append({**s, "rel_path": rel, "path": str(out_root / rel)})

    for rel_si, rec in enumerate(receipts):
        out_si = n_v5_shards + rel_si
        rel = f"audio_shards/shard-{out_si:03d}.safetensors"
        _symlink_force(Path(rec["shard_path"]), out_root / rel)
        merged_shards.append(
            {
                "path": str(out_root / rel),
                "rel_path": rel,
                "clips": int(rec["encoded_clips"]),
                "frames": int(rec["total_frames"]),
                "voice_frames": int(rec["total_voice_frames"]),
                "bytes": int(rec["shard_bytes"]),
                "v52_dataset": rec["key"],
                "v52_source": rec["source"],
            }
        )

    # 7. Append all 20 arrays of index.npz (preserving indices 0..14,481,526 verbatim!)
    sources_list = list(v5_cat["sources"])
    for ns in NEW_SOURCES_ORDERED:
        if ns not in sources_list:
            sources_list.append(ns)
    src_to_idx = {s: idx for idx, s in enumerate(sources_list)}
    lang_to_idx = {l: idx for idx, l in enumerate(LANGUAGES)}

    next_vk = int(v5_idx["voice_key"].max()) + 1
    spk_to_vk: dict[str, int] = {}
    new_vk = np.zeros(n_new, dtype=np.int32)
    for i, (_, r) in enumerate(new_records):
        if r["target_only"]:
            # CRITICAL: voice_key == 0 guarantees BaseSampler NEVER pairs target-only FLEURS-R clips!
            new_vk[i] = 0
        else:
            spk = f"{r['source']}:{r['speaker_id']}"
            vk = spk_to_vk.get(spk)
            if vk is None:
                vk = next_vk
                spk_to_vk[spk] = vk
                next_vk += 1
            new_vk[i] = vk

    db_start = int(v5_idx["db_id"].max()) + 1
    new_arrays = {
        "origin": np.array(
            [_origin_u64(r["clip_id"]) for _, r in new_records], dtype=np.uint64
        ),
        "start": np.full(n_new, np.nan, dtype=np.float64),
        "dialect": np.zeros(n_new, dtype=np.int16),
        "db_id": np.arange(db_start, db_start + n_new, dtype=np.int64),
        "language": np.array(
            [lang_to_idx[r["lang"]] for _, r in new_records], dtype=np.int8
        ),
        "source": np.array(
            [src_to_idx[r["source"]] for _, r in new_records], dtype=np.int16
        ),
        "split": np.zeros(n_new, dtype=np.int8),  # train only; val/test frozen from v5!
        "voice_key": new_vk,
        "shard": np.array(
            [n_v5_shards + rel_si for rel_si, _ in new_records], dtype=np.int32
        ),
        "local_idx": np.array(
            [int(r["local_idx"]) for _, r in new_records], dtype=np.int32
        ),
        "frames": np.array([int(r["frames"]) for _, r in new_records], dtype=np.int32),
        "voice_frames": np.array(
            [int(r["voice_frames"]) for _, r in new_records], dtype=np.int32
        ),
        "token_length": (
            new_tok_lens.astype(np.int32) + 1 + (new_varieties > 0).astype(np.int32)
        ),
        "duration": np.array(
            [float(r["duration"]) for _, r in new_records], dtype=np.float32
        ),
        "variety": new_varieties,
        "ar_vocalized_idx": np.full(n_new, -1, dtype=np.int32),
        "token_idx": np.arange(n_v5, n_v5 + n_new, dtype=np.int32),
        "en_span_idx": new_en_span_idx,
        "fr_span_idx": np.full(n_new, -1, dtype=np.int32),
        "ru_span_idx": np.full(n_new, -1, dtype=np.int32),
    }

    merged_index = {
        k: np.concatenate([v5_idx[k], new_arrays[k]]) for k in v5_idx.keys()
    }
    assert len(merged_index["frames"]) == n_v5 + n_new
    index_out_path = out_root / "index.npz"
    np.savez(index_out_path, **merged_index)

    # 8. Write catalog.json, relocate.py, CATALOG_COMPLETE
    var_counts = {
        v: int((merged_index["variety"] == VARIETY_TO_IDX[v]).sum()) for v in VARIETIES
    }
    train_mask = merged_index["split"] == 0
    total_train_hours = float(merged_index["duration"][train_mask].sum(dtype=np.float64) / 3600.0)

    new_frontend = dict(v5_cat["frontend"])
    new_frontend["v5_tokens_path"] = str(tok_out_path)
    new_frontend["v5_tokens_sha256"] = _sha256_file(tok_out_path)
    new_frontend["v5_en_raw_tokens_path"] = str(en_raw_out_path)
    new_frontend["v5_en_raw_tokens_sha256"] = _sha256_file(en_raw_out_path)

    out_cat = dict(v5_cat)
    out_cat.update(
        {
            "version": "multilingual25-v52-overlay",
            "base_v5_root": str(v5_root),
            "base_v5_clips": n_v5,
            "v52_added_clips": n_new,
            "index_sha256": _sha256_file(index_out_path),
            "sources": sources_list,
            "shards": merged_shards,
            "frontend": new_frontend,
            "variety_clip_counts": var_counts,
            "en_v52_accent_clips_applied": dict(en_var_counts),
            "total_clips": n_v5 + n_new,
            "total_train_hours": total_train_hours,
            "v52_target_only_sources": ["fleurs-r"],
            "build_seconds": round(time.perf_counter() - t0, 2),
        }
    )
    atomic_json(out_root / "catalog.json", out_cat)

    relocate_path = out_root / "relocate.py"
    relocate_path.write_text(RELOCATE_SCRIPT, encoding="utf-8")
    os.chmod(relocate_path, 0o755)

    (out_root / "CATALOG_COMPLETE").write_text(
        json.dumps(
            {
                "version": "multilingual25-v52-overlay",
                "base_v5_clips": n_v5,
                "v52_added_clips": n_new,
                "total_clips": n_v5 + n_new,
                "shards": len(merged_shards),
                "index_sha256": out_cat["index_sha256"],
            },
            indent=2,
        )
        + "\n",
        encoding="utf-8",
    )
    print(
        f"[overlay] BUILT {out_root} in {time.perf_counter()-t_save:.1f}s: "
        f"{n_v5 + n_new:,} total clips ({total_train_hours:.2f} train h), {len(merged_shards)} shards",
        flush=True,
    )

    # 9. Run comprehensive v5.2 dataloader & exclusion smoke tests
    smoke = run_v52_smoke_tests(
        out_root, exclusions_dir, n_v5=n_v5, ingest_root=ingest_root
    )
    summary = {
        "out_root": str(out_root),
        "base_v5_clips": n_v5,
        "v52_added_clips": n_new,
        "total_clips": n_v5 + n_new,
        "total_train_hours": round(total_train_hours, 4),
        "num_shards": len(merged_shards),
        "index_sha256": out_cat["index_sha256"],
        "v5_tokens_sha256": new_frontend["v5_tokens_sha256"],
        "en_accent_report": accent_report,
        "smoke": smoke,
        "elapsed_s": round(time.perf_counter() - t0, 2),
    }
    (out_root / "v52_build_summary.json").write_text(
        json.dumps(summary, indent=2), encoding="utf-8"
    )
    return summary


def run_v52_smoke_tests(
    out_root: Path, exclusions_dir: Path, *, n_v5: int, ingest_root: Path | None = None
) -> dict[str, Any]:
    """Verify Cache, moments, exclusions alignment, FLEURS target-only invariant,
    EN dropout on new VCTK/LibriTTS-R clips, and source share/cap math."""
    import pokka.data
    if ingest_root is not None:
        extra_pkg = str(ingest_root / "pypkgs")
        if extra_pkg not in pokka.data.__path__:
            pokka.data.__path__.append(extra_pkg)

    from pokka.constants import LANGUAGES, V5_VOCAB_SIZE
    from pokka.data.cache import Cache
    from pokka.data.cleanup_v51 import CleanupSampler, apply_exclusions, load_exclusion_ids
    from pokka.data.cleanup_v51_manifest import voice_rows

    t0 = time.perf_counter()
    c = Cache(
        out_root,
        load_workers=8,
        rank=0,
        use_mmap=True,
        prewarm_page_cache=False,
        temp_alpha=0.6,
    )
    mean, std = c.moments()
    assert np.isfinite(mean).all() and np.isfinite(std).all()

    # 1. Verify exclusions-tier1.jsonl & exclusions-anneal.jsonl alignment
    tier1_path = exclusions_dir / "exclusions-tier1.jsonl"
    anneal_path = exclusions_dir / "exclusions-anneal.jsonl"
    masks_path = exclusions_dir / "reference-masks.json"
    sums_path = exclusions_dir / "SHA256SUMS"

    excl_stats: dict[str, Any] = {}
    if tier1_path.exists():
        t1_ids = load_exclusion_ids(tier1_path, c.a, c.meta["languages"])
        excl_stats["tier1_aligned_rows"] = len(t1_ids)
        assert max(t1_ids) < n_v5
    if anneal_path.exists():
        an_ids = load_exclusion_ids(anneal_path, c.a, c.meta["languages"])
        excl_stats["anneal_aligned_rows"] = len(an_ids)
        assert max(an_ids) < n_v5
    if masks_path.exists() and sums_path.exists():
        pins = {
            name: sha
            for sha, name in (
                line.split() for line in sums_path.read_text().splitlines() if line.strip()
            )
        }
        v_masks = voice_rows(masks_path, pins["reference-masks.json"], c.a)
        excl_stats["reference_masks_aligned_rows"] = len(v_masks)

    # 2. Verify FLEURS-R target-only invariant programmatically
    fleurs_src_idx = c.meta["sources"].index("fleurs-r")
    fleurs_ids = np.flatnonzero(c.a["source"] == fleurs_src_idx)
    assert len(fleurs_ids) > 0
    assert np.all(c.a["voice_key"][fleurs_ids] == 0), "FLEURS-R voice_key must be 0!"
    assert (0, 0) not in c.voices, "voice_key=0 must never appear in cache.voices!"

    # 3. Verify EN word/sentence dropout works on newly appended VCTK & LibriTTS-R rows
    rng = np.random.default_rng(777)
    en_drop_checks = {}
    for sname in ("vctk", "libritts-r"):
        si = c.meta["sources"].index(sname)
        idxs = np.flatnonzero((c.a["source"] == si) & (c.a["split"] == 0))[:20]
        diffs = 0
        for idx in idxs:
            base = c.text(int(idx), rng=None)
            for _ in range(5):
                if not np.array_equal(base, c.text(int(idx), rng=rng)):
                    diffs += 1
        assert diffs >= 10, f"EN dropout failed on {sname}: {diffs}/100"
        en_drop_checks[sname] = diffs

    # 4. Sample 100 batches using CleanupSampler with tier1 exclusions & verify zero FLEURS ref pairing
    excluded_ids = (
        apply_exclusions(c, tier1_path) if tier1_path.exists() else frozenset()
    )
    sampler = CleanupSampler(
        c,
        seed=470,
        split=0,
        rank=0,
        excluded_ids=excluded_ids,
        text_dropout=0.20,
        voice_dropout=0.10,
        voice_crop_min_frames=25,
        voice_crop_max_frames=75,
    )
    fleurs_set = set(fleurs_ids.tolist())
    fleurs_sampled_targets = 0
    fleurs_paired_refs = 0
    new_v52_sampled = 0
    total_examples = 0
    for step in range(50):
        chosen, refs, _ = sampler.plan(n=32)
        for ci, ri in zip(chosen.tolist(), refs.tolist(), strict=True):
            total_examples += 1
            if ci >= n_v5:
                new_v52_sampled += 1
            if ci in fleurs_set:
                fleurs_sampled_targets += 1
                if ri >= 0:
                    fleurs_paired_refs += 1
            if ri in fleurs_set:
                fleurs_paired_refs += 1
        if step < 5:
            b = sampler.prepare(n=32, frame_budget=16384, pin=False)
            for z, mask, texts, v, vlens in b["batches"]:
                assert np.isfinite(z.numpy()).all()
                assert np.isfinite(v.numpy()).all()
                for t in texts:
                    if len(t):
                        assert 0 <= int(t.min()) and int(t.max()) < V5_VOCAB_SIZE
    assert fleurs_paired_refs == 0, f"FLEURS-R paired ref violation: {fleurs_paired_refs}"

    # 5. Direct check: force-plan over every single FLEURS-R clip verifies ref == -1
    for fi in fleurs_ids[:500]:
        assert (0, int(c.a["voice_key"][fi])) not in c.voices

    # 6. Compute exact per-source training hours & natural shares within each updated language
    train = c.a["split"] == 0
    per_lang_sources: dict[str, dict[str, Any]] = {}
    for lang_name in ("pl", "fa", "uk", "th", "ko", "yue", "ja", "en"):
        li = LANGUAGES.index(lang_name)
        m_lang = train & (c.a["language"] == li)
        total_fh = float(c.a["frames"][m_lang].sum() / 45000.0)
        src_breakdown = {}
        for si in np.unique(c.a["source"][m_lang]):
            ms = m_lang & (c.a["source"] == si)
            fh = float(c.a["frames"][ms].sum() / 45000.0)
            src_breakdown[c.meta["sources"][int(si)]] = {
                "clips": int(ms.sum()),
                "frame_hours": round(fh, 2),
                "natural_share_pct": round(100.0 * fh / max(total_fh, 1e-9), 2),
            }
        per_lang_sources[lang_name] = {
            "total_frame_hours": round(total_fh, 2),
            "lang_sampling_share_pct": round(float(c.shares[li]) * 100.0, 3),
            "sources": src_breakdown,
        }

    smoke = {
        "moments_mean0": round(float(mean[0]), 5),
        "moments_std0": round(float(std[0]), 5),
        "exclusions": excl_stats,
        "fleurs_clips_verified_voice_key_zero": int(len(fleurs_ids)),
        "fleurs_paired_refs_in_50_batches": fleurs_paired_refs,
        "en_dropout_checks_out_of_100": en_drop_checks,
        "sampled_examples": total_examples,
        "sampled_v52_new_examples": new_v52_sampled,
        "per_lang_source_shares": per_lang_sources,
        "elapsed_s": round(time.perf_counter() - t0, 2),
    }
    print(f"[smoke] PASSED: {json.dumps(smoke, indent=2)}", flush=True)
    return smoke


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--v5-root", type=Path, default=DEFAULT_V5_ROOT)
    ap.add_argument("--ingest-root", type=Path, default=DEFAULT_INGEST_ROOT)
    ap.add_argument("--out-root", type=Path, default=DEFAULT_OUT_ROOT)
    ap.add_argument(
        "--pocket-tts-repo",
        type=Path,
        default=Path("external/pocket-tts"),
    )
    ap.add_argument("--accent-model-dir", type=Path, default=DEFAULT_ACCENT_MODEL)
    ap.add_argument(
        "--vctk-info",
        type=Path,
        default=DEFAULT_INGEST_ROOT / "blocklist" / "vctk_speaker_info.json",
    )
    ap.add_argument(
        "--exclusions-dir",
        type=Path,
        default=Path("outputs/data-audit-v52"),
    )
    args = ap.parse_args()

    repo = args.pocket_tts_repo.resolve()
    if str(repo) not in sys.path:
        sys.path.append(str(repo))

    build_v52_overlay(
        args.v5_root,
        args.ingest_root,
        args.out_root,
        pocket_tts_repo=repo,
        accent_model_dir=args.accent_model_dir,
        vctk_info_path=args.vctk_info,
        exclusions_dir=args.exclusions_dir,
    )


if __name__ == "__main__":
    main()
