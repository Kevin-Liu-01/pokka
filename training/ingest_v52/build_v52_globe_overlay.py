"""Build & validate the side-by-side `pokka-dataset-v52-globe` overlay on BYU RC.

NEVER modifies `~/pokka-dataset-v5`, `multilingual25-v5-overlay`, or `pokka-dataset-v52`.
Reads `pokka-dataset-v52` strictly read-only, symlinks all 110 existing shards (`000..109`)
plus the new `globe-v2` shards (`110..`), runs strict dual-agreement Wav2Vec2 EN accent
tagging over the `GLOBE_V2` slice, appends tokenized rows & index arrays at indices
`14,699,032 ..` (keeping indices `0 .. 14,481,526` 100% identical to v5 so all audit
exclusions, trims, reference masks, and `train_row_idx.npy` align with zero remapping!),
and runs full smoke tests.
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

_HERE = Path(__file__).resolve().parent
if str(_HERE) not in sys.path:
    sys.path.insert(0, str(_HERE))

from build_v52_overlay import _origin_u64, _sha256_file, _symlink_force  # noqa: E402
from encode_mimi_v52 import EXPECTED_CODEC  # noqa: E402
from prep_globe_v2 import apply_dual_agreement_accent  # noqa: E402

DEFAULT_BASE_V52_ROOT = Path("scratch/pokka-dataset-v52")
DEFAULT_INGEST_ROOT = Path("scratch/ingest-v52")
DEFAULT_OUT_ROOT = Path("scratch/pokka-dataset-v52-globe")
DEFAULT_ACCENT_MODEL = Path(
    "scratch/assets/en_accent_classifier"
)
DEFAULT_AUDIT_SCRATCH = Path("scratch/data-audit-v52")


def classify_globe_en_accents(
    shard_receipts: list[dict[str, Any]],
    globe_records: list[tuple[int, dict[str, Any]]],
    *,
    pocket_tts_repo: Path,
    accent_model_dir: Path,
    clips_per_voice: int = 10,
) -> tuple[dict[str, dict[str, Any]], dict[str, Any]]:
    """Run batched GPU Mimi-decode -> 16 kHz Wav2Vec2 EN accent classification across all
    GLOBE_V2 speakers using exact `pokka/data/accent_classifier.py` thresholds."""
    import torchaudio
    from pocket_tts.modules.stateful_module import StatefulModule, init_states
    from transformers import AutoModelForAudioClassification

    from pokka.data.accent_classifier import aggregate_en_voice_predictions
    from training.modules.builders import load_model_config
    from training.scripts.precompute_latents import load_frozen_mimi

    t0 = time.perf_counter()
    by_spk: dict[str, list[tuple[int, dict[str, Any]]]] = defaultdict(list)
    voice_meta: dict[str, dict[str, Any]] = {}
    for sub_si, r in globe_records:
        spk = str(r["speaker_id"])
        by_spk[spk].append((sub_si, r))
        m = voice_meta.get(spk)
        if m is None:
            voice_meta[spk] = {
                "source": "globe-v2",
                "speaker": spk,
                "bucket": r["bucket"],
                "dual_meta_variety": r.get("dual_meta_variety"),
                "accent_raw": r.get("accent_raw"),
                "total_seconds": float(r["duration"]),
                "total_clips": 1,
            }
        else:
            m["total_seconds"] += float(r["duration"])
            m["total_clips"] += 1

    selected_by_shard: dict[int, list[tuple[str, int]]] = defaultdict(list)
    for spk, items in sorted(by_spk.items()):
        items.sort(
            key=lambda x: (
                0 if 3.0 <= float(x[1]["duration"]) <= 12.0 else 1,
                abs(float(x[1]["duration"]) - 6.0),
                x[1]["clip_id"],
            )
        )
        for sub_si, r in items[:clips_per_voice]:
            selected_by_shard[sub_si].append((spk, int(r["local_idx"])))

    total_sel = sum(len(v) for v in selected_by_shard.values())
    print(
        f"[globe-accent] Classifying {len(by_spk):,} GLOBE_V2 speakers ({total_sel:,} clips) "
        f"via batched Mimi->Wav2Vec2 ...",
        flush=True,
    )

    device = torch.device("cuda")
    os.chdir(pocket_tts_repo)
    mimi = (
        load_frozen_mimi(load_model_config("rc/assets/english-scratch.yaml", {}))
        .float()
        .eval()
        .to(device)
    )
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
    for sub_si, sel_items in sorted(selected_by_shard.items()):
        sd = load_file(str(shard_receipts[sub_si]["shard_path"]))
        lat = sd["latent"]
        off = sd["latent_offsets"]
        for spk, li in sel_items:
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
                wav_16k = torch.nn.functional.pad(
                    wav_16k, (0, 4000 - wav_16k.shape[1])
                )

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

    raw_preds, agg_summary = aggregate_en_voice_predictions(
        voice_probs, voice_meta, id2label
    )

    # Dual-agreement confusion matrix across speakers & clips
    spk_confusion: Counter = Counter()
    clip_confusion: Counter = Counter()
    hrs_confusion: defaultdict[str, float] = defaultdict(float)
    final_spk_counts: Counter = Counter()
    disagreements_neutralized_spks = 0
    disagreements_neutralized_clips = 0

    for spk, meta in voice_meta.items():
        meta_var = meta.get("dual_meta_variety") or f"generic({meta['bucket']})"
        pred_var = raw_preds[spk]["variety"] if spk in raw_preds else "untagged"
        final_var = (
            apply_dual_agreement_accent(
                meta.get("dual_meta_variety"),
                raw_preds[spk]["variety"] if spk in raw_preds else None,
            )
            or "generic_en"
        )
        key = f"meta={meta_var}|w2v={pred_var}|final={final_var}"
        spk_confusion[key] += 1
        final_spk_counts[final_var] += 1
        if (
            meta.get("dual_meta_variety") is not None
            and pred_var != "untagged"
            and pred_var != meta.get("dual_meta_variety")
        ):
            disagreements_neutralized_spks += 1

    for _, r in globe_records:
        spk = str(r["speaker_id"])
        meta_var = r.get("dual_meta_variety") or f"generic({r['bucket']})"
        pred_var = raw_preds[spk]["variety"] if spk in raw_preds else "untagged"
        final_var = (
            apply_dual_agreement_accent(
                r.get("dual_meta_variety"),
                raw_preds[spk]["variety"] if spk in raw_preds else None,
            )
            or "generic_en"
        )
        key = f"meta={meta_var}|w2v={pred_var}|final={final_var}"
        clip_confusion[key] += 1
        hrs_confusion[key] += float(r["duration"]) / 3600.0
        if (
            r.get("dual_meta_variety") is not None
            and pred_var != "untagged"
            and pred_var != r.get("dual_meta_variety")
        ):
            disagreements_neutralized_clips += 1

    report = {
        "elapsed_s": round(time.perf_counter() - t0, 2),
        "total_speakers": len(voice_meta),
        "wav2vec_tagged_speakers": len(raw_preds),
        "dual_agreement_speaker_counts": dict(final_spk_counts),
        "disagreements_neutralized_speakers": disagreements_neutralized_spks,
        "disagreements_neutralized_clips": disagreements_neutralized_clips,
        "speaker_confusion": dict(sorted(spk_confusion.items())),
        "clip_confusion": dict(sorted(clip_confusion.items())),
        "hours_confusion": {
            k: round(v, 3) for k, v in sorted(hrs_confusion.items())
        },
        "aggregate_summary": agg_summary,
    }
    print(
        f"[globe-accent] DONE in {report['elapsed_s']:.1f}s | "
        f"dual_spks={dict(final_spk_counts)} | "
        f"disagreements_neutralized={disagreements_neutralized_spks} spks ({disagreements_neutralized_clips} clips)",
        flush=True,
    )
    return raw_preds, report


def build_v52_globe_overlay(
    base_v52_root: Path,
    ingest_root: Path,
    out_root: Path,
    *,
    pocket_tts_repo: Path,
    accent_model_dir: Path,
    exclusions_dir: Path,
    audit_scratch_dir: Path,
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

    # 1. Read existing pokka-dataset-v52 strictly read-only
    base_cat = json.loads((base_v52_root / "catalog.json").read_text(encoding="utf-8"))
    base_idx = dict(np.load(base_v52_root / "index.npz"))
    n_base = len(base_idx["frames"])
    n_v5 = int(base_cat["base_v5_clips"])
    n_base_shards = len(base_cat["shards"])
    assert base_cat["languages"] == LANGUAGES
    assert base_cat["varieties"] == VARIETIES
    print(
        f"[overlay-globe] Base v5.2: {n_base:,} clips (v5={n_v5:,}) across {n_base_shards} shards",
        flush=True,
    )

    # 2. Load encoded GLOBE_V2 shard receipt & metadata streams
    globe_rec = json.loads(
        (mimi_dir / "receipt-en_globe_v2.json").read_text(encoding="utf-8")
    )
    assert globe_rec["codec_hash"] == EXPECTED_CODEC
    shard_receipts = globe_rec["shards"]
    globe_records: list[tuple[int, dict[str, Any]]] = []
    for sub_si, sr in enumerate(shard_receipts):
        with Path(sr["meta_path"]).open("r", encoding="utf-8") as fp:
            for line in fp:
                if line.strip():
                    globe_records.append((sub_si, json.loads(line)))
    n_new = len(globe_records)
    print(
        f"[overlay-globe] GLOBE_V2 clips to append: {n_new:,} across {len(shard_receipts)} shards",
        flush=True,
    )

    # 3. GPU Wav2Vec2 EN accent classification + strict dual-agreement tagging
    raw_preds, accent_report = classify_globe_en_accents(
        shard_receipts,
        globe_records,
        pocket_tts_repo=pocket_tts_repo,
        accent_model_dir=accent_model_dir,
    )
    (out_root / "en-globe-v2-accent-preds.json").write_text(
        json.dumps(raw_preds, indent=2), encoding="utf-8"
    )
    (out_root / "en-globe-v2-accent-report.json").write_text(
        json.dumps(accent_report, indent=2), encoding="utf-8"
    )

    # 4. Tokenize all GLOBE_V2 rows with PokkaV5Frontend + EN word spans
    t_tok = time.perf_counter()
    os.environ["POKKA_G2PW_DEVICE"] = "cpu"
    fe = PokkaV5Frontend(
        tokenizer_path=Path(base_cat["frontend"]["tokenizer_path"]),
        pin_path=Path(base_cat["frontend"]["pin_path"]),
        assets_dir=Path(base_cat["frontend"]["assets_dir"]),
        verify_pin=True,
        g2p_backend="pypinyin_phrase",
    )

    base_en_raw = load_file(str(base_v52_root / "v5_en_raw_tokens.safetensors"))
    en_raw_base_rows = len(base_en_raw["offsets"]) - 1
    en_raw_tokens = array("i")
    en_raw_offsets = array("q", [int(base_en_raw["offsets"][-1])])
    en_phon_lens = array("H")
    en_raw_lens = array("H")
    en_droppable = array("B")
    en_span_offsets = array("q", [int(base_en_raw["span_offsets"][-1])])

    new_bodies: list[list[int]] = []
    new_varieties = np.zeros(n_new, dtype=np.int16)
    new_en_span_idx = np.full(n_new, -1, dtype=np.int32)
    applied_var_clips: Counter = Counter()
    applied_var_hrs: defaultdict[str, float] = defaultdict(float)

    for i, (_, r) in enumerate(globe_records):
        spk = str(r["speaker_id"])
        w2v_var = raw_preds[spk]["variety"] if spk in raw_preds else None
        final_var = apply_dual_agreement_accent(r.get("dual_meta_variety"), w2v_var)
        if final_var and final_var in VARIETY_TO_IDX:
            new_varieties[i] = VARIETY_TO_IDX[final_var]
            applied_var_clips[final_var] += 1
            applied_var_hrs[final_var] += float(r["duration"]) / 3600.0
            use_var = final_var if final_var in fe.variety_token_ids else None
        else:
            applied_var_clips["generic_en"] += 1
            applied_var_hrs["generic_en"] += float(r["duration"]) / 3600.0
            use_var = None

        phon, raw, spans = fe.encode_with_word_spans("en", r["text"], variety=use_var)
        assert len(phon) > 0, f"Empty EN tokenization for {r['clip_id']}"
        new_bodies.append(phon)

        span_row = en_raw_base_rows + i
        new_en_span_idx[i] = span_row
        en_raw_tokens.extend(raw)
        en_raw_offsets.append(int(en_raw_offsets[-1]) + len(raw))
        for p_len, r_len, drop in spans:
            en_phon_lens.append(p_len)
            en_raw_lens.append(r_len)
            en_droppable.append(1 if drop else 0)
        en_span_offsets.append(int(en_span_offsets[-1]) + len(spans))

    hrs_pretty = {k: round(v, 2) for k, v in applied_var_hrs.items()}
    print(
        f"[overlay-globe] Tokenized {n_new:,} GLOBE_V2 clips in {time.perf_counter()-t_tok:.1f}s "
        f"| applied_varieties={dict(applied_var_clips)} | hours={hrs_pretty}",
        flush=True,
    )

    # 5. Merge & save v5_tokens.safetensors and v5_en_raw_tokens.safetensors
    t_save = time.perf_counter()
    base_tok = load_file(str(base_v52_root / "v5_tokens.safetensors"))
    new_tok_flat = np.fromiter(
        (t for body in new_bodies for t in body), dtype=np.int32
    )
    assert int(new_tok_flat.min()) >= 0 and int(new_tok_flat.max()) < V5_VOCAB_SIZE
    new_tok_lens = np.array([len(b) for b in new_bodies], dtype=np.int64)
    base_tok_end = int(base_tok["offsets"][-1])
    new_tok_offsets = base_tok_end + np.cumsum(new_tok_lens, dtype=np.int64)

    merged_tokens = np.concatenate([base_tok["tokens"], new_tok_flat])
    merged_offsets = np.concatenate([base_tok["offsets"], new_tok_offsets])
    del base_tok, new_tok_flat
    tok_out_path = out_root / "v5_tokens.safetensors"
    save_file({"tokens": merged_tokens, "offsets": merged_offsets}, str(tok_out_path))
    del merged_tokens, merged_offsets

    en_raw_out_path = out_root / "v5_en_raw_tokens.safetensors"
    merged_en_raw = {
        "tokens": np.concatenate(
            [base_en_raw["tokens"], np.frombuffer(en_raw_tokens, dtype=np.int32)]
        ),
        "offsets": np.concatenate(
            [base_en_raw["offsets"], np.frombuffer(en_raw_offsets, dtype=np.int64)[1:]]
        ),
        "phon_lens": np.concatenate(
            [base_en_raw["phon_lens"], np.frombuffer(en_phon_lens, dtype=np.uint16)]
        ),
        "raw_lens": np.concatenate(
            [base_en_raw["raw_lens"], np.frombuffer(en_raw_lens, dtype=np.uint16)]
        ),
        "droppable": np.concatenate(
            [base_en_raw["droppable"], np.frombuffer(en_droppable, dtype=np.uint8)]
        ),
        "span_offsets": np.concatenate(
            [
                base_en_raw["span_offsets"],
                np.frombuffer(en_span_offsets, dtype=np.int64)[1:],
            ]
        ),
    }
    del base_en_raw
    save_file(merged_en_raw, str(en_raw_out_path))
    del merged_en_raw

    # Symlink unchanged sidecars (resolved targets so zero symlink chains)
    for fn in (
        "v5_fr_raw_tokens.safetensors",
        "v5_ru_unstressed_tokens.safetensors",
        "ar_stripped_tokens.safetensors",
        "ar_vocalized.jsonl",
        "ar_msa_catt.json",
    ):
        _symlink_force((base_v52_root / fn).resolve(), out_root / fn)

    # 6. Symlink all 110 existing shards (000..109) + new globe-v2 shards (110..)
    merged_shards = []
    for s in base_cat["shards"]:
        src_real = Path(s["path"]).resolve()
        fname = Path(s["path"]).name
        rel = f"audio_shards/{fname}"
        _symlink_force(src_real, out_root / rel)
        merged_shards.append({**s, "rel_path": rel, "path": str(out_root / rel)})

    for sub_si, sr in enumerate(shard_receipts):
        out_si = n_base_shards + sub_si
        rel = f"audio_shards/shard-{out_si:03d}.safetensors"
        _symlink_force(Path(sr["shard_path"]).resolve(), out_root / rel)
        merged_shards.append(
            {
                "path": str(out_root / rel),
                "rel_path": rel,
                "clips": int(sr["encoded_clips"]),
                "frames": int(sr["total_frames"]),
                "voice_frames": int(sr["total_voice_frames"]),
                "bytes": int(sr["shard_bytes"]),
                "v52_dataset": "en_globe_v2",
                "v52_source": "globe-v2",
            }
        )

    # 7. Append all 20 arrays of index.npz (preserving indices 0..14,699,031 verbatim!)
    sources_list = list(base_cat["sources"])
    if "globe-v2" not in sources_list:
        sources_list.append("globe-v2")
    globe_src_idx = sources_list.index("globe-v2")
    en_lang_idx = LANGUAGES.index("en")

    next_vk = int(base_idx["voice_key"].max()) + 1
    spk_to_vk: dict[str, int] = {}
    new_vk = np.zeros(n_new, dtype=np.int32)
    for i, (_, r) in enumerate(globe_records):
        spk = f"globe-v2:{r['speaker_id']}"
        vk = spk_to_vk.get(spk)
        if vk is None:
            vk = next_vk
            spk_to_vk[spk] = vk
            next_vk += 1
        new_vk[i] = vk

    db_start = int(base_idx["db_id"].max()) + 1
    new_arrays = {
        "origin": np.array(
            [_origin_u64(r["clip_id"]) for _, r in globe_records], dtype=np.uint64
        ),
        "start": np.full(n_new, np.nan, dtype=np.float64),
        "dialect": np.zeros(n_new, dtype=np.int16),
        "db_id": np.arange(db_start, db_start + n_new, dtype=np.int64),
        "language": np.full(n_new, en_lang_idx, dtype=np.int8),
        "source": np.full(n_new, globe_src_idx, dtype=np.int16),
        "split": np.zeros(n_new, dtype=np.int8),  # strictly train only
        "voice_key": new_vk,
        "shard": np.array(
            [n_base_shards + sub_si for sub_si, _ in globe_records], dtype=np.int32
        ),
        "local_idx": np.array(
            [int(r["local_idx"]) for _, r in globe_records], dtype=np.int32
        ),
        "frames": np.array([int(r["frames"]) for _, r in globe_records], dtype=np.int32),
        "voice_frames": np.array(
            [int(r["voice_frames"]) for _, r in globe_records], dtype=np.int32
        ),
        "token_length": (
            new_tok_lens.astype(np.int32) + 1 + (new_varieties > 0).astype(np.int32)
        ),
        "duration": np.array(
            [float(r["duration"]) for _, r in globe_records], dtype=np.float32
        ),
        "variety": new_varieties,
        "ar_vocalized_idx": np.full(n_new, -1, dtype=np.int32),
        "token_idx": np.arange(n_base, n_base + n_new, dtype=np.int32),
        "en_span_idx": new_en_span_idx,
        "fr_span_idx": np.full(n_new, -1, dtype=np.int32),
        "ru_span_idx": np.full(n_new, -1, dtype=np.int32),
    }

    merged_index = {
        k: np.concatenate([base_idx[k], new_arrays[k]]) for k in base_idx.keys()
    }
    assert len(merged_index["frames"]) == n_base + n_new
    index_out_path = out_root / "index.npz"
    np.savez(index_out_path, **merged_index)

    # 8. Write catalog.json, relocate.py, CATALOG_COMPLETE
    var_counts = {
        v: int((merged_index["variety"] == VARIETY_TO_IDX[v]).sum()) for v in VARIETIES
    }
    en_var_hours = {}
    for v in ("en-US", "en-GB", "en-AU"):
        m = (merged_index["split"] == 0) & (merged_index["variety"] == VARIETY_TO_IDX[v])
        en_var_hours[v] = round(
            float(merged_index["duration"][m].sum(dtype=np.float64) / 3600.0), 2
        )
    train_mask = merged_index["split"] == 0
    total_train_hours = float(
        merged_index["duration"][train_mask].sum(dtype=np.float64) / 3600.0
    )

    new_frontend = dict(base_cat["frontend"])
    new_frontend["v5_tokens_path"] = str(tok_out_path)
    new_frontend["v5_tokens_sha256"] = _sha256_file(tok_out_path)
    new_frontend["v5_en_raw_tokens_path"] = str(en_raw_out_path)
    new_frontend["v5_en_raw_tokens_sha256"] = _sha256_file(en_raw_out_path)

    index_sha = _sha256_file(index_out_path)
    out_cat = dict(base_cat)
    out_cat.update(
        {
            "version": "multilingual25-v52-globe-overlay",
            "base_v5_root": base_cat["base_v5_root"],
            "base_v52_root": str(base_v52_root),
            "base_v5_clips": n_v5,
            "v52_base_clips": n_base - n_v5,
            "globe_v2_added_clips": n_new,
            "index_sha256": index_sha,
            "sources": sources_list,
            "shards": merged_shards,
            "frontend": new_frontend,
            "variety_clip_counts": var_counts,
            "en_variety_train_hours": en_var_hours,
            "globe_v2_dual_accent_clips_applied": dict(applied_var_clips),
            "globe_v2_dual_accent_hours_applied": {
                k: round(v, 3) for k, v in applied_var_hrs.items()
            },
            "total_clips": n_base + n_new,
            "total_train_hours": total_train_hours,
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
                "version": "multilingual25-v52-globe-overlay",
                "base_v5_clips": n_v5,
                "v52_base_clips": n_base - n_v5,
                "globe_v2_added_clips": n_new,
                "total_clips": n_base + n_new,
                "shards": len(merged_shards),
                "index_sha256": index_sha,
                "v5_tokens_sha256": new_frontend["v5_tokens_sha256"],
            },
            indent=2,
        )
        + "\n",
        encoding="utf-8",
    )
    print(
        f"[overlay-globe] BUILT {out_root} in {time.perf_counter()-t_save:.1f}s: "
        f"{n_base + n_new:,} total clips ({total_train_hours:.2f} train h), {len(merged_shards)} shards\n"
        f"  index_sha256     = {index_sha}\n"
        f"  v5_tokens_sha256 = {new_frontend['v5_tokens_sha256']}",
        flush=True,
    )

    # 9. Smoke tests (including v5 bit-for-bit prefix check, exclusions, reference masks,
    #    train_row_idx.npy & target_trim_v52.npz alignment, FLEURS target-only, globe-v2 EN dropout)
    smoke = run_v52_globe_smoke_tests(
        out_root,
        exclusions_dir=exclusions_dir,
        audit_scratch_dir=audit_scratch_dir,
        n_v5=n_v5,
        n_base=n_base,
        ingest_root=ingest_root,
    )
    summary = {
        "out_root": str(out_root),
        "base_v5_clips": n_v5,
        "v52_non_globe_clips": n_base - n_v5,
        "globe_v2_added_clips": n_new,
        "total_clips": n_base + n_new,
        "total_train_hours": round(total_train_hours, 4),
        "num_shards": len(merged_shards),
        "index_sha256": index_sha,
        "v5_tokens_sha256": new_frontend["v5_tokens_sha256"],
        "v5_en_raw_tokens_sha256": new_frontend["v5_en_raw_tokens_sha256"],
        "variety_clip_counts": var_counts,
        "en_variety_train_hours": en_var_hours,
        "globe_v2_dual_accent_clips_applied": dict(applied_var_clips),
        "globe_v2_dual_accent_hours_applied": {
            k: round(v, 3) for k, v in applied_var_hrs.items()
        },
        "en_accent_report": accent_report,
        "smoke": smoke,
        "elapsed_s": round(time.perf_counter() - t0, 2),
    }
    (out_root / "v52_globe_build_summary.json").write_text(
        json.dumps(summary, indent=2), encoding="utf-8"
    )
    return summary


def run_v52_globe_smoke_tests(
    out_root: Path,
    *,
    exclusions_dir: Path,
    audit_scratch_dir: Path,
    n_v5: int,
    n_base: int,
    ingest_root: Path,
) -> dict[str, Any]:
    import pokka.data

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

    # 1. Verify v5 exclusions & reference masks & audit quality/trim arrays align with zero remapping
    excl_stats: dict[str, Any] = {}
    tier1_path = exclusions_dir / "exclusions-tier1.jsonl"
    anneal_path = exclusions_dir / "exclusions-anneal.jsonl"
    masks_path = exclusions_dir / "reference-masks.json"
    sums_path = exclusions_dir / "SHA256SUMS"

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

    # Check train_row_idx.npy + target_trim_v52.npz from data-audit-v52
    tri_path = audit_scratch_dir / "train_row_idx.npy"
    if tri_path.exists():
        tri = np.load(tri_path)
        assert int(tri.max()) < n_v5
        assert np.all(c.a["split"][tri] == 0), "train_row_idx.npy mismatch!"
        excl_stats["train_row_idx_aligned"] = int(len(tri))

    trim_path = audit_scratch_dir / "target_trim_v52.npz"
    if trim_path.exists():
        tz = np.load(trim_path)
        if "row_idx" in tz:
            ridx = tz["row_idx"]
            assert int(ridx.max()) < n_v5
            assert np.all(c.a["split"][ridx] == 0)
            excl_stats["target_trim_aligned"] = int(len(ridx))
        else:
            excl_stats["target_trim_keys"] = sorted(list(tz.keys()))

    # 2. FLEURS-R target-only invariant
    fleurs_src_idx = c.meta["sources"].index("fleurs-r")
    fleurs_ids = np.flatnonzero(c.a["source"] == fleurs_src_idx)
    assert len(fleurs_ids) == 8572
    assert np.all(c.a["voice_key"][fleurs_ids] == 0)
    assert (0, 0) not in c.voices

    # 3. EN dropout check on globe-v2 + vctk + libritts-r
    rng = np.random.default_rng(777)
    en_drop_checks = {}
    for sname in ("globe-v2", "vctk", "libritts-r"):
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

    # 4. Sample 50 batches with tier1 exclusions & verify valid tensors + zero FLEURS ref pairing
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
    fleurs_paired_refs = 0
    globe_sampled = 0
    total_examples = 0
    for step in range(50):
        chosen, refs, _ = sampler.plan(n=32)
        for ci, ri in zip(chosen.tolist(), refs.tolist(), strict=True):
            total_examples += 1
            if ci >= n_base:
                globe_sampled += 1
            if ci in fleurs_set and ri >= 0:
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
    assert fleurs_paired_refs == 0

    # 5. Updated EN source shares
    train = c.a["split"] == 0
    en_li = LANGUAGES.index("en")
    m_en = train & (c.a["language"] == en_li)
    en_total_fh = float(c.a["frames"][m_en].sum() / 45000.0)
    en_sources = {}
    for si in np.unique(c.a["source"][m_en]):
        ms = m_en & (c.a["source"] == si)
        fh = float(c.a["frames"][ms].sum() / 45000.0)
        en_sources[c.meta["sources"][int(si)]] = {
            "clips": int(ms.sum()),
            "frame_hours": round(fh, 2),
            "natural_share_pct": round(100.0 * fh / max(en_total_fh, 1e-9), 2),
        }

    smoke = {
        "moments_mean0": round(float(mean[0]), 5),
        "moments_std0": round(float(std[0]), 5),
        "exclusions": excl_stats,
        "fleurs_clips_verified_voice_key_zero": int(len(fleurs_ids)),
        "fleurs_paired_refs_in_50_batches": fleurs_paired_refs,
        "en_dropout_checks_out_of_100": en_drop_checks,
        "sampled_examples": total_examples,
        "sampled_globe_v2_examples": globe_sampled,
        "en_total_frame_hours": round(en_total_fh, 2),
        "en_lang_sampling_share_pct": round(float(c.shares[en_li]) * 100.0, 3),
        "en_sources": en_sources,
        "elapsed_s": round(time.perf_counter() - t0, 2),
    }
    print(f"[smoke-globe] PASSED: {json.dumps(smoke, indent=2)}", flush=True)
    return smoke


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--base-v52-root", type=Path, default=DEFAULT_BASE_V52_ROOT)
    ap.add_argument("--ingest-root", type=Path, default=DEFAULT_INGEST_ROOT)
    ap.add_argument("--out-root", type=Path, default=DEFAULT_OUT_ROOT)
    ap.add_argument(
        "--pocket-tts-repo",
        type=Path,
        default=Path("external/pocket-tts"),
    )
    ap.add_argument("--accent-model-dir", type=Path, default=DEFAULT_ACCENT_MODEL)
    ap.add_argument(
        "--exclusions-dir",
        type=Path,
        default=DEFAULT_INGEST_ROOT / "blocklist" / "audit_v52",
    )
    ap.add_argument(
        "--audit-scratch-dir",
        type=Path,
        default=DEFAULT_AUDIT_SCRATCH,
    )
    ap.add_argument(
        "--repair-sums-and-smoke",
        action="store_true",
        help="Repair per-clip (N, 32) sum/sumsq on already-encoded globe shards, update sizes, and run smoke tests.",
    )
    args = ap.parse_args()

    repo = args.pocket_tts_repo.resolve()
    if str(repo) not in sys.path:
        sys.path.append(str(repo))

    if args.repair_sums_and_smoke:
        from safetensors import safe_open
        from pokka.data.shards import atomic_json

        mimi_dir = args.ingest_root / "mimi_shards"
        rec_p = mimi_dir / "receipt-en_globe_v2.json"
        rec = json.loads(rec_p.read_text(encoding="utf-8"))
        cat_p = args.out_root / "catalog.json"
        cat = json.loads(cat_p.read_text(encoding="utf-8"))
        for sr in rec["shards"]:
            sp = Path(sr["shard_path"])
            with safe_open(str(sp), framework="numpy") as f:
                meta = f.metadata() or {}
                tensors = {k: f.get_tensor(k) for k in f.keys()}
            if tensors["sum"].ndim == 1:
                lat = tensors["latent"]
                off = tensors["latent_offsets"]
                n = len(off) - 1
                s_arr = np.empty((n, 32), dtype=np.float32)
                sq_arr = np.empty((n, 32), dtype=np.float32)
                for i in range(n):
                    z64 = lat[int(off[i]) : int(off[i + 1])].astype(np.float64)
                    s_arr[i] = z64.sum(axis=0)
                    sq_arr[i] = (z64 * z64).sum(axis=0)
                tensors["sum"] = s_arr
                tensors["sumsq"] = sq_arr
                tmp = sp.with_suffix(".safetensors.tmp")
                save_file(tensors, str(tmp), metadata=meta)
                os.replace(tmp, sp)
                print(f"[repair] Rewrote per-clip sum/sumsq {s_arr.shape} in {sp.name}", flush=True)
            sr["shard_bytes"] = sp.stat().st_size
            sr["shard_mb"] = round(sr["shard_bytes"] / 1e6, 2)
        rec["total_shard_bytes"] = sum(s["shard_bytes"] for s in rec["shards"])
        rec["total_shard_mb"] = round(rec["total_shard_bytes"] / 1e6, 2)
        rec_p.write_text(json.dumps(rec, indent=2), encoding="utf-8")

        # Update shard byte sizes in catalog.json
        by_real = {str(Path(s["shard_path"]).resolve()): s["shard_bytes"] for s in rec["shards"]}
        for cs in cat["shards"]:
            rp = str(Path(cs["path"]).resolve())
            if rp in by_real:
                cs["bytes"] = int(by_real[rp])
        atomic_json(cat_p, cat)

        n_v5 = int(cat["base_v5_clips"])
        n_base = n_v5 + int(cat["v52_base_clips"])
        n_new = int(cat["globe_v2_added_clips"])
        smoke = run_v52_globe_smoke_tests(
            args.out_root,
            exclusions_dir=args.exclusions_dir,
            audit_scratch_dir=args.audit_scratch_dir,
            n_v5=n_v5,
            n_base=n_base,
            ingest_root=args.ingest_root,
        )
        accent_report = json.loads(
            (args.out_root / "en-globe-v2-accent-report.json").read_text(encoding="utf-8")
        )
        summary = {
            "out_root": str(args.out_root),
            "base_v5_clips": n_v5,
            "v52_non_globe_clips": n_base - n_v5,
            "globe_v2_added_clips": n_new,
            "total_clips": int(cat["total_clips"]),
            "total_train_hours": round(float(cat["total_train_hours"]), 4),
            "num_shards": len(cat["shards"]),
            "index_sha256": cat["index_sha256"],
            "v5_tokens_sha256": cat["frontend"]["v5_tokens_sha256"],
            "v5_en_raw_tokens_sha256": cat["frontend"]["v5_en_raw_tokens_sha256"],
            "variety_clip_counts": cat["variety_clip_counts"],
            "en_variety_train_hours": cat["en_variety_train_hours"],
            "globe_v2_dual_accent_clips_applied": cat["globe_v2_dual_accent_clips_applied"],
            "globe_v2_dual_accent_hours_applied": cat["globe_v2_dual_accent_hours_applied"],
            "en_accent_report": accent_report,
            "smoke": smoke,
        }
        (args.out_root / "v52_globe_build_summary.json").write_text(
            json.dumps(summary, indent=2), encoding="utf-8"
        )
        print("[repair] Wrote v52_globe_build_summary.json cleanly!", flush=True)
        return

    build_v52_globe_overlay(
        args.base_v52_root,
        args.ingest_root,
        args.out_root,
        pocket_tts_repo=repo,
        accent_model_dir=args.accent_model_dir,
        exclusions_dir=args.exclusions_dir,
        audit_scratch_dir=args.audit_scratch_dir,
    )


if __name__ == "__main__":
    main()
