"""Full deduplication, quality filtering, audio fingerprinting, and contamination
verification pipeline for Pokka v5.2 staged datasets on BYU RC CPU nodes.
"""

from __future__ import annotations

import argparse
import io
import json
import math
import sys
import tarfile
import time
from collections import Counter, defaultdict
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path
from typing import Any

import numpy as np
import pyarrow.parquet as pq
import soundfile as sf

_HERE = Path(__file__).resolve().parent
if str(_HERE) not in sys.path:
    sys.path.insert(0, str(_HERE))

from common import (  # noqa: E402
    DATASETS,
    DatasetSpec,
    audio_fingerprint,
    exact_text_key,
    frame_log_rms_envelope,
    max_subsequence_corr,
    normalize_text,
    sha256_hex,
    sha256_u64,
)

DEFAULT_ROOT = Path("scratch/ingest-v52")


# ---------------------------------------------------------------------------
# Pure, unit-testable decoding, lookup, and filtering primitives
# ---------------------------------------------------------------------------


def _decode_bytes(raw: bytes) -> tuple[np.ndarray, int]:
    """Decode encoded audio bytes via soundfile, falling back to PyAV for Ogg Opus."""
    try:
        samples, sr = sf.read(io.BytesIO(raw), dtype="float32")
        return np.asarray(samples, dtype=np.float32), int(sr)
    except Exception:
        import av

        with av.open(io.BytesIO(raw)) as container:
            stream = container.streams.audio[0]
            chunks: list[np.ndarray] = []
            for frame in container.decode(stream):
                arr = frame.to_ndarray()
                # Handle planar (C, N) vs packed (1, N*C) and int16/int32/float32
                if arr.dtype == np.int16:
                    arr = arr.astype(np.float32) / 32768.0
                elif arr.dtype == np.int32:
                    arr = arr.astype(np.float32) / 2147483648.0
                else:
                    arr = arr.astype(np.float32)
                if arr.ndim == 2:
                    if frame.format.is_planar:
                        arr = arr.mean(axis=0)
                    else:
                        n_ch = frame.layout.nb_channels or 1
                        arr = arr.reshape(-1, n_ch).mean(axis=1)
                chunks.append(arr.reshape(-1))
            if not chunks:
                raise ValueError("PyAV decoded zero audio frames")
            return np.concatenate(chunks, axis=0).astype(np.float32), int(stream.rate)


def decode_audio_field(
    audio_val: Any, *, sample_rate_hint: int | None = None
) -> tuple[np.ndarray, int, str]:
    """Decode HF Parquet Audio struct (`bytes`/`path` or `array`/`sampling_rate`)
    or Mana-TTS raw numeric sample array into `(samples_f32, sr, path_str)`."""
    path_str = ""
    if isinstance(audio_val, dict):
        path_str = str(audio_val.get("path") or "")
        raw = audio_val.get("bytes")
        if raw is not None:
            samples, sr = _decode_bytes(bytes(raw))
            return samples, sr, path_str
        arr = audio_val.get("array")
        sr = audio_val.get("sampling_rate") or sample_rate_hint
        if arr is not None and sr:
            return np.asarray(arr, dtype=np.float32), int(sr), path_str
        raise ValueError("Audio dict missing both bytes and array")
    if isinstance(audio_val, (bytes, bytearray, memoryview)):
        samples, sr = _decode_bytes(bytes(audio_val))
        return samples, sr, path_str
    # Mana-TTS stores serialized sample arrays (list/ndarray) alongside `sample_rate`
    arr = np.asarray(audio_val, dtype=np.float32)
    if arr.ndim == 0 or arr.size == 0:
        raise ValueError("Empty audio array")
    if not sample_rate_hint:
        raise ValueError("Missing sample_rate_hint for raw sample array")
    # Normalize int16-range arrays if needed
    max_abs = float(np.max(np.abs(arr)))
    if max_abs > 2.0:
        arr = arr / 32768.0
    return arr, int(sample_rate_hint), path_str


def u64_in_sorted(val: np.uint64, sorted_arr: np.ndarray) -> bool:
    if val == 0 or len(sorted_arr) == 0:
        return False
    pos = int(np.searchsorted(sorted_arr, val))
    return pos < len(sorted_arr) and sorted_arr[pos] == val


def check_v5_text_overlap(
    norm_u64: np.uint64,
    exact_u64: np.uint64,
    v5_norm_all: np.ndarray,
    v5_exact_all: np.ndarray,
    v5_norm_vt: np.ndarray,
    v5_exact_vt: np.ndarray,
) -> str | None:
    if u64_in_sorted(norm_u64, v5_norm_vt) or u64_in_sorted(exact_u64, v5_exact_vt):
        return "v5_valtest_text_overlap"
    if u64_in_sorted(norm_u64, v5_norm_all) or u64_in_sorted(exact_u64, v5_exact_all):
        return "v5_train_text_overlap"
    return None


def filter_mana_metadata(
    match_quality: Any, cer: Any, transcript: str, *, max_cer: float = 0.15
) -> str | None:
    mq = str(match_quality or "").strip().upper()
    if mq != "HIGH":
        return f"mana_alignment_{mq.lower() or 'missing'}"
    try:
        cer_f = float(cer)
    except (TypeError, ValueError):
        return "mana_invalid_cer"
    if not math.isfinite(cer_f) or cer_f < 0.0:
        return "mana_invalid_cer"
    if cer_f > max_cer:
        return "mana_high_cer"
    if not (transcript or "").strip():
        return "empty_text"
    return None


def filter_libritts_metadata(
    speaker_id: str,
    chapter_id: str,
    *,
    heldout_libri_speakers: set[str],
    hifi_readers_valtest: set[str],
    hifi_readers_train: set[str],
    hifi_books_all: set[str],
) -> str | None:
    spk = str(speaker_id).strip()
    ch = str(chapter_id).strip()
    if spk in heldout_libri_speakers:
        return "heldout_voice_preset_speaker"
    if spk in hifi_readers_valtest:
        return "hifitts2_valtest_reader_overlap"
    if spk in hifi_readers_train:
        return "hifitts2_train_reader_overlap"
    if f"{spk}/{ch}" in hifi_books_all:
        return "hifitts2_book_overlap"
    return None


def select_vctk_single_mic(
    rows_meta: list[dict[str, Any]], *, allow_p280_mic1: bool = False
) -> tuple[list[dict[str, Any]], Counter]:
    """Select strictly 1 recording per VCTK utterance ID: prefer mic2; optionally allow p280 mic1."""
    by_utt: dict[str, dict[str, dict[str, Any]]] = defaultdict(dict)
    for r in rows_meta:
        uid = str(r["id"])
        mic = str(r["mic_id"])
        by_utt[uid][mic] = r

    stats: Counter = Counter()
    selected: list[dict[str, Any]] = []
    for uid in sorted(by_utt.keys()):
        mics = by_utt[uid]
        if "mic2" in mics:
            selected.append(mics["mic2"])
            stats["selected_mic2"] += 1
            if "mic1" in mics:
                stats["dropped_paired_mic1"] += 1
        elif "mic1" in mics:
            if allow_p280_mic1 and str(mics["mic1"]["speaker_id"]) == "p280":
                rec = dict(mics["mic1"])
                rec["mic1_fallback"] = True
                selected.append(rec)
                stats["selected_p280_mic1"] += 1
            else:
                stats["dropped_unpaired_mic1"] += 1
    return selected, stats


def match_voice_preset_audio(
    fp: dict[str, Any],
    clip_env: np.ndarray | None,
    lang: str,
    voice_refs: list[dict[str, Any]],
    *,
    full_cos_thresh: float = 0.96,
    subseq_corr_thresh: float = 0.95,
) -> tuple[bool, str, float]:
    """Check whether a candidate clip matches any held-out voice preset recording."""
    vec = np.asarray(fp["env_vec"], dtype=np.float32)
    dur = float(fp["duration_s"])
    best_score = 0.0
    best_name = ""
    for ref in voice_refs:
        if ref["lang"] != lang:
            continue
        # Full-envelope match when durations are within 0.6s
        if abs(dur - ref["dur"]) <= 0.6:
            cos = float(np.dot(vec, ref["vec"]))
            if cos > best_score:
                best_score = cos
                best_name = ref["name"]
            if cos >= full_cos_thresh:
                return True, ref["name"], cos
        # Subsequence envelope match for cropped/stitched single-speaker refs (uk, fa)
        if clip_env is not None and ref.get("env") is not None:
            corr = max_subsequence_corr(clip_env, ref["env"])
            if corr > best_score:
                best_score = corr
                best_name = ref["name"]
            if corr >= subseq_corr_thresh:
                return True, ref["name"], corr
    return False, best_name, best_score


def deduplicate_kept_records(
    records: list[dict[str, Any]],
    *,
    dedup_mode: str,
    cross_norm_blocklist: set[str] | None = None,
    audio_cos_thresh: float = 0.985,
) -> tuple[list[dict[str, Any]], Counter]:
    """Deterministic post-filter deduplication.

    dedup_mode:
      - "single_speaker": dedup by norm_hex (same prompt repeated) AND audio near-dup
      - "multi_speaker_per_spk": dedup by (speaker_id, norm_hex) AND audio near-dup
      - "target_only_audio": keep distinct speakers reading same sentence (FLEURS-R),
                             dedup identical audio fingerprints + exact duplicates
    """
    reasons: Counter = Counter()
    kept: list[dict[str, Any]] = []
    seen_text_keys: set[Any] = set()
    # Bucket audio fingerprints by duration_bucket_50ms for O(1) near-duplicate check
    audio_buckets: dict[int, list[tuple[str, np.ndarray]]] = defaultdict(list)

    for rec in records:
        norm_hex = rec["norm_sha256"]
        if cross_norm_blocklist and norm_hex in cross_norm_blocklist:
            reasons["cross_dataset_prompt_dup"] += 1
            continue

        if dedup_mode == "single_speaker":
            tkey: Any = norm_hex
        elif dedup_mode == "multi_speaker_per_spk":
            tkey = (rec.get("speaker_id") or "", norm_hex)
        else:
            tkey = None

        if tkey is not None and norm_hex:
            if tkey in seen_text_keys:
                reasons["within_dataset_text_dup"] += 1
                continue

        # Audio near-duplicate check across adjacent 50ms duration buckets
        b = int(rec["duration_bucket_50ms"])
        fph = rec["fp_hash"]
        vec = np.asarray(rec["env_vec"], dtype=np.float32)
        is_adup = False
        for bb in (b - 1, b, b + 1):
            for prev_fph, prev_vec in audio_buckets.get(bb, ()):
                if prev_fph == fph or float(np.dot(vec, prev_vec)) >= audio_cos_thresh:
                    is_adup = True
                    break
            if is_adup:
                break
        if is_adup:
            reasons["within_dataset_audio_dup"] += 1
            continue

        if tkey is not None and norm_hex:
            seen_text_keys.add(tkey)
        audio_buckets[b].append((fph, vec))
        kept.append(rec)

    return kept, reasons


# ---------------------------------------------------------------------------
# Worker global context for fast multi-core Parquet/Tar processing on RC CPU
# ---------------------------------------------------------------------------

_CTX: dict[str, Any] = {}


def _init_worker(root_str: str, lang: str, check_subseq: bool) -> None:
    root = Path(root_str)
    bl = json.loads((root / "blocklist/heldout_blocklist.json").read_text())
    v5_dir = root / "v5_ref_index"
    hifi = json.loads((v5_dir / "hifitts2_ids.json").read_text())

    voice_refs: list[dict[str, Any]] = []
    with np.load(root / "blocklist/heldout_voice_fps.npz", allow_pickle=False) as z:
        names = z["names"]
        langs = z["langs"]
        durs = z["durs"]
        vecs = z["vecs"]
        for i in range(len(names)):
            if str(langs[i]) != lang:
                continue
            ref_d: dict[str, Any] = {
                "name": str(names[i]),
                "lang": str(langs[i]),
                "dur": float(durs[i]),
                "vec": np.asarray(vecs[i], dtype=np.float32),
                "env": np.asarray(z[f"env_{i}"], dtype=np.float32)
                if (check_subseq and f"env_{i}" in z.files)
                else None,
            }
            voice_refs.append(ref_d)

    _CTX.clear()
    _CTX.update(
        {
            "lang": lang,
            "check_subseq": check_subseq,
            "heldout_exact": set(bl["exact_hashes"]),
            "heldout_norm": set(bl["norm_hashes"]),
            "heldout_filenames": set(bl["heldout_filenames"]),
            "heldout_vctk_speakers": set(bl["heldout_vctk_speakers"]),
            "heldout_libri_speakers": set(bl["heldout_libri_speakers"]),
            "voice_refs": voice_refs,
            "v5_norm_all": np.load(v5_dir / "v5_norm_u64.npy", mmap_mode="r"),
            "v5_exact_all": np.load(v5_dir / "v5_exact_u64.npy", mmap_mode="r"),
            "v5_norm_vt": np.load(v5_dir / "v5_valtest_norm_u64.npy", mmap_mode="r"),
            "v5_exact_vt": np.load(v5_dir / "v5_valtest_exact_u64.npy", mmap_mode="r"),
            "hifi_readers_train": set(hifi["readers_train"]),
            "hifi_readers_valtest": set(hifi["readers_validation"])
            | set(hifi["readers_test"]),
            "hifi_books_all": set(hifi["books_all"]),
        }
    )


def _common_text_and_audio_check(
    *,
    clip_id: str,
    text: str,
    lang: str,
    speaker_id: str | None,
    audio_val: Any,
    sample_rate_hint: int | None,
    min_dur_s: float,
    max_dur_s: float,
    extra: dict[str, Any] | None = None,
) -> tuple[dict[str, Any] | None, str | None, dict[str, Any] | None]:
    """Run text contamination + audio decode + fingerprint + voice-preset checks."""
    text_clean = (text or "").strip()
    ek = exact_text_key(text_clean)
    nk = normalize_text(text_clean, lang=lang)
    if len(nk) < 2:
        return None, "empty_or_short_text", None

    eh_hex = sha256_hex(ek)
    nh_hex = sha256_hex(nk)

    # 1. Held-out eval prompt blocklist
    if eh_hex in _CTX["heldout_exact"] or nh_hex in _CTX["heldout_norm"]:
        return (
            None,
            "heldout_eval_prompt",
            {"clip_id": clip_id, "text": text_clean[:120]},
        )

    # 2. Full 14.48M v5 text overlap check (val/test first, then train)
    eh_u64 = sha256_u64(ek)
    nh_u64 = sha256_u64(nk)
    v5_hit = check_v5_text_overlap(
        nh_u64,
        eh_u64,
        _CTX["v5_norm_all"],
        _CTX["v5_exact_all"],
        _CTX["v5_norm_vt"],
        _CTX["v5_exact_vt"],
    )
    if v5_hit is not None:
        return (
            None,
            v5_hit,
            {"clip_id": clip_id, "text": text_clean[:120], "norm_len": len(nk)},
        )

    # 3. Decode audio & check validity
    try:
        samples, sr, path_str = decode_audio_field(
            audio_val, sample_rate_hint=sample_rate_hint
        )
    except Exception as e:
        return None, "audio_decode_error", {"clip_id": clip_id, "err": str(e)[:120]}

    fname = Path(path_str).name if path_str else ""
    if fname and fname in _CTX["heldout_filenames"]:
        return None, "heldout_voice_preset_file", {"clip_id": clip_id, "file": fname}

    if sr < 16000:
        return None, "low_sample_rate", {"clip_id": clip_id, "sr": sr}

    fp = audio_fingerprint(samples, sr)
    if not fp["valid"]:
        return None, "invalid_audio", {"clip_id": clip_id}
    if fp["duration_s"] < min_dur_s:
        return None, "too_short", None
    if fp["duration_s"] > max_dur_s:
        return None, "too_long", None
    if fp["rms"] < 1e-4:
        return None, "silent_audio", {"clip_id": clip_id}

    # 4. Held-out voice preset audio fingerprint / subsequence check
    clip_env = (
        frame_log_rms_envelope(samples, sr, hop_ms=20)
        if _CTX["check_subseq"]
        else None
    )
    matched, ref_name, score = match_voice_preset_audio(
        fp, clip_env, lang, _CTX["voice_refs"]
    )
    if matched:
        return (
            None,
            "heldout_voice_preset_audio",
            {
                "clip_id": clip_id,
                "matched_ref": ref_name,
                "score": round(score, 4),
                "dur": round(fp["duration_s"], 3),
                "text": text_clean[:120],
            },
        )

    rec = {
        "clip_id": clip_id,
        "lang": lang,
        "speaker_id": speaker_id,
        "text": text_clean,
        "exact_sha256": eh_hex,
        "norm_sha256": nh_hex,
        "norm_len": len(nk),
        "sr": sr,
        "duration_s": round(fp["duration_s"], 4),
        "duration_bucket_50ms": fp["duration_bucket_50ms"],
        "rms": round(fp["rms"], 5),
        "clip_ratio": round(fp["clip_ratio"], 6),
        "low_freq_ratio": round(fp["low_freq_ratio"], 5),
        "fp_hash": fp["fp_hash"],
        "env_vec": fp["env_vec"],
        "audio_path": path_str,
    }
    if extra:
        rec.update(extra)
    return rec, None, None


# ---------------------------------------------------------------------------
# Per-parquet worker functions
# ---------------------------------------------------------------------------


def _proc_mc_pl_parquet(args: tuple[str, float, float]) -> dict[str, Any]:
    pq_path, min_dur, max_dur = args
    pf = pq.ParquetFile(pq_path)
    kept, rejected, samples_rej = [], Counter(), []
    total = 0
    for batch in pf.iter_batches(batch_size=256):
        cols = batch.to_pydict()
        n = len(cols["transcript"])
        for i in range(n):
            total += 1
            cid = str(cols["id"][i]) if "id" in cols else f"{Path(pq_path).stem}:{i}"
            rec, reason, detail = _common_text_and_audio_check(
                clip_id=cid,
                text=cols["transcript"][i],
                lang="pl",
                speaker_id="pl_mc_single",
                audio_val=cols["audio"][i],
                sample_rate_hint=44100,
                min_dur_s=min_dur,
                max_dur_s=max_dur,
                extra={"source_file": Path(pq_path).name, "row_idx": total - 1},
            )
            if reason:
                rejected[reason] += 1
                if detail and len(samples_rej) < 20:
                    samples_rej.append({"reason": reason, **detail})
            else:
                kept.append(rec)
    return {"total": total, "kept": kept, "rejected": rejected, "samples": samples_rej}


def _proc_mana_fa_parquet(args: tuple[str, float, float, float]) -> dict[str, Any]:
    pq_path, min_dur, max_dur, max_cer = args
    pf = pq.ParquetFile(pq_path)
    kept, rejected, samples_rej = [], Counter(), []
    mq_counts: Counter = Counter()
    cer_high_vals: list[float] = []
    total = 0
    total_raw_dur = 0.0
    high_raw_dur = 0.0

    # Read metadata columns first to avoid decoding audio of non-HIGH / bad-CER rows!
    # Note: Mana-TTS parquets use spaces ("file name", "match quality", "search type", "samplerate")
    avail = set(pf.schema_arrow.names)
    col_fname = "file name" if "file name" in avail else "file_name"
    col_mq = "match quality" if "match quality" in avail else "match_quality"
    col_st = "search type" if "search type" in avail else "search_type"
    col_sr = "samplerate" if "samplerate" in avail else "sample_rate"
    meta_cols = [
        c
        for c in (col_fname, "transcript", "duration", col_mq, "CER", col_st, col_sr)
        if c in avail
    ]
    tbl_meta = pf.read(columns=meta_cols).to_pydict()
    n = len(tbl_meta["transcript"])
    pass_indices: list[int] = []
    for i in range(n):
        total += 1
        dur = float(tbl_meta["duration"][i] or 0.0) if "duration" in tbl_meta else 0.0
        total_raw_dur += dur
        mq = str(tbl_meta[col_mq][i] or "").strip().upper()
        mq_counts[mq] += 1
        if mq == "HIGH":
            high_raw_dur += dur
            try:
                c = float(tbl_meta["CER"][i])
                if math.isfinite(c):
                    cer_high_vals.append(c)
            except (TypeError, ValueError):
                pass

        reason = filter_mana_metadata(
            tbl_meta[col_mq][i],
            tbl_meta["CER"][i],
            tbl_meta["transcript"][i],
            max_cer=max_cer,
        )
        if reason:
            rejected[reason] += 1
            continue
        if dur > 0 and dur < min_dur:
            rejected["too_short"] += 1
            continue
        if dur > max_dur:
            rejected["too_long"] += 1
            continue
        pass_indices.append(i)

    if pass_indices:
        pass_set = set(pass_indices)
        row_i = 0
        for batch in pf.iter_batches(batch_size=128, columns=["audio"]):
            audio_col = batch.column(0)
            for j in range(len(audio_col)):
                if row_i in pass_set:
                    cid = str(tbl_meta[col_fname][row_i])
                    sr_hint = (
                        int(round(float(tbl_meta[col_sr][row_i])))
                        if col_sr in tbl_meta and tbl_meta[col_sr][row_i]
                        else 44100
                    )
                    cell = audio_col[j]
                    audio_val = (
                        cell.values.to_numpy(zero_copy_only=False)
                        if hasattr(cell, "values") and cell.values is not None
                        else cell.as_py()
                    )
                    rec, reason, detail = _common_text_and_audio_check(
                        clip_id=cid,
                        text=tbl_meta["transcript"][row_i],
                        lang="fa",
                        speaker_id="fa_mana_single",
                        audio_val=audio_val,
                        sample_rate_hint=sr_hint,
                        min_dur_s=min_dur,
                        max_dur_s=max_dur,
                        extra={
                            "source_file": Path(pq_path).name,
                            "row_idx": row_i,
                            "match_quality": "HIGH",
                            "cer": round(float(tbl_meta["CER"][row_i]), 4),
                            "search_type": str(
                                tbl_meta.get(col_st, [""] * n)[row_i] or ""
                            ),
                        },
                    )
                    if reason:
                        rejected[reason] += 1
                        if detail and len(samples_rej) < 20:
                            samples_rej.append({"reason": reason, **detail})
                    else:
                        kept.append(rec)
                row_i += 1

    return {
        "total": total,
        "total_raw_dur": total_raw_dur,
        "high_raw_dur": high_raw_dur,
        "mq_counts": mq_counts,
        "cer_high_vals": cer_high_vals,
        "kept": kept,
        "rejected": rejected,
        "samples": samples_rej,
    }


def _proc_opentts_uk_parquet(
    args: tuple[str, str, float, float],
) -> dict[str, Any]:
    pq_path, spk_name, min_dur, max_dur = args
    pf = pq.ParquetFile(pq_path)
    kept, rejected, samples_rej = [], Counter(), []
    total = 0
    for batch in pf.iter_batches(batch_size=256):
        cols = batch.to_pydict()
        n = len(cols["transcription"])
        for i in range(n):
            total += 1
            cid = f"{spk_name}:{total - 1:05d}"
            text_plain = cols["transcription"][i] or ""
            text_stressed = cols.get("transcription_stressed", [""] * n)[i] or ""
            rec, reason, detail = _common_text_and_audio_check(
                clip_id=cid,
                text=text_plain,
                lang="uk",
                speaker_id=spk_name,
                audio_val=cols["audio"][i],
                sample_rate_hint=48000,
                min_dur_s=min_dur,
                max_dur_s=max_dur,
                extra={
                    "source_file": Path(pq_path).name,
                    "row_idx": total - 1,
                    "text_stressed": text_stressed,
                },
            )
            if reason:
                rejected[reason] += 1
                if detail and len(samples_rej) < 30:
                    samples_rej.append({"reason": reason, **detail})
            else:
                kept.append(rec)
    return {"total": total, "kept": kept, "rejected": rejected, "samples": samples_rej}


def _proc_vctk_parquet(
    args: tuple[str, set[tuple[str, str]], float, float, float],
) -> dict[str, Any]:
    pq_path, allowed_pairs, min_dur, max_dur, max_ctc = args
    pf = pq.ParquetFile(pq_path)
    kept, rejected, samples_rej = [], Counter(), []
    mic_lf: dict[str, list[float]] = {"mic1": [], "mic2": [], "p280_mic1": []}
    total = 0
    for batch in pf.iter_batches(batch_size=256):
        cols = batch.to_pydict()
        n = len(cols["id"])
        for i in range(n):
            total += 1
            uid = str(cols["id"][i])
            mic = str(cols["mic_id"][i])
            spk = str(cols["speaker_id"][i])
            ctc = cols.get("ctc_mismatch", [0.0] * n)[i]
            ctc_f = float(ctc) if ctc is not None and math.isfinite(float(ctc)) else 0.0

            # Sample mic1 vs mic2 low-frequency rumble on every 20th row (plus all p280)
            if (uid, mic) not in allowed_pairs:
                if (mic == "mic1" and (total % 40 == 0 or spk == "p280")):
                    try:
                        s, sr, _ = decode_audio_field(cols["audio"][i], sample_rate_hint=48000)
                        fp_tmp = audio_fingerprint(s, sr)
                        if fp_tmp["valid"]:
                            if spk == "p280":
                                mic_lf["p280_mic1"].append(fp_tmp["low_freq_ratio"])
                            else:
                                mic_lf["mic1"].append(fp_tmp["low_freq_ratio"])
                    except Exception:
                        pass
                continue

            if spk in _CTX["heldout_vctk_speakers"]:
                rejected["heldout_voice_preset_speaker"] += 1
                continue
            if ctc_f > max_ctc:
                rejected["vctk_high_ctc_mismatch"] += 1
                continue

            rec, reason, detail = _common_text_and_audio_check(
                clip_id=f"{uid}_{mic}",
                text=cols["text_original"][i] or cols.get("text_normalized", [""] * n)[i],
                lang="en",
                speaker_id=f"vctk_{spk}",
                audio_val=cols["audio"][i],
                sample_rate_hint=48000,
                min_dur_s=min_dur,
                max_dur_s=max_dur,
                extra={
                    "source_file": Path(pq_path).name,
                    "row_idx": total - 1,
                    "vctk_id": uid,
                    "vctk_speaker": spk,
                    "mic_id": mic,
                    "ctc_mismatch": round(ctc_f, 4),
                    "text_normalized": cols.get("text_normalized", [""] * n)[i] or "",
                },
            )
            if reason:
                rejected[reason] += 1
                if detail and len(samples_rej) < 20:
                    samples_rej.append({"reason": reason, **detail})
            else:
                if mic == "mic2" and len(mic_lf["mic2"]) < 2000:
                    mic_lf["mic2"].append(rec["low_freq_ratio"])
                kept.append(rec)
    return {
        "total": total,
        "kept": kept,
        "rejected": rejected,
        "samples": samples_rej,
        "mic_lf": mic_lf,
    }


def _proc_libritts_parquet(args: tuple[str, float, float]) -> dict[str, Any]:
    pq_path, min_dur, max_dur = args
    pf = pq.ParquetFile(pq_path)
    subset = Path(pq_path).parent.name  # train.clean.100 or train.clean.360
    kept, rejected, samples_rej = [], Counter(), []
    total = 0

    meta_cols = [
        c
        for c in ("id", "speaker_id", "chapter_id", "text_original", "text_normalized", "path")
        if c in pf.schema_arrow.names
    ]
    tbl_meta = pf.read(columns=meta_cols).to_pydict()
    n = len(tbl_meta["id"])
    pass_indices: list[int] = []
    # Also track how many rows pass text/book overlap even if reader overlapped HiFiTTS2 train
    reader_overlap_but_new_text = 0

    for i in range(n):
        total += 1
        spk = str(tbl_meta["speaker_id"][i]).strip()
        ch = str(tbl_meta["chapter_id"][i]).strip()
        txt = (tbl_meta.get("text_original", [""] * n)[i] or tbl_meta.get("text_normalized", [""] * n)[i] or "").strip()

        r_meta = filter_libritts_metadata(
            spk,
            ch,
            heldout_libri_speakers=_CTX["heldout_libri_speakers"],
            hifi_readers_valtest=_CTX["hifi_readers_valtest"],
            hifi_readers_train=_CTX["hifi_readers_train"],
            hifi_books_all=_CTX["hifi_books_all"],
        )
        if r_meta is not None:
            rejected[r_meta] += 1
            if r_meta == "hifitts2_train_reader_overlap":
                ek = exact_text_key(txt)
                nk = normalize_text(txt, lang="en")
                if nk:
                    v5_h = check_v5_text_overlap(
                        sha256_u64(nk),
                        sha256_u64(ek),
                        _CTX["v5_norm_all"],
                        _CTX["v5_exact_all"],
                        _CTX["v5_norm_vt"],
                        _CTX["v5_exact_vt"],
                    )
                    if v5_h is None:
                        reader_overlap_but_new_text += 1
            continue

        # Fast pre-check text overlap BEFORE decoding audio!
        ek = exact_text_key(txt)
        nk = normalize_text(txt, lang="en")
        if len(nk) < 2:
            rejected["empty_or_short_text"] += 1
            continue
        eh_hex, nh_hex = sha256_hex(ek), sha256_hex(nk)
        if eh_hex in _CTX["heldout_exact"] or nh_hex in _CTX["heldout_norm"]:
            rejected["heldout_eval_prompt"] += 1
            continue
        v5_h = check_v5_text_overlap(
            sha256_u64(nk),
            sha256_u64(ek),
            _CTX["v5_norm_all"],
            _CTX["v5_exact_all"],
            _CTX["v5_norm_vt"],
            _CTX["v5_exact_vt"],
        )
        if v5_h is not None:
            rejected[v5_h] += 1
            if len(samples_rej) < 20:
                samples_rej.append({"reason": v5_h, "clip_id": str(tbl_meta["id"][i]), "text": txt[:100]})
            continue

        pass_indices.append(i)

    if pass_indices:
        pass_set = set(pass_indices)
        row_i = 0
        for batch in pf.iter_batches(batch_size=128, columns=["audio"]):
            audio_col = batch.column(0)
            for j in range(len(audio_col)):
                if row_i in pass_set:
                    cid = str(tbl_meta["id"][row_i])
                    spk = str(tbl_meta["speaker_id"][row_i]).strip()
                    ch = str(tbl_meta["chapter_id"][row_i]).strip()
                    txt = (
                        tbl_meta.get("text_original", [""] * n)[row_i]
                        or tbl_meta.get("text_normalized", [""] * n)[row_i]
                        or ""
                    ).strip()
                    rec, reason, detail = _common_text_and_audio_check(
                        clip_id=cid,
                        text=txt,
                        lang="en",
                        speaker_id=f"librittsr_{spk}",
                        audio_val=audio_col[j].as_py(),
                        sample_rate_hint=24000,
                        min_dur_s=min_dur,
                        max_dur_s=max_dur,
                        extra={
                            "source_file": f"{subset}/{Path(pq_path).name}",
                            "row_idx": row_i,
                            "subset": subset,
                            "libri_speaker": spk,
                            "chapter_id": ch,
                        },
                    )
                    if reason:
                        rejected[reason] += 1
                        if detail and len(samples_rej) < 20:
                            samples_rej.append({"reason": reason, **detail})
                    else:
                        kept.append(rec)
                row_i += 1

    return {
        "total": total,
        "kept": kept,
        "rejected": rejected,
        "samples": samples_rej,
        "reader_overlap_but_new_text": reader_overlap_but_new_text,
    }


# ---------------------------------------------------------------------------
# Dataset orchestrators
# ---------------------------------------------------------------------------


def process_fleurs_r(
    spec: DatasetSpec, root: Path, *, min_dur: float, max_dur: float
) -> dict[str, Any]:
    _init_worker(str(root), spec.lang, check_subseq=False)
    staged_dir = root / "raw" / spec.key / spec.revision / "data" / spec.locale
    train_tsv = staged_dir / "train.tsv"
    dev_tsv = staged_dir / "dev.tsv"
    test_tsv = staged_dir / "test.tsv"
    train_tar = staged_dir / "audio" / "train.tar.gz"

    # Build strict dev+test blocklist (filenames + normalized/exact prompts + col-0 sentence IDs!)
    devtest_files: set[str] = set()
    devtest_norm: set[str] = set()
    devtest_sent_ids: set[str] = set()
    for tsv_p in (dev_tsv, test_tsv):
        if tsv_p.exists():
            for line in tsv_p.read_text(encoding="utf-8").splitlines():
                if not line.strip():
                    continue
                parts = line.split("\t")
                if len(parts) >= 4:
                    devtest_sent_ids.add(parts[0].strip())
                    devtest_files.add(parts[1].strip())
                    for col in (parts[2], parts[3]):
                        nk = normalize_text(col, lang=spec.lang)
                        if nk:
                            devtest_norm.add(sha256_hex(nk))

    # Parse train.tsv: col0=id (DO NOT USE AS SPEAKER!), col1=filename, col2=raw_text, col3=norm_text
    train_rows: dict[str, dict[str, Any]] = {}
    col0_genders: dict[str, set[str]] = defaultdict(set)
    for line in train_tsv.read_text(encoding="utf-8").splitlines():
        if not line.strip():
            continue
        parts = line.split("\t")
        if len(parts) < 7:
            continue
        col0_genders[parts[0].strip()].add(parts[6].strip())
        train_rows[parts[1].strip()] = {
            "fleurs_sent_id": parts[0].strip(),
            "filename": parts[1].strip(),
            "raw_text": parts[2].strip(),
            "norm_text_tsv": parts[3].strip(),
            "num_samples": int(parts[5]),
            "gender": parts[6].strip(),
        }

    kept: list[dict[str, Any]] = []
    rejected: Counter = Counter()
    samples_rej: list[dict[str, Any]] = []
    total_tar_files = 0

    with tarfile.open(train_tar, mode="r:gz") as tf:
        for member in tf:
            if not member.isfile():
                continue
            fname = Path(member.name).name
            if fname not in train_rows:
                continue
            total_tar_files += 1
            meta = train_rows[fname]

            if fname in devtest_files or fname in _CTX["heldout_filenames"]:
                rejected["fleurs_devtest_or_preset_file"] += 1
                continue
            nk_raw = normalize_text(meta["raw_text"], lang=spec.lang)
            if (
                meta["fleurs_sent_id"] in devtest_sent_ids
                or (nk_raw and sha256_hex(nk_raw) in devtest_norm)
            ):
                rejected["fleurs_devtest_prompt_overlap"] += 1
                if len(samples_rej) < 20:
                    samples_rej.append(
                        {"reason": "fleurs_devtest_prompt_overlap", "file": fname}
                    )
                continue

            raw_bytes = tf.extractfile(member).read()
            rec, reason, detail = _common_text_and_audio_check(
                clip_id=f"{spec.locale}:{fname}",
                text=meta["raw_text"],
                lang=spec.lang,
                speaker_id=None,  # CRITICAL: target-only, never use col0 as speaker_id!
                audio_val={"bytes": raw_bytes, "path": fname},
                sample_rate_hint=24000,
                min_dur_s=min_dur,
                max_dur_s=max_dur,
                extra={
                    "target_only": True,
                    "locale": spec.locale,
                    "fleurs_sent_id": meta["fleurs_sent_id"],
                    "gender": meta["gender"],
                    "source_file": f"data/{spec.locale}/audio/train.tar.gz:{fname}",
                },
            )
            if reason:
                rejected[reason] += 1
                if detail and len(samples_rej) < 20:
                    samples_rej.append({"reason": reason, **detail})
            else:
                kept.append(rec)

    final_kept, dedup_rej = deduplicate_kept_records(
        kept, dedup_mode="target_only_audio"
    )
    rejected.update(dedup_rej)

    unique_prompts = len({r["norm_sha256"] for r in final_kept})
    extra_stats = {
        "train_tsv_rows": len(train_rows),
        "tar_matched_files": total_tar_files,
        "col0_unique_ids": len(col0_genders),
        "col0_multi_gender_ids": sum(len(g) > 1 for g in col0_genders.values()),
        "devtest_blocked_prompts": len(devtest_norm),
        "unique_kept_prompts": unique_prompts,
        "target_only": True,
    }
    return _finalize_dataset(
        spec, root, len(train_rows), final_kept, rejected, samples_rej, extra_stats
    )


def _finalize_dataset(
    spec: DatasetSpec,
    root: Path,
    total_raw_rows: int,
    final_kept: list[dict[str, Any]],
    rejected: Counter,
    samples_rej: list[dict[str, Any]],
    extra_stats: dict[str, Any],
) -> dict[str, Any]:
    manifests_dir = root / "manifests"
    reports_dir = root / "reports"
    manifests_dir.mkdir(parents=True, exist_ok=True)
    reports_dir.mkdir(parents=True, exist_ok=True)

    manifest_path = manifests_dir / f"{spec.key}.jsonl"
    # Strip env_vec from JSONL manifest to keep it lean & fast to stream
    with manifest_path.open("w", encoding="utf-8") as fp:
        for r in final_kept:
            out_r = {k: v for k, v in r.items() if k != "env_vec"}
            out_r["dataset"] = spec.key
            out_r["repo_id"] = spec.repo_id
            out_r["revision"] = spec.revision
            out_r["license"] = spec.license
            out_r["target_only"] = bool(r.get("target_only", spec.target_only))
            fp.write(json.dumps(out_r, ensure_ascii=False) + "\n")

    durs = np.array([r["duration_s"] for r in final_kept], dtype=np.float64)
    total_hours = float(durs.sum() / 3600.0) if len(durs) else 0.0
    speakers = sorted({r["speaker_id"] for r in final_kept if r.get("speaker_id")})
    unique_norm_prompts = len({r["norm_sha256"] for r in final_kept})

    staged_dir = root / "raw" / spec.key / spec.revision
    staged_bytes = sum(
        f.stat().st_size for f in staged_dir.rglob("*") if f.is_file()
    )

    report = {
        "key": spec.key,
        "lang": spec.lang,
        "repo_id": spec.repo_id,
        "revision": spec.revision,
        "license": spec.license,
        "target_only": spec.target_only,
        "staged_dir": str(staged_dir),
        "staged_gb": round(staged_bytes / 1e9, 3),
        "manifest_path": str(manifest_path),
        "raw_rows": int(total_raw_rows),
        "kept_clips": len(final_kept),
        "kept_hours": round(total_hours, 4),
        "kept_speakers": len(speakers),
        "unique_norm_prompts": unique_norm_prompts,
        "dur_p10_p50_p90": (
            [round(float(x), 2) for x in np.percentile(durs, [10, 50, 90])]
            if len(durs)
            else [0.0, 0.0, 0.0]
        ),
        "clips_lt_1_5s": int(np.sum(durs < 1.5)) if len(durs) else 0,
        "sample_rates": sorted({int(r["sr"]) for r in final_kept}),
        "rejected_total": int(sum(rejected.values())),
        "rejected_by_reason": dict(sorted(rejected.items())),
        "sample_rejections": samples_rej[:25],
        "extra": extra_stats,
    }
    report_path = reports_dir / f"{spec.key}.json"
    report_path.write_text(json.dumps(report, indent=2, ensure_ascii=False), encoding="utf-8")
    print(
        f"[process] DONE {spec.key}: raw={total_raw_rows:,} -> kept={len(final_kept):,} "
        f"({total_hours:.2f} h, {len(speakers)} spk, {unique_norm_prompts:,} uniq prompts) "
        f"| rejected={dict(rejected)}",
        flush=True,
    )
    return report


def process_dataset(
    key: str,
    root: Path,
    *,
    workers: int = 8,
    min_dur: float = 1.0,
    max_dur: float = 30.0,
    mana_max_cer: float = 0.15,
    vctk_max_ctc: float = 0.25,
    cross_blocklist_manifest: Path | None = None,
) -> dict[str, Any]:
    t0 = time.perf_counter()
    spec = DATASETS[key]
    print(f"[process] START {key} ({spec.repo_id}) workers={workers}", flush=True)

    if spec.kind == "fleurs_r":
        rep = process_fleurs_r(spec, root, min_dur=min_dur, max_dur=max_dur)
        rep["elapsed_s"] = round(time.perf_counter() - t0, 2)
        (root / "reports" / f"{spec.key}.json").write_text(
            json.dumps(rep, indent=2, ensure_ascii=False), encoding="utf-8"
        )
        return rep

    staged_dir = root / "raw" / spec.key / spec.revision
    parquets = sorted(str(p) for p in staged_dir.rglob("*.parquet"))
    if not parquets:
        raise FileNotFoundError(f"No parquet files found under {staged_dir}")

    cross_norm_blocklist: set[str] | None = None
    if cross_blocklist_manifest and cross_blocklist_manifest.exists():
        cross_norm_blocklist = set()
        with cross_blocklist_manifest.open("r", encoding="utf-8") as fp:
            for line in fp:
                if line.strip():
                    cross_norm_blocklist.add(json.loads(line)["norm_sha256"])
        print(
            f"[process] Loaded {len(cross_norm_blocklist):,} cross-dataset blocklist prompts from {cross_blocklist_manifest}",
            flush=True,
        )

    check_subseq = spec.key in ("uk_opentts_tetiana", "fa_mana_tts")
    kept_raw: list[dict[str, Any]] = []
    rejected: Counter = Counter()
    samples_rej: list[dict[str, Any]] = []
    total_raw = 0
    extra_stats: dict[str, Any] = {}

    if spec.kind == "mc_pl":
        with ProcessPoolExecutor(
            max_workers=min(workers, len(parquets)),
            initializer=_init_worker,
            initargs=(str(root), spec.lang, check_subseq),
        ) as pool:
            for res in pool.map(
                _proc_mc_pl_parquet, [(p, min_dur, max_dur) for p in parquets]
            ):
                total_raw += res["total"]
                kept_raw.extend(res["kept"])
                rejected.update(res["rejected"])
                samples_rej.extend(res["samples"])
        dedup_mode = "single_speaker"

    elif spec.kind == "mana_fa":
        mq_counts: Counter = Counter()
        cer_high: list[float] = []
        raw_dur = 0.0
        high_dur = 0.0
        with ProcessPoolExecutor(
            max_workers=min(workers, len(parquets)),
            initializer=_init_worker,
            initargs=(str(root), spec.lang, check_subseq),
        ) as pool:
            for res in pool.map(
                _proc_mana_fa_parquet,
                [(p, min_dur, max_dur, mana_max_cer) for p in parquets],
            ):
                total_raw += res["total"]
                raw_dur += res["total_raw_dur"]
                high_dur += res["high_raw_dur"]
                mq_counts.update(res["mq_counts"])
                cer_high.extend(res["cer_high_vals"])
                kept_raw.extend(res["kept"])
                rejected.update(res["rejected"])
                samples_rej.extend(res["samples"])
        cer_arr = np.array(cer_high, dtype=np.float64) if cer_high else np.array([0.0])
        extra_stats = {
            "raw_total_hours_metadata": round(raw_dur / 3600.0, 2),
            "high_alignment_raw_hours": round(high_dur / 3600.0, 2),
            "match_quality_counts": dict(mq_counts),
            "mana_max_cer_gate": mana_max_cer,
            "high_cer_quantiles_p50_p90_p95_p99": [
                round(float(x), 4) for x in np.percentile(cer_arr, [50, 90, 95, 99])
            ],
            "high_cer_le_0_05": int(np.sum(cer_arr <= 0.05)),
            "high_cer_le_0_10": int(np.sum(cer_arr <= 0.10)),
            "high_cer_le_0_15": int(np.sum(cer_arr <= 0.15)),
            "high_cer_gt_0_15": int(np.sum(cer_arr > 0.15)),
        }
        dedup_mode = "single_speaker"

    elif spec.kind == "opentts_uk":
        spk_name = "uk_oleksa" if "oleksa" in spec.key else "uk_tetiana"
        _init_worker(str(root), spec.lang, check_subseq)
        for p in parquets:
            res = _proc_opentts_uk_parquet((p, spk_name, min_dur, max_dur))
            total_raw += res["total"]
            kept_raw.extend(res["kept"])
            rejected.update(res["rejected"])
            samples_rej.extend(res["samples"])
        dedup_mode = "single_speaker"

    elif spec.kind == "vctk_en":
        # Fast pass 1: read metadata across all 22 parquets for single-mic selection & CTC stats
        all_meta: list[dict[str, Any]] = []
        ctc_vals: list[float] = []
        for p in parquets:
            tbl = pq.read_table(
                p, columns=["id", "speaker_id", "mic_id", "duration_s", "ctc_mismatch"]
            ).to_pydict()
            for i in range(len(tbl["id"])):
                all_meta.append(
                    {
                        "id": str(tbl["id"][i]),
                        "speaker_id": str(tbl["speaker_id"][i]),
                        "mic_id": str(tbl["mic_id"][i]),
                    }
                )
                c = tbl["ctc_mismatch"][i]
                if c is not None and math.isfinite(float(c)):
                    ctc_vals.append(float(c))
        total_raw = len(all_meta)
        selected_meta, mic_stats = select_vctk_single_mic(
            all_meta, allow_p280_mic1=False
        )
        allowed_pairs = {(r["id"], r["mic_id"]) for r in selected_meta}
        rejected["vctk_dropped_paired_mic1"] += mic_stats["dropped_paired_mic1"]
        rejected["vctk_dropped_unpaired_mic1_p280"] += mic_stats["dropped_unpaired_mic1"]

        mic_lf_all: dict[str, list[float]] = {"mic1": [], "mic2": [], "p280_mic1": []}
        with ProcessPoolExecutor(
            max_workers=min(workers, len(parquets)),
            initializer=_init_worker,
            initargs=(str(root), spec.lang, False),
        ) as pool:
            for res in pool.map(
                _proc_vctk_parquet,
                [(p, allowed_pairs, min_dur, max_dur, vctk_max_ctc) for p in parquets],
            ):
                kept_raw.extend(res["kept"])
                rejected.update(res["rejected"])
                samples_rej.extend(res["samples"])
                for k_m in mic_lf_all:
                    mic_lf_all[k_m].extend(res["mic_lf"][k_m])

        ctc_arr = np.array(ctc_vals, dtype=np.float64) if ctc_vals else np.array([0.0])

        def _lf_summary(vals: list[float]) -> dict[str, Any]:
            if not vals:
                return {"n": 0}
            a = np.array(vals, dtype=np.float64)
            return {
                "n": len(vals),
                "median": round(float(np.median(a)), 5),
                "mean": round(float(np.mean(a)), 5),
                "p90": round(float(np.percentile(a, 90)), 5),
            }

        extra_stats = {
            "unique_utterance_ids": len({r["id"] for r in all_meta}),
            "unique_raw_speakers": len({r["speaker_id"] for r in all_meta}),
            "mic_selection": dict(mic_stats),
            "vctk_max_ctc_gate": vctk_max_ctc,
            "ctc_quantiles_p50_p90_p95_p99": [
                round(float(x), 4) for x in np.percentile(ctc_arr, [50, 90, 95, 99])
            ],
            "low_freq_lt80hz_ratio": {
                k_m: _lf_summary(v_m) for k_m, v_m in mic_lf_all.items()
            },
        }
        dedup_mode = "multi_speaker_per_spk"

    elif spec.kind == "libritts_r_en":
        reader_overlap_new_text = 0
        with ProcessPoolExecutor(
            max_workers=min(workers, len(parquets)),
            initializer=_init_worker,
            initargs=(str(root), spec.lang, False),
        ) as pool:
            for res in pool.map(
                _proc_libritts_parquet, [(p, min_dur, max_dur) for p in parquets]
            ):
                total_raw += res["total"]
                kept_raw.extend(res["kept"])
                rejected.update(res["rejected"])
                samples_rej.extend(res["samples"])
                reader_overlap_new_text += res["reader_overlap_but_new_text"]
        subset_counts = Counter(r.get("subset", "") for r in kept_raw)
        extra_stats = {
            "kept_pre_dedup_by_subset": dict(subset_counts),
            "hifitts2_train_reader_overlap_with_unseen_text_rows": reader_overlap_new_text,
        }
        dedup_mode = "multi_speaker_per_spk"

    else:
        raise ValueError(f"Unknown dataset kind: {spec.kind}")

    # Deterministic sort before deduplication so kept set is 100% reproducible across worker order
    kept_raw.sort(key=lambda r: r["clip_id"])
    final_kept, dedup_rej = deduplicate_kept_records(
        kept_raw, dedup_mode=dedup_mode, cross_norm_blocklist=cross_norm_blocklist
    )
    rejected.update(dedup_rej)

    rep = _finalize_dataset(
        spec, root, total_raw, final_kept, rejected, samples_rej, extra_stats
    )
    rep["elapsed_s"] = round(time.perf_counter() - t0, 2)
    (root / "reports" / f"{spec.key}.json").write_text(
        json.dumps(rep, indent=2, ensure_ascii=False), encoding="utf-8"
    )
    return rep


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("dataset", choices=list(DATASETS.keys()))
    ap.add_argument("--root", type=Path, default=DEFAULT_ROOT)
    ap.add_argument("--workers", type=int, default=8)
    ap.add_argument("--min-dur", type=float, default=1.0)
    ap.add_argument("--max-dur", type=float, default=30.0)
    ap.add_argument("--mana-max-cer", type=float, default=0.15)
    ap.add_argument("--vctk-max-ctc", type=float, default=0.25)
    ap.add_argument("--cross-blocklist-manifest", type=Path, default=None)
    args = ap.parse_args()
    process_dataset(
        args.dataset,
        args.root,
        workers=args.workers,
        min_dur=args.min_dur,
        max_dur=args.max_dur,
        mana_max_cer=args.mana_max_cer,
        vctk_max_ctc=args.vctk_max_ctc,
        cross_blocklist_manifest=args.cross_blocklist_manifest,
    )


if __name__ == "__main__":
    main()
