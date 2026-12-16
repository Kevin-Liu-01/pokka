"""Unit tests for Pokka v5.2 dataset ingestion, deduplication, and contamination guards."""

from __future__ import annotations

import io
import math
import sys
from pathlib import Path

import numpy as np
import pytest
import soundfile as sf

_INGEST_DIR = Path(__file__).resolve().parents[1] / "training" / "ingest_v52"
if str(_INGEST_DIR) not in sys.path:
    sys.path.insert(0, str(_INGEST_DIR))

from common import (  # noqa: E402
    DATASETS,
    HELDOUT_LIBRI_SPEAKERS,
    HELDOUT_VCTK_SPEAKERS,
    audio_fingerprint,
    exact_text_key,
    frame_log_rms_envelope,
    max_subsequence_corr,
    normalize_text,
    parse_hifitts2_origin,
    sha256_hex,
    sha256_u64,
)
from process_dataset import (  # noqa: E402
    check_v5_text_overlap,
    decode_audio_field,
    deduplicate_kept_records,
    filter_libritts_metadata,
    filter_mana_metadata,
    match_voice_preset_audio,
    select_vctk_single_mic,
)
from summarize import summarize_reports  # noqa: E402


def _tone(dur_s: float, sr: int = 24000, f0: float = 220.0, amp: float = 0.25) -> np.ndarray:
    t = np.arange(int(dur_s * sr), dtype=np.float32) / sr
    # Modulated multi-harmonic signal so envelope has real temporal structure
    env = 0.5 + 0.4 * np.sin(2.0 * math.pi * 1.7 * t) + 0.1 * np.cos(2.0 * math.pi * 4.3 * t)
    sig = amp * env * (np.sin(2.0 * math.pi * f0 * t) + 0.4 * np.sin(2.0 * math.pi * 3.1 * f0 * t))
    return sig.astype(np.float32)


def test_normalize_text_multilingual_folding():
    # Ukrainian stress markers fold identically to plain text
    plain_uk = "Привіт, Україно!"
    stressed_uk = "Приві\u0301т, Украї\u0301но!"
    plus_uk = "Приві+т, Украї+но!"
    assert normalize_text(plain_uk, lang="uk") == normalize_text(stressed_uk, lang="uk")
    assert normalize_text(plain_uk, lang="uk") == normalize_text(plus_uk, lang="uk")

    # Persian/Arabic kaf/yeh + ZWNJ + diacritics fold cleanly
    fa_a = "می‌خواهم کتاب بخوانم"
    fa_b = "مي خواهم كِتاب بخوانم"
    assert normalize_text(fa_a, lang="fa") == normalize_text(fa_b, lang="fa")

    # NFKC + punctuation stripping matches audit_v52/overlap.py
    assert normalize_text("Hello, World! 123") == "helloworld123"
    assert exact_text_key("  Hello,   World! ") == "hello, world!"


def test_parse_hifitts2_origin():
    origin = "v1:en:hifitts2:1324/1691/1324_1691_city_of_god_ds_librivox-cityofgod_12b_augustine_14.flac"
    rid, bid, cstem = parse_hifitts2_origin(origin)
    assert rid == "1324"
    assert bid == "1691"
    assert cstem == "1324_1691_city_of_god_ds_librivox-cityofgod_12b_augustine"


def test_decode_audio_field_formats():
    sig = _tone(1.5, sr=24000)
    buf = io.BytesIO()
    sf.write(buf, sig, 24000, format="WAV")
    wav_bytes = buf.getvalue()

    # 1. HF Audio dict with bytes
    s1, sr1, p1 = decode_audio_field({"bytes": wav_bytes, "path": "clip.wav"})
    assert sr1 == 24000 and p1 == "clip.wav" and abs(len(s1) - len(sig)) <= 4

    # 2. Mana-TTS raw numeric sample array + sample_rate hint
    s2, sr2, _ = decode_audio_field(sig.tolist(), sample_rate_hint=44100)
    assert sr2 == 44100 and len(s2) == len(sig)

    # 3. Int16-range sample array auto-scales to [-1, 1]
    s3, sr3, _ = decode_audio_field((sig * 32768.0).tolist(), sample_rate_hint=44100)
    assert sr3 == 44100 and float(np.max(np.abs(s3))) <= 1.0


def test_mana_metadata_filtering():
    assert filter_mana_metadata("HIGH", 0.04, "سلام دنیا") is None
    assert filter_mana_metadata("MIDDLE", 0.01, "سلام دنیا") == "mana_alignment_middle"
    assert filter_mana_metadata("HIGH", 0.25, "سلام دنیا", max_cer=0.15) == "mana_high_cer"
    assert filter_mana_metadata("HIGH", float("nan"), "سلام دنیا") == "mana_invalid_cer"
    assert filter_mana_metadata("HIGH", 0.0, "   ") == "empty_text"


def test_libritts_metadata_filtering():
    hifi_vt = {"1001", "2002"}
    hifi_tr = {"3003", "4004"}
    hifi_books = {"5555/9999"}
    assert (
        filter_libritts_metadata(
            "5105",
            "28233",
            heldout_libri_speakers=set(HELDOUT_LIBRI_SPEAKERS),
            hifi_readers_valtest=hifi_vt,
            hifi_readers_train=hifi_tr,
            hifi_books_all=hifi_books,
        )
        == "heldout_voice_preset_speaker"
    )
    assert (
        filter_libritts_metadata(
            "1001",
            "123",
            heldout_libri_speakers=set(HELDOUT_LIBRI_SPEAKERS),
            hifi_readers_valtest=hifi_vt,
            hifi_readers_train=hifi_tr,
            hifi_books_all=hifi_books,
        )
        == "hifitts2_valtest_reader_overlap"
    )
    assert (
        filter_libritts_metadata(
            "3003",
            "123",
            heldout_libri_speakers=set(HELDOUT_LIBRI_SPEAKERS),
            hifi_readers_valtest=hifi_vt,
            hifi_readers_train=hifi_tr,
            hifi_books_all=hifi_books,
        )
        == "hifitts2_train_reader_overlap"
    )
    assert (
        filter_libritts_metadata(
            "5555",
            "9999",
            heldout_libri_speakers=set(HELDOUT_LIBRI_SPEAKERS),
            hifi_readers_valtest=hifi_vt,
            hifi_readers_train=hifi_tr,
            hifi_books_all=hifi_books,
        )
        == "hifitts2_book_overlap"
    )
    assert (
        filter_libritts_metadata(
            "7777",
            "8888",
            heldout_libri_speakers=set(HELDOUT_LIBRI_SPEAKERS),
            hifi_readers_valtest=hifi_vt,
            hifi_readers_train=hifi_tr,
            hifi_books_all=hifi_books,
        )
        is None
    )


def test_vctk_single_mic_selection():
    rows = [
        {"id": "p225_001", "speaker_id": "p225", "mic_id": "mic1"},
        {"id": "p225_001", "speaker_id": "p225", "mic_id": "mic2"},
        {"id": "p280_001", "speaker_id": "p280", "mic_id": "mic1"},
    ]
    sel_strict, st_strict = select_vctk_single_mic(rows, allow_p280_mic1=False)
    assert len(sel_strict) == 1
    assert sel_strict[0]["id"] == "p225_001" and sel_strict[0]["mic_id"] == "mic2"
    assert st_strict["dropped_paired_mic1"] == 1
    assert st_strict["dropped_unpaired_mic1"] == 1

    sel_p280, st_p280 = select_vctk_single_mic(rows, allow_p280_mic1=True)
    assert len(sel_p280) == 2
    assert st_p280["selected_p280_mic1"] == 1


def test_v5_text_overlap_priority_valtest_over_train():
    h_vt = sha256_u64("valtestprompt")
    h_tr = sha256_u64("trainprompt")
    h_new = sha256_u64("brandnewprompt")

    v5_all = np.sort(np.array([h_vt, h_tr], dtype=np.uint64))
    v5_vt = np.sort(np.array([h_vt], dtype=np.uint64))
    empty = np.array([], dtype=np.uint64)

    assert check_v5_text_overlap(h_vt, np.uint64(0), v5_all, empty, v5_vt, empty) == "v5_valtest_text_overlap"
    assert check_v5_text_overlap(h_tr, np.uint64(0), v5_all, empty, v5_vt, empty) == "v5_train_text_overlap"
    assert check_v5_text_overlap(h_new, np.uint64(0), v5_all, empty, v5_vt, empty) is None


def test_audio_fingerprint_and_cropped_preset_subsequence_match():
    # Simulate an 8-second Tetiana recording and a 5.04-second cropped voice preset from its interior!
    full = _tone(8.0, sr=48000, f0=195.0)
    # Add distinctive amplitude dips so temporal envelope is unique
    full[int(1.0 * 48000) : int(1.4 * 48000)] *= 0.05
    full[int(3.2 * 48000) : int(3.7 * 48000)] *= 0.05
    full[int(5.5 * 48000) : int(6.0 * 48000)] *= 0.05
    crop_5s = full[int(0.8 * 48000) : int(5.84 * 48000)]

    # Resample crop to 24 kHz just like pokka-v5-voices/previews/uk_ref.wav
    crop_24k = crop_5s[::2]
    ref_fp = audio_fingerprint(crop_24k, 24000)
    ref_env = frame_log_rms_envelope(crop_24k, 24000)

    cand_fp = audio_fingerprint(full, 48000)
    cand_env = frame_log_rms_envelope(full, 48000)

    corr = max_subsequence_corr(cand_env, ref_env)
    assert corr >= 0.95

    voice_refs = [
        {
            "name": "pokka-v5-voices/uk_ref.wav",
            "lang": "uk",
            "dur": ref_fp["duration_s"],
            "vec": np.asarray(ref_fp["env_vec"], dtype=np.float32),
            "env": ref_env,
        }
    ]
    matched, name, score = match_voice_preset_audio(cand_fp, cand_env, "uk", voice_refs)
    assert matched is True
    assert name == "pokka-v5-voices/uk_ref.wav"
    assert score >= 0.92

    # Unrelated signal with genuinely different temporal rhythm must NOT match
    rng = np.random.default_rng(42)
    t_other = np.arange(int(8.0 * 48000), dtype=np.float32) / 48000.0
    burst_env = np.repeat(rng.uniform(0.02, 1.0, size=80), 4800).astype(np.float32)
    other = 0.25 * burst_env * np.sin(2.0 * math.pi * 310.0 * t_other)
    other_fp = audio_fingerprint(other, 48000)
    other_env = frame_log_rms_envelope(other, 48000)
    matched2, _, _ = match_voice_preset_audio(other_fp, other_env, "uk", voice_refs)
    assert matched2 is False


def test_deduplicate_kept_records_modes():
    v1 = np.zeros(64, dtype=np.float32)
    v1[0] = 1.0
    v2 = np.zeros(64, dtype=np.float32)
    v2[1] = 1.0
    v3 = np.zeros(64, dtype=np.float32)
    v3[2] = 1.0

    recs = [
        {
            "clip_id": "a",
            "speaker_id": "spk1",
            "norm_sha256": sha256_hex("hello"),
            "duration_bucket_50ms": 40,
            "fp_hash": "0000000000000001",
            "env_vec": v1.tolist(),
        },
        {
            "clip_id": "a_adup",
            "speaker_id": "spk1",
            "norm_sha256": sha256_hex("different text same audio"),
            "duration_bucket_50ms": 40,
            "fp_hash": "0000000000000001",
            "env_vec": v1.tolist(),
        },
        {
            "clip_id": "b",
            "speaker_id": "spk2",
            "norm_sha256": sha256_hex("hello"),  # same text, different speaker
            "duration_bucket_50ms": 42,
            "fp_hash": "0000000000000002",
            "env_vec": v2.tolist(),
        },
        {
            "clip_id": "c",
            "speaker_id": "spk2",
            "norm_sha256": sha256_hex("world"),
            "duration_bucket_50ms": 42,
            "fp_hash": "0000000000000002",  # exact audio near-dup of b!
            "env_vec": v2.tolist(),
        },
        {
            "clip_id": "d",
            "speaker_id": "spk3",
            "norm_sha256": sha256_hex("blocked"),
            "duration_bucket_50ms": 50,
            "fp_hash": "0000000000000003",
            "env_vec": v3.tolist(),
        },
    ]

    # Single-speaker mode deduplicates repeated prompt 'b', audio dup 'a_adup', and cross-blocklist 'd'
    kept_ss, rej_ss = deduplicate_kept_records(
        recs,
        dedup_mode="single_speaker",
        cross_norm_blocklist={sha256_hex("blocked")},
    )
    assert [r["clip_id"] for r in kept_ss] == ["a", "c"]
    assert rej_ss["within_dataset_text_dup"] == 1
    assert rej_ss["within_dataset_audio_dup"] == 1
    assert rej_ss["cross_dataset_prompt_dup"] == 1

    # Multi-speaker mode keeps 'a' and 'b' (different speakers), drops audio dups 'a_adup' & 'c', and cross-blocklist 'd'
    kept_ms, rej_ms = deduplicate_kept_records(
        recs,
        dedup_mode="multi_speaker_per_spk",
        cross_norm_blocklist={sha256_hex("blocked")},
    )
    assert [r["clip_id"] for r in kept_ms] == ["a", "b"]
    assert rej_ms["within_dataset_audio_dup"] == 2
    assert rej_ms["cross_dataset_prompt_dup"] == 1


def test_fleurs_datasets_are_strictly_target_only_and_train_only():
    for k, spec in DATASETS.items():
        if spec.kind == "fleurs_r":
            assert spec.target_only is True
            assert all("train" in p for p in spec.include)
            assert all("dev" not in p and "test" not in p for p in spec.include)
    assert {"p226", "p229", "p339", "p363", "p374"} == set(HELDOUT_VCTK_SPEAKERS)
    assert {"5105", "9017"} == set(HELDOUT_LIBRI_SPEAKERS)


def test_summarize_reports_matches_staged_rc_reports(tmp_path):
    rc_dir = Path(__file__).resolve().parents[1] / "outputs" / "dataset-ingest-v52" / "rc-reports"
    if not rc_dir.exists():
        pytest.skip("RC reports not present in checkout")
    out_csv = tmp_path / "manifest-summary.csv"
    rows = summarize_reports(rc_dir, out_csv)
    assert len(rows) == len(DATASETS)
    assert out_csv.exists()
    by_key = {r["dataset"]: r for r in rows}
    # Verify key invariants on real RC output
    assert by_key["fa_mana_tts"]["rej_voice_preset"] >= 1
    assert by_key["uk_opentts_tetiana"]["rej_voice_preset"] >= 1
    assert by_key["uk_opentts_tetiana"]["rej_cross_dataset"] > 0
    assert by_key["en_vctk"]["rej_voice_preset"] > 0
    assert by_key["en_libritts_r"]["rej_hifitts2_overlap"] > 0
    for k in ("th_fleurs_r", "ko_fleurs_r", "yue_fleurs_r", "ja_fleurs_r"):
        assert by_key[k]["target_only"] is True
        assert by_key[k]["kept_speakers"] == 0


def test_mimi_prefix_and_resample_helpers():
    from encode_mimi_v52 import make_voice_prefix, resample_to_24k_mono

    sig_48k = _tone(6.0, sr=48000)
    w24 = resample_to_24k_mono(sig_48k, 48000)
    assert abs(len(w24) - 6 * 24000) <= 4
    assert np.isfinite(w24).all()

    p = make_voice_prefix(w24, "test_clip_123")
    # 2.00s..4.96s -> 48000..119040 samples (25..62 frames at 12.5 Hz)
    assert 48000 <= len(p) <= 120000
    assert math.ceil(len(p) / 1920) <= 62
    # Deterministic
    assert np.array_equal(p, make_voice_prefix(w24, "test_clip_123"))


def test_globe_v2_earcheck_invariants():
    meta_p = Path(__file__).resolve().parents[1] / "outputs" / "dataset-ingest-v52" / "globe-v2-earcheck.json"
    html_p = Path(__file__).resolve().parents[1] / "outputs" / "dataset-ingest-v52" / "globe-v2-earcheck.html"
    if not meta_p.exists():
        pytest.skip("GLOBE_V2 earcheck not generated yet")
    meta = __import__("json").loads(meta_p.read_text())
    assert html_p.exists()
    assert meta["total_clips"] == 20
    assert meta["distinct_speakers"] == 20
    assert meta["by_variety"]["en-AU"]["count"] == 10
    assert meta["by_variety"]["en-GB"]["count"] == 6
    assert meta["by_variety"]["en-NZ"]["count"] == 4
    for c in meta["clips"]:
        assert c["duration_s"] >= 2.0
        assert Path(c["abs_wav"]).is_file()


def test_rc_mimi_and_v52_overlay_summary_invariants():
    rc_dir = Path(__file__).resolve().parents[1] / "outputs" / "dataset-ingest-v52" / "rc-reports"
    mimi_p = rc_dir / "mimi_encode_summary.json"
    v52_p = rc_dir / "v52_build_summary.json"
    if not (mimi_p.exists() and v52_p.exists()):
        pytest.skip("RC v5.2 overlay summaries not present")
    mimi = __import__("json").loads(mimi_p.read_text())
    v52 = __import__("json").loads(v52_p.read_text())

    assert mimi["codec_hash"] == "29335a056899c615a95664894c691222d4eb3b2c060009bacbaf0f676cb8ce2b"
    assert mimi["total_encoded_clips"] == 217505
    assert mimi["total_dropped_lt_min_dur"] == 8499
    assert len(mimi["datasets"]) == 10
    assert all(d["max_equiv_rel_l2"] <= 1e-6 for d in mimi["datasets"])

    assert v52["base_v5_clips"] == 14481527
    assert v52["v52_added_clips"] == 217505
    assert v52["total_clips"] == 14699032
    assert v52["num_shards"] == 110
    assert v52["smoke"]["fleurs_clips_verified_voice_key_zero"] == 8572
    assert v52["smoke"]["fleurs_paired_refs_in_50_batches"] == 0
    assert v52["smoke"]["exclusions"]["tier1_aligned_rows"] == 1213
    assert v52["smoke"]["exclusions"]["anneal_aligned_rows"] == 5596
    assert v52["smoke"]["exclusions"]["reference_masks_aligned_rows"] == 6344


def test_globe_v2_accent_bucketing_and_dual_agreement():
    from prep_globe_v2 import apply_dual_agreement_accent, classify_globe_accent_bucket

    # Pure canonical buckets
    assert classify_globe_accent_bucket("Australian English") == ("au", "en-AU")
    assert classify_globe_accent_bucket("England English") == ("gb", "en-GB")
    assert classify_globe_accent_bucket("Scottish English") == ("gb", "en-GB")
    assert classify_globe_accent_bucket("Welsh English") == ("gb", "en-GB")
    assert classify_globe_accent_bucket("British accent") == ("gb", "en-GB")
    # Irish English & New Zealand English: kept in training as generic EN (dual_meta=None)
    assert classify_globe_accent_bucket("Irish English") == ("gb", None)
    assert classify_globe_accent_bucket("New Zealand English") == ("nz", None)
    assert classify_globe_accent_bucket("Kiwi") == ("nz", None)
    # US / CA
    assert classify_globe_accent_bucket("United States English") == ("us", "en-US")
    assert classify_globe_accent_bucket("Canadian English") == ("us", "en-US")
    assert classify_globe_accent_bucket("Ontario,Canadian English") == ("us", "en-US")
    # Mixed-country / non-native / ESL strictly excluded
    assert classify_globe_accent_bucket("Australian English,England English,Japanese") == (None, None)
    assert classify_globe_accent_bucket("England English with a touch of Canadian") == (None, None)
    assert classify_globe_accent_bucket("German English,Non native speaker") == (None, None)
    assert classify_globe_accent_bucket("India and South Asia (India, Pakistan, Sri Lanka)") == (None, None)
    assert classify_globe_accent_bucket("Hong Kong English") == (None, None)

    # Strict dual-agreement gate (neutralizes en-AU-02-style mismatches!)
    assert apply_dual_agreement_accent("en-AU", "en-AU") == "en-AU"
    assert apply_dual_agreement_accent("en-AU", "en-US") == ""  # en-AU-02 neutralized!
    assert apply_dual_agreement_accent("en-AU", None) == ""
    assert apply_dual_agreement_accent("en-GB", "en-GB") == "en-GB"
    assert apply_dual_agreement_accent("en-GB", "en-US") == ""
    assert apply_dual_agreement_accent("en-US", "en-US") == "en-US"
    assert apply_dual_agreement_accent(None, "en-AU") == ""  # NZ stays generic EN!
    assert apply_dual_agreement_accent(None, "en-GB") == ""  # Irish stays generic EN!


def test_globe_v2_round_robin_selection_and_caps():
    from encode_globe_v2 import select_globe_v2_slice

    rows = []
    # 2 US speakers: spk_A has 60 clips (all UTMOS 4.1), spk_B has 5 clips (UTMOS 3.85)
    # Plus 1 AU clip below 3.50 (dropped), 1 AU clip at 3.55 (kept), 1 NZ clip at 3.65 (kept)
    for i in range(60):
        vec = np.zeros(64, dtype=np.float32)
        vec[i % 64] = 1.0
        rows.append(
            {
                "clip_id": f"us_a_{i:03d}",
                "source_file": "train-00000.parquet",
                "row_idx": i,
                "speaker_id": "globev2_A",
                "bucket": "us",
                "duration": 4.0,
                "utmos22": 4.10 - i * 0.001,
                "duration_bucket_50ms": 80,
                "fp_hash": f"{i:016x}",
                "env_vec": vec.tolist(),
            }
        )
    for i in range(5):
        vec = np.zeros(64, dtype=np.float32)
        vec[(i + 10) % 64] = 1.0
        rows.append(
            {
                "clip_id": f"us_b_{i:03d}",
                "source_file": "train-00000.parquet",
                "row_idx": 100 + i,
                "speaker_id": "globev2_B",
                "bucket": "us",
                "duration": 4.0,
                "utmos22": 3.85,
                "duration_bucket_50ms": 80,
                "fp_hash": f"{100+i:016x}",
                "env_vec": vec.tolist(),
            }
        )
    rows.append(
        {
            "clip_id": "au_low",
            "source_file": "train-00000.parquet",
            "row_idx": 200,
            "speaker_id": "globev2_AU1",
            "bucket": "au",
            "duration": 3.0,
            "utmos22": 3.45,
            "duration_bucket_50ms": 60,
            "fp_hash": "aaaaaaaaaaaaaaaa",
            "env_vec": np.eye(1, 64, 0, dtype=np.float32)[0].tolist(),
        }
    )
    rows.append(
        {
            "clip_id": "au_ok",
            "source_file": "train-00000.parquet",
            "row_idx": 201,
            "speaker_id": "globev2_AU1",
            "bucket": "au",
            "duration": 3.0,
            "utmos22": 3.55,
            "duration_bucket_50ms": 60,
            "fp_hash": "bbbbbbbbbbbbbbbb",
            "env_vec": np.eye(1, 64, 1, dtype=np.float32)[0].tolist(),
        }
    )
    rows.append(
        {
            "clip_id": "nz_ok",
            "source_file": "train-00000.parquet",
            "row_idx": 202,
            "speaker_id": "globev2_NZ1",
            "bucket": "nz",
            "duration": 3.0,
            "utmos22": 3.65,
            "duration_bucket_50ms": 60,
            "fp_hash": "cccccccccccccccc",
            "env_vec": np.eye(1, 64, 2, dtype=np.float32)[0].tolist(),
        }
    )

    # Cap US volume to 0.0112 hours (~40.3s -> 10 clips of 4s each): round-robin MUST take 5 from A + 5 from B!
    sel, info = select_globe_v2_slice(
        rows,
        max_hours_by_bucket={"au": None, "nz": None, "gb": 40.0, "us": 40.5 / 3600.0},
    )
    ids = {r["clip_id"] for r in sel}
    assert "au_low" not in ids
    assert "au_ok" in ids and "nz_ok" in ids
    us_sel = [r for r in sel if r["bucket"] == "us"]
    assert len(us_sel) == 10
    assert sum(1 for r in us_sel if r["speaker_id"] == "globev2_A") == 5
    assert sum(1 for r in us_sel if r["speaker_id"] == "globev2_B") == 5
    assert info["rejects"]["per_spk_clip_cap_us"] == 10  # 60 - 50 capped per speaker!


def test_rc_globe_v2_overlay_summary_invariants():
    rc_dir = Path(__file__).resolve().parents[1] / "outputs" / "dataset-ingest-v52" / "rc-reports"
    rec_p = rc_dir / "receipt-en_globe_v2.json"
    v52g_p = rc_dir / "v52_globe_build_summary.json"
    if not (rec_p.exists() and v52g_p.exists()):
        pytest.skip("RC GLOBE_V2 overlay summaries not present")
    rec = __import__("json").loads(rec_p.read_text())
    v52g = __import__("json").loads(v52g_p.read_text())

    assert rec["codec_hash"] == "29335a056899c615a95664894c691222d4eb3b2c060009bacbaf0f676cb8ce2b"
    assert rec["encoded_clips"] == 78582
    assert rec["max_equiv_rel_l2"] <= 1e-6

    assert v52g["base_v5_clips"] == 14481527
    assert v52g["v52_non_globe_clips"] == 217505
    assert v52g["globe_v2_added_clips"] == 78582
    assert v52g["total_clips"] == 14777614
    assert v52g["num_shards"] == 112
    assert v52g["en_accent_report"]["disagreements_neutralized_speakers"] == 968
    assert v52g["smoke"]["fleurs_paired_refs_in_50_batches"] == 0
    assert v52g["smoke"]["exclusions"]["tier1_aligned_rows"] == 1213
    assert v52g["smoke"]["exclusions"]["anneal_aligned_rows"] == 5596
    assert v52g["smoke"]["exclusions"]["reference_masks_aligned_rows"] == 6344
    assert v52g["smoke"]["exclusions"]["train_row_idx_aligned"] == 14169488
    assert v52g["smoke"]["exclusions"]["target_trim_aligned"] == 797167



