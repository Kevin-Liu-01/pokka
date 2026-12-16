"""Shared normalization, audio fingerprinting, and dataset registry for Pokka v5.2 ingestion."""

from __future__ import annotations

import hashlib
import math
import re
import unicodedata
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import numpy as np
from scipy.signal import resample_poly

# Pin revisions and inventories matching outputs/data-audit-v52/download-plan.csv
# and outputs/data-audit-v52/cards/google__fleurs-r.json
FLEURS_R_REV = "c621c0b7b569dcebcd50273a187a35d1a1fc895f"

# Held-out multi-speaker voice preset speaker IDs (docs/voice-attribution.md)
HELDOUT_VCTK_SPEAKERS = frozenset({"p226", "p229", "p339", "p363", "p374"})
HELDOUT_LIBRI_SPEAKERS = frozenset({"5105", "9017"})

# Arabic diacritics + tatweel; Persian/Arabic variant unification
_AR_DIACRITICS_RE = re.compile(r"[\u0610-\u061a\u064b-\u065f\u0670\u06d6-\u06ed\u0640]")
_UK_STRESS_RE = re.compile(r"[\u0301\u0300+]")


@dataclass(frozen=True)
class DatasetSpec:
    key: str
    lang: str
    repo_id: str
    revision: str
    license: str
    attribution: str
    include: tuple[str, ...]
    expected_files: int | None
    expected_bytes: int | None
    kind: str  # "mc_pl", "mana_fa", "opentts_uk", "fleurs_r", "vctk_en", "libritts_r_en"
    locale: str = ""
    target_only: bool = False
    extra_blocklist_patterns: tuple[str, ...] = ()


DATASETS: dict[str, DatasetSpec] = {
    "pl_mc_speech": DatasetSpec(
        key="pl_mc_speech",
        lang="pl",
        repo_id="czyzi0/the-mc-speech-dataset",
        revision="f963f8199cf8d4b4a0e828adc4d112f7b6bde04b",
        license="CC0-1.0",
        attribution=(
            "Mateusz Czyżnikiewicz (2022), The MC Speech Dataset, Warsaw University of Technology "
            "(https://huggingface.co/datasets/czyzi0/the-mc-speech-dataset), CC0-1.0."
        ),
        include=("data/train-*.parquet",),
        expected_files=14,
        expected_bytes=6174661195,
        kind="mc_pl",
    ),
    "fa_mana_tts": DatasetSpec(
        key="fa_mana_tts",
        lang="fa",
        repo_id="MahtaFetrat/Mana-TTS",
        revision="698f7f7bfe7a8fc665e9c4c0ca9eea7e0d49f64f",
        license="CC0-1.0",
        attribution=(
            "Mahta Fetrat Qharabagh, Zahra Dehghanian, Hamid R. Rabiee (NAACL 2025), "
            "ManaTTS Persian Speech Dataset / Nasl-e-Mana Magazine "
            "(https://huggingface.co/datasets/MahtaFetrat/Mana-TTS), CC0-1.0."
        ),
        include=("dataset/dataset_part_*.parquet",),
        expected_files=77,
        expected_bytes=35902274752,
        kind="mana_fa",
    ),
    "uk_opentts_oleksa": DatasetSpec(
        key="uk_opentts_oleksa",
        lang="uk",
        repo_id="speech-uk/opentts-oleksa",
        revision="c26414f995033c3ebc28d91963b7ae0ce0d129db",
        license="Apache-2.0",
        attribution=(
            "Yehor Smoliakov (2025), OpenTTS Ukrainian — Oleksa "
            "(https://huggingface.co/datasets/speech-uk/opentts-oleksa), Apache-2.0."
        ),
        include=("data/train-*.parquet",),
        expected_files=1,
        expected_bytes=363198138,
        kind="opentts_uk",
    ),
    "uk_opentts_tetiana": DatasetSpec(
        key="uk_opentts_tetiana",
        lang="uk",
        repo_id="speech-uk/opentts-tetiana",
        revision="f9d181e584158eb71560d432b6c2a3a5314c7aa4",
        license="Apache-2.0",
        attribution=(
            "Yehor Smoliakov (2025), OpenTTS Ukrainian — Tetiana "
            "(https://huggingface.co/datasets/speech-uk/opentts-tetiana), Apache-2.0."
        ),
        include=("data/train-*.parquet",),
        expected_files=1,
        expected_bytes=156198864,
        kind="opentts_uk",
    ),
    "th_fleurs_r": DatasetSpec(
        key="th_fleurs_r",
        lang="th",
        repo_id="google/fleurs-r",
        revision=FLEURS_R_REV,
        license="CC-BY-4.0",
        attribution=(
            "Yuma Koizumi et al., FLEURS-R: A Restored Multilingual Speech Corpus for Generation Tasks, "
            "Google (https://huggingface.co/datasets/google/fleurs-r), CC-BY-4.0. "
            "Changes: train split only, filtered and deduplicated; target-only (no speaker grouping)."
        ),
        include=("data/th_th/train.tsv", "data/th_th/audio/train.tar.gz"),
        expected_files=2,
        expected_bytes=None,
        kind="fleurs_r",
        locale="th_th",
        target_only=True,
        extra_blocklist_patterns=("data/th_th/dev.tsv", "data/th_th/test.tsv"),
    ),
    "ko_fleurs_r": DatasetSpec(
        key="ko_fleurs_r",
        lang="ko",
        repo_id="google/fleurs-r",
        revision=FLEURS_R_REV,
        license="CC-BY-4.0",
        attribution=(
            "Yuma Koizumi et al., FLEURS-R: A Restored Multilingual Speech Corpus for Generation Tasks, "
            "Google (https://huggingface.co/datasets/google/fleurs-r), CC-BY-4.0. "
            "Changes: train split only, filtered and deduplicated; target-only (no speaker grouping)."
        ),
        include=("data/ko_kr/train.tsv", "data/ko_kr/audio/train.tar.gz"),
        expected_files=2,
        expected_bytes=None,
        kind="fleurs_r",
        locale="ko_kr",
        target_only=True,
        extra_blocklist_patterns=("data/ko_kr/dev.tsv", "data/ko_kr/test.tsv"),
    ),
    "yue_fleurs_r": DatasetSpec(
        key="yue_fleurs_r",
        lang="yue",
        repo_id="google/fleurs-r",
        revision=FLEURS_R_REV,
        license="CC-BY-4.0",
        attribution=(
            "Yuma Koizumi et al., FLEURS-R: A Restored Multilingual Speech Corpus for Generation Tasks, "
            "Google (https://huggingface.co/datasets/google/fleurs-r), CC-BY-4.0. "
            "Changes: train split only, filtered and deduplicated; target-only (no speaker grouping)."
        ),
        include=("data/yue_hant_hk/train.tsv", "data/yue_hant_hk/audio/train.tar.gz"),
        expected_files=2,
        expected_bytes=None,
        kind="fleurs_r",
        locale="yue_hant_hk",
        target_only=True,
        extra_blocklist_patterns=(
            "data/yue_hant_hk/dev.tsv",
            "data/yue_hant_hk/test.tsv",
        ),
    ),
    "ja_fleurs_r": DatasetSpec(
        key="ja_fleurs_r",
        lang="ja",
        repo_id="google/fleurs-r",
        revision=FLEURS_R_REV,
        license="CC-BY-4.0",
        attribution=(
            "Yuma Koizumi et al., FLEURS-R: A Restored Multilingual Speech Corpus for Generation Tasks, "
            "Google (https://huggingface.co/datasets/google/fleurs-r), CC-BY-4.0. "
            "Changes: train split only, filtered and deduplicated; target-only (no speaker grouping)."
        ),
        include=("data/ja_jp/train.tsv", "data/ja_jp/audio/train.tar.gz"),
        expected_files=2,
        expected_bytes=None,
        kind="fleurs_r",
        locale="ja_jp",
        target_only=True,
        extra_blocklist_patterns=("data/ja_jp/dev.tsv", "data/ja_jp/test.tsv"),
    ),
    "en_vctk": DatasetSpec(
        key="en_vctk",
        lang="en",
        repo_id="thelarryproject/vctk",
        revision="0492fa00cf72afb16e753e95d0ec3439eebb07a6",
        license="CC-BY-4.0",
        attribution=(
            "Christophe Veaux, Junichi Yamagishi, Kirsten MacDonald (2019), "
            "CSTR VCTK Corpus v0.92, University of Edinburgh "
            "(https://datashare.ed.ac.uk/handle/10283/3443), redistributed via "
            "thelarryproject/vctk, CC-BY-4.0. Changes: single-mic2 selection, quality/CTC "
            "filtering, deduplication, and held-out voice preset speaker exclusion."
        ),
        include=("train/*.parquet",),
        expected_files=22,
        expected_bytes=11715592826,
        kind="vctk_en",
    ),
    "en_libritts_r": DatasetSpec(
        key="en_libritts_r",
        lang="en",
        repo_id="mythicinfinity/libritts_r",
        revision="0d1718db351207d5a493135a62d5ed8cc4733830",
        license="CC-BY-4.0",
        attribution=(
            "Yuma Koizumi et al. (2023), LibriTTS-R: A Restored Multi-Speaker Text-to-Speech Corpus "
            "(https://www.openslr.org/141/), derived from LibriTTS (Zen et al., 2019), via "
            "mythicinfinity/libritts_r, CC-BY-4.0. Changes: train.clean.100 & train.clean.360 only, "
            "deduplicated against HiFiTTS2 readers/books/prompts and held-out presets."
        ),
        include=(
            "data/train.clean.100/*.parquet",
            "data/train.clean.360/*.parquet",
        ),
        expected_files=80,
        expected_bytes=42078657498,
        kind="libritts_r_en",
    ),
}


def normalize_text(text: str, *, lang: str | None = None) -> str:
    """Canonical NFKC lowercase alphanumeric normalization matching audit_v52/overlap.py,
    extended with script-safe stress/diacritic folding for Ukrainian and Persian/Arabic."""
    if not text:
        return ""
    s = unicodedata.normalize("NFKC", text).lower()
    # Fold Ukrainian/Russian stress markers before stripping non-alnum
    if lang in ("uk", "ru") or "\u0301" in s or "+" in s:
        s = _UK_STRESS_RE.sub("", s)
    # Fold Persian/Arabic character variants & harakat & ZWNJ
    if lang in ("fa", "ar", "ur") or any("\u0600" <= c <= "\u06ff" for c in s):
        s = _AR_DIACRITICS_RE.sub("", s)
        s = (
            s.replace("\u064a", "\u06cc")  # Arabic Yeh -> Persian Yeh
            .replace("\u0643", "\u06a9")  # Arabic Kaf -> Persian Kaf
            .replace("\u0629", "\u0647")  # Teh Marbuta -> Heh
            .replace("\u0622", "\u0627")  # Alef Madda -> Alef
            .replace("\u0623", "\u0627")  # Alef Hamza Above -> Alef
            .replace("\u0625", "\u0627")  # Alef Hamza Below -> Alef
            .replace("\u200c", "")  # ZWNJ
        )
    return "".join(c for c in s if c.isalnum())


def exact_text_key(text: str) -> str:
    """Exact NFKC whitespace-collapsed lowercase key."""
    if not text:
        return ""
    return " ".join(unicodedata.normalize("NFKC", text).lower().split())


def sha256_u64(text: str) -> np.uint64:
    """First 8 bytes of SHA-256 as unsigned 64-bit integer (fast sorted-array lookup)."""
    digest = hashlib.sha256(text.encode("utf-8")).digest()
    return np.uint64(int.from_bytes(digest[:8], "big"))


def sha256_hex(text: str) -> str:
    return hashlib.sha256(text.encode("utf-8")).hexdigest()


def text_hashes(text: str, *, lang: str | None = None) -> tuple[str, str]:
    """Return (exact_sha256_hex, normalized_sha256_hex). Empty string -> ''."""
    ek = exact_text_key(text)
    nk = normalize_text(text, lang=lang)
    return (sha256_hex(ek) if ek else "", sha256_hex(nk) if nk else "")


def parse_hifitts2_origin(origin: str) -> tuple[str, str, str]:
    """Parse HiFiTTS2 catalog origin into (reader_id, book_id, chapter_stem).

    Example:
      'v1:en:hifitts2:1324/1691/1324_1691_city_of_god_ds_librivox-cityofgod_12b_augustine_0.flac'
      -> ('1324', '1691', '1324_1691_city_of_god_ds_librivox-cityofgod_12b_augustine')
    """
    payload = origin.split(":", 3)[-1]
    parts = payload.split("/")
    if len(parts) >= 3:
        reader_id = parts[0].strip()
        book_id = parts[1].strip()
        fname = parts[-1]
        stem = fname.rsplit(".", 1)[0]
        chapter_stem = stem.rsplit("_", 1)[0] if "_" in stem else stem
        return reader_id, book_id, chapter_stem
    return "", "", ""


def audio_fingerprint(
    samples: np.ndarray, sr: int, *, target_sr: int = 8000, n_bins: int = 32
) -> dict[str, Any]:
    """Compute a compact, resampling-invariant acoustic fingerprint + quality stats.

    Returns:
      - duration_s: float
      - duration_bucket_50ms: int
      - rms: float
      - peak: float
      - clip_ratio: float (fraction of |x| >= 0.999)
      - low_freq_ratio: float (energy <80 Hz / total energy, for VCTK mic1 rumble check)
      - env_vec: list[float] of length 2*n_bins (L2-normalized low/high-band temporal envelope)
      - fp_hash: 16-char hex sign-hash of env_vec (for exact/near-duplicate bucketing)
    """
    x = np.asarray(samples, dtype=np.float32)
    if x.ndim == 2:
        x = x.mean(axis=1)
    n = len(x)
    if n == 0 or sr <= 0 or not np.isfinite(x).all():
        return {
            "duration_s": 0.0,
            "duration_bucket_50ms": 0,
            "rms": 0.0,
            "peak": 0.0,
            "clip_ratio": 0.0,
            "low_freq_ratio": 0.0,
            "env_vec": [0.0] * (2 * n_bins),
            "fp_hash": "0" * 16,
            "valid": False,
        }

    dur = float(n) / float(sr)
    rms = float(np.sqrt(np.mean(x * x)))
    peak = float(np.max(np.abs(x)))
    clip_ratio = float(np.mean(np.abs(x) >= 0.999))

    # Resample to 8 kHz for invariant envelope & low-frequency rumble estimate
    if sr != target_sr:
        g = math.gcd(sr, target_sr)
        # Limit resampling to first 30s for speed
        x8 = resample_poly(x[: sr * 30], target_sr // g, sr // g).astype(np.float32)
    else:
        x8 = x[: target_sr * 30]

    # Trim leading/trailing near-silence (below -35 dB of peak) before envelope binning
    # so slightly different trimming between VCTK/ManaTTS/LibriTTS-R still matches!
    p8 = float(np.max(np.abs(x8))) if len(x8) else 0.0
    if p8 > 1e-6:
        # 20ms frame RMS
        hop = 160
        nf = len(x8) // hop
        if nf > 0:
            frm = np.sqrt(np.mean(x8[: nf * hop].reshape(nf, hop) ** 2, axis=1))
            active = np.flatnonzero(frm >= p8 * 0.02)
            if len(active) >= 2:
                x_trim = x8[active[0] * hop : (active[-1] + 1) * hop]
            else:
                x_trim = x8
        else:
            x_trim = x8
    else:
        x_trim = x8

    # Low-frequency rumble ratio (<80 Hz / total power) via real FFT on x8
    nfft = min(len(x8), 16384)
    if nfft >= 256:
        spec = np.abs(np.fft.rfft(x8[:nfft] * np.hanning(nfft))) ** 2
        freqs = np.fft.rfftfreq(nfft, d=1.0 / target_sr)
        tot_p = float(spec[1:].sum()) + 1e-12
        low_p = float(spec[(freqs > 0) & (freqs < 80.0)].sum())
        low_freq_ratio = low_p / tot_p
    else:
        low_freq_ratio = 0.0

    # 2-band (low <=1 kHz, high >1 kHz) temporal envelope in n_bins bins
    # Fast simple 1st-order difference approximates high-pass (>1 kHz) and moving avg low-pass
    if len(x_trim) >= n_bins * 4:
        x_hi = np.diff(x_trim, prepend=x_trim[0])
        x_lo = x_trim - 0.5 * x_hi
        edges = np.linspace(0, len(x_trim), n_bins + 1, dtype=np.int64)
        lo_env = np.array(
            [
                math.sqrt(float(np.mean(x_lo[edges[i] : edges[i + 1]] ** 2)) + 1e-12)
                for i in range(n_bins)
            ],
            dtype=np.float32,
        )
        hi_env = np.array(
            [
                math.sqrt(float(np.mean(x_hi[edges[i] : edges[i + 1]] ** 2)) + 1e-12)
                for i in range(n_bins)
            ],
            dtype=np.float32,
        )
        vec = np.concatenate([np.log1p(lo_env * 20.0), np.log1p(hi_env * 20.0)])
        vec = vec - vec.mean()
        norm = float(np.linalg.norm(vec))
        if norm > 1e-8:
            vec = vec / norm
    else:
        vec = np.zeros(2 * n_bins, dtype=np.float32)

    # 64-bit sign hash of vec
    bits = 0
    for i, v in enumerate(vec[:64]):
        if v >= 0:
            bits |= 1 << i
    fp_hash = f"{bits:016x}"

    return {
        "duration_s": dur,
        "duration_bucket_50ms": int(round(dur * 20.0)),
        "rms": rms,
        "peak": peak,
        "clip_ratio": clip_ratio,
        "low_freq_ratio": low_freq_ratio,
        "env_vec": vec.tolist(),
        "fp_hash": fp_hash,
        "valid": True,
    }


def frame_log_rms_envelope(
    samples: np.ndarray, sr: int, *, hop_ms: int = 20
) -> np.ndarray:
    """Compute a 50 Hz (20 ms hop) log-RMS amplitude envelope for subsequence matching."""
    x = np.asarray(samples, dtype=np.float32)
    if x.ndim == 2:
        x = x.mean(axis=1)
    hop = max(1, int(round(sr * hop_ms / 1000.0)))
    nf = len(x) // hop
    if nf <= 0:
        return np.empty(0, dtype=np.float32)
    frames = x[: nf * hop].reshape(nf, hop)
    rms = np.sqrt(np.mean(frames * frames, axis=1) + 1e-12)
    return np.log1p(rms * 50.0).astype(np.float32)


def max_subsequence_corr(
    clip_env: np.ndarray,
    ref_env: np.ndarray,
    *,
    win_frames: int = 75,
    stride_frames: int = 25,
) -> float:
    """Return max normalized Pearson correlation between any active window of `ref_env`
    and any aligned sub-window of `clip_env` (and vice-versa if clip is shorter than ref).

    Catches full matches, prefix/interior crops, AND stitched multi-clip voice presets.
    """
    if len(clip_env) < 30 or len(ref_env) < 30:
        return 0.0
    w = min(win_frames, len(clip_env), len(ref_env))
    if w < 30:
        return 0.0
    best = 0.0

    def _scan(needle: np.ndarray, haystack: np.ndarray) -> float:
        m = len(needle)
        if len(haystack) < m:
            return 0.0
        n_std = float(np.std(needle))
        if n_std < 1e-4:
            return 0.0
        n_zero = (needle - float(np.mean(needle))) / (n_std * math.sqrt(m))
        # Sliding window via stride_tricks
        from numpy.lib.stride_tricks import sliding_window_view

        wins = sliding_window_view(haystack, m)
        w_mean = wins.mean(axis=1, keepdims=True)
        w_centered = wins - w_mean
        w_norm = np.sqrt(np.sum(w_centered * w_centered, axis=1))
        valid = w_norm > 1e-4
        if not np.any(valid):
            return 0.0
        dots = w_centered[valid] @ n_zero
        corrs = dots / w_norm[valid]
        return float(np.max(corrs))

    # Slice ref_env into overlapping windows and scan clip_env
    if len(clip_env) >= w:
        starts = list(range(0, max(1, len(ref_env) - w + 1), stride_frames))
        if len(ref_env) - w > starts[-1]:
            starts.append(len(ref_env) - w)
        for s in starts:
            c = _scan(ref_env[s : s + w], clip_env)
            if c > best:
                best = c
    # Also handle short clip stitched inside a longer ref_env
    if len(clip_env) < len(ref_env):
        # Trim silence edges of clip_env slightly
        c = _scan(clip_env[:w], ref_env)
        if c > best:
            best = c
    return best


def write_attribution_notice(dest_dir: Path, spec: DatasetSpec) -> Path:
    """Write a canonical LICENSE_AND_ATTRIBUTION.md alongside a staged dataset."""
    notice_path = dest_dir / "LICENSE_AND_ATTRIBUTION.md"
    existing_notices = sorted(
        p.relative_to(dest_dir).as_posix()
        for p in dest_dir.rglob("*")
        if p.is_file()
        and p.name.upper().startswith(("LICENSE", "NOTICE", "README", "PROVENANCE"))
        and p != notice_path
    )
    lines = [
        f"# License & Attribution Notice — `{spec.key}`",
        "",
        f"- **Repository:** `{spec.repo_id}`",
        f"- **Pinned Revision:** `{spec.revision}`",
        f"- **License:** `{spec.license}`",
        f"- **Language:** `{spec.lang}`" + (f" (`{spec.locale}`)" if spec.locale else ""),
        f"- **Target-only:** `{spec.target_only}`",
        f"- **Attribution:** {spec.attribution}",
        "",
        "## Retained Upstream Notice/License Files",
    ]
    if existing_notices:
        for rel in existing_notices:
            lines.append(f"- `{rel}`")
    else:
        lines.append("- *(None bundled in upstream repository root; see README/card metadata)*")
    notice_path.write_text("\n".join(lines) + "\n", encoding="utf-8")
    return notice_path
