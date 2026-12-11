"""Build read-only V5_ROOT token & variety overlay reusing V4_ROOT Mimi latent shards.

NEVER writes to or mutates V4_ROOT. Reads V4_ROOT/{catalog.sqlite,catalog.json,index.npz}
strictly read-only and emits a self-contained token overlay in V5_ROOT:
  - v5_tokens.safetensors          (primary v5 tokens for all ~14.48M clips)
  - v5_en_raw_tokens.safetensors   (EN raw BPE + per-word dropout spans)
  - v5_fr_raw_tokens.safetensors   (FR raw BPE + per-word dropout spans)
  - v5_ru_unstressed_tokens.safetensors (RU unstressed BPE + per-word dropout spans)
  - ar_stripped_tokens.safetensors (stripped BPE for vocalized AR-MSA / vocalized AR)
  - ar_vocalized.jsonl             (vocalized AR texts for optional partial strip)
  - index.npz                      (v4 arrays + updated token_idx/length/variety/spans)
  - catalog.json                   (reuses V4_ROOT shards + pins v5 tokenizer & assets)
  - CATALOG_COMPLETE
"""

from __future__ import annotations

import argparse
import fcntl
import hashlib
import json
import multiprocessing
import os
import sqlite3
import tempfile
import time
from array import array
from collections import Counter, deque
from concurrent.futures import ProcessPoolExecutor
from contextlib import ExitStack
from itertools import groupby
from pathlib import Path

import numpy as np
from safetensors.numpy import save_file

from pokka.constants import (
    LANGUAGES,
    V4_ROOT,
    V5_ASSETS_DIR,
    V5_FRONTEND_PIN_PATH,
    V5_ROOT,
    V5_TOKENIZER_PATH,
    V5_VOCAB_SIZE,
    VARIETIES,
    VARIETY_TO_IDX,
)
from pokka.data.shards import MAX_BUCKETS_COST, atomic_json
from pokka.frontend import PokkaV5Frontend, has_arabic_diacritics, strip_arabic_diacritics


_FE: PokkaV5Frontend | None = None


def _init_cpu_worker(tokenizer: Path, pin: Path, assets: Path, force_cpu: bool) -> None:
    if force_cpu:
        os.environ["POKKA_G2PW_DEVICE"] = "cpu"
        os.environ["CUDA_VISIBLE_DEVICES"] = ""
    global _FE
    _FE = PokkaV5Frontend(
        tokenizer_path=tokenizer,
        pin_path=pin,
        assets_dir=assets,
        verify_pin=True,
        g2p_backend="pypinyin_phrase",
    )


def _init_zh_worker(tokenizer: Path, pin: Path, assets: Path, gpu_id: str) -> None:
    os.environ["CUDA_VISIBLE_DEVICES"] = str(gpu_id)
    os.environ["POKKA_G2PW_DEVICE"] = "cuda"
    global _FE
    _FE = PokkaV5Frontend(
        tokenizer_path=tokenizer,
        pin_path=pin,
        assets_dir=assets,
        verify_pin=True,
        g2p_backend="g2pw",
    )


def _encode_batch_worker(
    items: list[tuple[str, str, str]],
) -> tuple[
    list[list[int]],
    dict[int, tuple[list[int], list[tuple[int, int, bool]]]],
    dict[int, tuple[list[int], str]],
]:
    """Encode a batch of `(lang, variety_str, text)` into primary bodies + dropout sidecars.

    Returns:
      - bodies: primary token ID list (without lang/variety prefix) per item
      - spans_by_i: for en/fr/ru items, `{i: (raw_ids, [(phon_len, raw_len, droppable), ...])}`
      - ar_stripped_by_i: for vocalized ar items, `{i: (stripped_ids, vocalized_text)}`
    """
    fe = _FE
    assert fe is not None
    n = len(items)
    bodies: list[list[int]] = [[] for _ in range(n)]
    spans_by_i: dict[int, tuple[list[int], list[tuple[int, int, bool]]]] = {}
    ar_stripped_by_i: dict[int, tuple[list[int], str]] = {}

    # Group contiguous runs of non-span languages for fast batched BPE / g2pW.
    i = 0
    while i < n:
        lang, var, text = items[i]
        if lang in ("en", "fr", "ru"):
            use_var = var if var in fe.variety_token_ids else None
            phon, raw, spans = fe.encode_with_word_spans(lang, text, variety=use_var)
            bodies[i] = phon
            spans_by_i[i] = (raw, spans)
            i += 1
            continue

        # Collect contiguous run with same language
        j = i + 1
        while j < n and items[j][0] == lang:
            j += 1
        run_texts = [items[k][2] for k in range(i, j)]
        seqs = fe.encode_batch(lang, run_texts, batch_size=512)
        lang_id = fe.lang_token_ids[lang]
        for offset, seq in enumerate(seqs):
            idx_local = i + offset
            if not seq or seq[0] != lang_id:
                raise ValueError(f"Missing {lang} prefix")
            bodies[idx_local] = seq[1:]

        if lang == "ar":
            stripped_indices: list[int] = []
            stripped_texts: list[str] = []
            orig_texts: list[str] = []
            for k in range(i, j):
                t = items[k][2]
                if has_arabic_diacritics(t):
                    stripped_indices.append(k)
                    stripped_texts.append(strip_arabic_diacritics(t))
                    orig_texts.append(t)
            if stripped_texts:
                s_seqs = fe.encode_batch("ar", stripped_texts, batch_size=512)
                for k, s_seq, orig_t in zip(
                    stripped_indices, s_seqs, orig_texts, strict=True
                ):
                    ar_stripped_by_i[k] = (s_seq[1:], orig_t)
        i = j

    return bodies, spans_by_i, ar_stripped_by_i


def _sha256(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as f:
        for chunk in iter(lambda: f.read(8 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


class _SpanBuilder:
    """Compact builder for EN/FR/RU raw fallback tokens + aligned word-level spans."""

    def __init__(self) -> None:
        self.raw_tokens = array("i")
        self.raw_offsets = array("q", [0])
        self.phon_lens = array("H")
        self.raw_lens = array("H")
        self.droppable = array("B")
        self.span_offsets = array("q", [0])

    def append(
        self, raw_ids: list[int], spans: list[tuple[int, int, bool]]
    ) -> int:
        row_idx = len(self.raw_offsets) - 1
        self.raw_tokens.extend(raw_ids)
        self.raw_offsets.append(len(self.raw_tokens))
        for p_len, r_len, drop in spans:
            if p_len > 65535 or r_len > 65535:
                raise ValueError(f"Span length overflow: phon={p_len}, raw={r_len}")
            self.phon_lens.append(p_len)
            self.raw_lens.append(r_len)
            self.droppable.append(1 if drop else 0)
        self.span_offsets.append(len(self.phon_lens))
        return row_idx

    def save(self, path: Path) -> str:
        save_file(
            {
                "tokens": np.asarray(self.raw_tokens, dtype=np.int32),
                "offsets": np.asarray(self.raw_offsets, dtype=np.int64),
                "phon_lens": np.asarray(self.phon_lens, dtype=np.uint16),
                "raw_lens": np.asarray(self.raw_lens, dtype=np.uint16),
                "droppable": np.asarray(self.droppable, dtype=np.uint8),
                "span_offsets": np.asarray(self.span_offsets, dtype=np.int64),
            },
            str(path),
        )
        return _sha256(path)


def build_overlay(args: argparse.Namespace, staging_root: Path) -> None:
    t0 = time.perf_counter()
    v4_root = args.v4_root.resolve()
    v4_catalog = json.loads((v4_root / "catalog.json").read_text())
    assert v4_catalog["languages"] == LANGUAGES

    # Load English speaker accent predictions & CATT ar-MSA vocalizations (optional if omitted).
    en_preds: dict[str, dict] = {}
    if args.en_accent_preds and args.en_accent_preds.is_file():
        en_preds = json.loads(args.en_accent_preds.read_text())
        print(f"Loaded {len(en_preds):,} EN speaker accent predictions", flush=True)
    ar_catt: dict[str, str] = {}
    if args.ar_msa_catt and args.ar_msa_catt.is_file():
        ar_catt = json.loads(args.ar_msa_catt.read_text())
        print(f"Loaded {len(ar_catt):,} CATT ar-MSA vocalized transcripts", flush=True)

    # Validate tokenizer & pin up front.
    fe = PokkaV5Frontend(
        tokenizer_path=args.tokenizer,
        pin_path=args.pin,
        assets_dir=args.assets_dir,
        verify_pin=True,
        g2p_backend="pypinyin_phrase",
    )
    assert fe.vocab_size == V5_VOCAB_SIZE

    v4_index = dict(np.load(v4_root / "index.npz"))
    n_total = len(v4_index["db_id"])
    print(f"Loaded V4_ROOT/index.npz: {n_total:,} clips", flush=True)

    # Detect available CUDA GPUs for g2pW Chinese workers.
    gpu_ids: list[str] = []
    if not args.cpu_zh:
        try:
            import onnxruntime as ort
            import torch

            if (
                os.getenv("POKKA_G2PW_DEVICE", "auto").lower() != "cpu"
                and "CUDAExecutionProvider" in ort.get_available_providers()
                and torch.cuda.is_available()
            ):
                raw_vis = os.environ.get("CUDA_VISIBLE_DEVICES")
                if raw_vis:
                    gpu_ids = [g.strip() for g in raw_vis.split(",") if g.strip()]
                else:
                    gpu_ids = [str(i) for i in range(torch.cuda.device_count())]
        except Exception:
            gpu_ids = []

    use_zh_pools = bool(gpu_ids)
    zh_per_gpu = max(1, int(os.getenv("POKKA_ZH_WORKERS_PER_GPU", "4")))
    total_zh_workers = 0
    per_gpu_counts: list[int] = []
    if use_zh_pools:
        max_zh = max(len(gpu_ids), args.workers // 3)
        total_zh_workers = min(len(gpu_ids) * zh_per_gpu, max_zh)
        per_gpu_counts = [
            total_zh_workers // len(gpu_ids)
            + (1 if g < total_zh_workers % len(gpu_ids) else 0)
            for g in range(len(gpu_ids))
        ]
        cpu_workers = max(1, args.workers - total_zh_workers)
        print(
            f"V5 Overlay workers: {total_zh_workers} GPU g2pW ({len(gpu_ids)} GPUs) + "
            f"{cpu_workers} CPU workers",
            flush=True,
        )
    else:
        cpu_workers = args.workers
        print(f"V5 Overlay workers: {cpu_workers} CPU workers (zh=pypinyin_phrase)", flush=True)

    flat = array("i")
    offsets = array("q", [0])
    ar_flat = array("i")
    ar_offsets = array("q", [0])
    en_spans = _SpanBuilder()
    fr_spans = _SpanBuilder()
    ru_spans = _SpanBuilder()

    keep_mask = np.zeros(n_total, dtype=bool)
    new_tok_len = np.zeros(n_total, dtype=np.int32)
    new_tok_idx = np.full(n_total, -1, dtype=np.int32)
    new_variety = v4_index["variety"].astype(np.int16, copy=True)
    new_ar_idx = np.full(n_total, -1, dtype=np.int32)
    en_span_idx = np.full(n_total, -1, dtype=np.int32)
    fr_span_idx = np.full(n_total, -1, dtype=np.int32)
    ru_span_idx = np.full(n_total, -1, dtype=np.int32)

    excluded = Counter()
    en_var_applied = Counter()
    catt_applied = 0
    done_clips = 0
    next_log = 1_000_000
    tok_t0 = time.perf_counter()

    vocalized_path = staging_root / "ar_vocalized.jsonl"
    db = sqlite3.connect(f"file:{v4_root / 'catalog.sqlite'}?mode=ro", uri=True)

    def consume_one(
        batch_meta: list[tuple[int, int, str, str, int]],
        res: tuple,
        ar_out,
    ) -> None:
        nonlocal done_clips, next_log
        bodies, spans_by_i, ar_stripped_by_i = res
        for bi, ((pos, db_id, lang, var_str, frames), body) in enumerate(
            zip(batch_meta, bodies, strict=True)
        ):
            sp = spans_by_i.get(bi)
            ar_alt = ar_stripped_by_i.get(bi)
            raw_len_max = len(sp[0]) if sp is not None else 0
            alt_len_max = len(ar_alt[0]) if ar_alt is not None else 0
            prefix_extra = 2 if var_str else 1
            max_len = max(len(body), raw_len_max, alt_len_max) + prefix_extra

            if (
                not body
                or (ar_alt is not None and not ar_alt[0])
                or (sp is not None and not sp[0])
                or max_len > 2048
                or frames + max_len + 67 > MAX_BUCKETS_COST
            ):
                excluded[lang + ":invalid_v5_tokens"] += 1
                continue

            keep_mask[pos] = True
            new_tok_len[pos] = len(body) + prefix_extra
            new_tok_idx[pos] = len(offsets) - 1
            flat.extend(body)
            offsets.append(len(flat))

            if var_str:
                new_variety[pos] = VARIETY_TO_IDX[var_str]

            if sp is not None:
                raw_ids, spans = sp
                if lang == "en":
                    en_span_idx[pos] = en_spans.append(raw_ids, spans)
                elif lang == "fr":
                    fr_span_idx[pos] = fr_spans.append(raw_ids, spans)
                elif lang == "ru":
                    ru_span_idx[pos] = ru_spans.append(raw_ids, spans)

            if ar_alt is not None:
                alt_ids, voc_text = ar_alt
                new_ar_idx[pos] = len(ar_offsets) - 1
                ar_flat.extend(alt_ids)
                ar_offsets.append(len(ar_flat))
                ar_out.write(json.dumps({"text": voc_text}, ensure_ascii=False) + "\n")

        done_clips += len(batch_meta)
        if done_clips >= next_log:
            dt = time.perf_counter() - tok_t0
            print(
                f"Overlay tokenized {done_clips:,}/{n_total:,} clips in {dt:.1f}s "
                f"({done_clips / max(dt, 1e-6):.0f} clips/s)",
                flush=True,
            )
            next_log += 1_000_000

    ctx = multiprocessing.get_context("spawn")
    with ExitStack() as stack:
        ar_out = stack.enter_context(vocalized_path.open("w", encoding="utf-8"))
        cpu_pool = stack.enter_context(
            ProcessPoolExecutor(
                max_workers=cpu_workers,
                initializer=_init_cpu_worker,
                initargs=(args.tokenizer, args.pin, args.assets_dir, use_zh_pools),
                mp_context=ctx,
            )
        )
        zh_pools: list[ProcessPoolExecutor] = []
        if use_zh_pools:
            for gid, count in zip(gpu_ids, per_gpu_counts, strict=True):
                if count > 0:
                    zh_pools.append(
                        stack.enter_context(
                            ProcessPoolExecutor(
                                max_workers=count,
                                initializer=_init_zh_worker,
                                initargs=(args.tokenizer, args.pin, args.assets_dir, gid),
                                mp_context=ctx,
                            )
                        )
                    )

        pending = deque()
        max_pending = max(64, (cpu_workers + total_zh_workers) * 6)
        zh_rr = 0

        cursor = db.execute(
            "SELECT idx, id, language, variety, voice_key, text, frames "
            "FROM clips ORDER BY idx"
        )
        pos = 0
        db_ids = v4_index["db_id"]
        while True:
            rows = cursor.fetchmany(32768)
            if not rows:
                break
            batch_items: list[tuple[str, str, str]] = []
            batch_meta: list[tuple[int, int, str, str, int]] = []
            for idx, cid, lang, var, vk, text, frames in rows:
                if pos >= n_total or int(db_ids[pos]) != int(idx):
                    raise RuntimeError(
                        f"V4 index.npz alignment mismatch at pos={pos}: "
                        f"index db_id={db_ids[pos] if pos < n_total else None} != sql idx={idx}"
                    )
                use_var = var or ""
                if lang == "en" and vk:
                    pred = en_preds.get(vk)
                    if pred:
                        use_var = pred["variety"]
                        en_var_applied[use_var] += 1
                elif lang == "ar" and use_var == "ar-MSA" and cid in ar_catt:
                    text = ar_catt[cid]
                    catt_applied += 1

                batch_items.append((lang, use_var, text))
                batch_meta.append((pos, int(idx), lang, use_var, int(frames)))
                pos += 1

                if len(batch_items) >= 512:
                    if zh_pools and any(l == "zh" for l, _, _ in batch_items):
                        pool = zh_pools[zh_rr % len(zh_pools)]
                        zh_rr += 1
                        fut = pool.submit(_encode_batch_worker, batch_items)
                    else:
                        fut = cpu_pool.submit(_encode_batch_worker, batch_items)
                    pending.append((batch_meta, fut))
                    batch_items = []
                    batch_meta = []
                    while len(pending) >= max_pending:
                        dm, df = pending.popleft()
                        consume_one(dm, df.result(), ar_out)

            if batch_items:
                if zh_pools and any(l == "zh" for l, _, _ in batch_items):
                    pool = zh_pools[zh_rr % len(zh_pools)]
                    zh_rr += 1
                    fut = pool.submit(_encode_batch_worker, batch_items)
                else:
                    fut = cpu_pool.submit(_encode_batch_worker, batch_items)
                pending.append((batch_meta, fut))
                while len(pending) >= max_pending:
                    dm, df = pending.popleft()
                    consume_one(dm, df.result(), ar_out)

        while pending:
            dm, df = pending.popleft()
            consume_one(dm, df.result(), ar_out)

    db.close()
    assert pos == n_total, f"Expected {n_total} SQL rows, read {pos}"
    tok_dt = time.perf_counter() - tok_t0
    n_kept = int(keep_mask.sum())
    print(
        f"Tokenized ALL {n_total:,} clips -> kept {n_kept:,} (excluded {n_total - n_kept:,}: {dict(excluded)}) "
        f"in {tok_dt:.1f}s ({n_total / max(tok_dt, 1e-6):.0f} clips/s)",
        flush=True,
    )

    # Save safetensors token tables
    v5_tok_path = staging_root / "v5_tokens.safetensors"
    save_file(
        {
            "tokens": np.asarray(flat, dtype=np.int32),
            "offsets": np.asarray(offsets, dtype=np.int64),
        },
        str(v5_tok_path),
    )
    v5_tok_sha = _sha256(v5_tok_path)

    ar_strip_path = staging_root / "ar_stripped_tokens.safetensors"
    save_file(
        {
            "tokens": np.asarray(ar_flat, dtype=np.int32),
            "offsets": np.asarray(ar_offsets, dtype=np.int64),
        },
        str(ar_strip_path),
    )
    ar_strip_sha = _sha256(ar_strip_path)

    en_raw_sha = en_spans.save(staging_root / "v5_en_raw_tokens.safetensors")
    fr_raw_sha = fr_spans.save(staging_root / "v5_fr_raw_tokens.safetensors")
    ru_raw_sha = ru_spans.save(staging_root / "v5_ru_unstressed_tokens.safetensors")

    # Build filtered V5 index.npz (reusing every V4 audio/speaker/split array untouched!)
    out_arrays = {k: v[keep_mask] for k, v in v4_index.items()}
    out_arrays["token_length"] = new_tok_len[keep_mask]
    out_arrays["token_idx"] = new_tok_idx[keep_mask]
    out_arrays["variety"] = new_variety[keep_mask]
    out_arrays["ar_vocalized_idx"] = new_ar_idx[keep_mask]
    out_arrays["en_span_idx"] = en_span_idx[keep_mask]
    out_arrays["fr_span_idx"] = fr_span_idx[keep_mask]
    out_arrays["ru_span_idx"] = ru_span_idx[keep_mask]
    index_path = staging_root / "index.npz"
    np.savez(index_path, **out_arrays)
    index_sha = _sha256(index_path)

    pin_obj = json.loads(args.pin.read_text())
    out_root = args.out_root.resolve()
    frontend_meta = {
        "vocab_size": fe.vocab_size,
        "lang_token_ids": fe.lang_token_ids,
        "variety_token_ids": fe.variety_token_ids,
        "tokenizer_path": str(args.tokenizer.resolve()),
        "tokenizer_sha256": _sha256(args.tokenizer),
        "pin_path": str(args.pin.resolve()),
        "pin_sha256": _sha256(args.pin),
        "pin": pin_obj,
        "assets_dir": str(args.assets_dir.resolve()),
        "phonetic_languages": ["en", "fr", "zh", "yue", "ja", "ko"],
        "stressed_languages": ["ru"],
        "zh_training_backend": "g2pw" if use_zh_pools else "pypinyin_phrase",
        "v5_tokens_path": str(out_root / "v5_tokens.safetensors"),
        "v5_tokens_sha256": v5_tok_sha,
        "v5_en_raw_tokens_path": str(out_root / "v5_en_raw_tokens.safetensors"),
        "v5_en_raw_tokens_sha256": en_raw_sha,
        "v5_fr_raw_tokens_path": str(out_root / "v5_fr_raw_tokens.safetensors"),
        "v5_fr_raw_tokens_sha256": fr_raw_sha,
        "v5_ru_unstressed_tokens_path": str(out_root / "v5_ru_unstressed_tokens.safetensors"),
        "v5_ru_unstressed_tokens_sha256": ru_raw_sha,
        "ar_stripped_tokens_path": str(out_root / "ar_stripped_tokens.safetensors"),
        "ar_stripped_tokens_sha256": ar_strip_sha,
        "ar_vocalized_path": str(out_root / "ar_vocalized.jsonl"),
        "ar_vocalized_sha256": _sha256(vocalized_path),
    }

    variety_counts = {
        v: int((out_arrays["variety"] == VARIETY_TO_IDX[v]).sum()) for v in VARIETIES
    }
    summary = {
        "version": "multilingual25-v5-overlay",
        "v4_root": str(v4_root),
        "v4_index_sha256": v4_catalog.get("index_sha256"),
        "index_sha256": index_sha,
        "languages": LANGUAGES,
        "varieties": list(VARIETIES),
        "variety_clip_counts": variety_counts,
        "en_accent_clips_applied": dict(en_var_applied),
        "ar_msa_catt_clips_applied": catt_applied,
        "dialects": v4_catalog["dialects"],
        "sources": v4_catalog["sources"],
        "codec_hash": v4_catalog["codec_hash"],
        "shards": v4_catalog["shards"],
        "frontend": frontend_meta,
        "excluded": dict(excluded),
        "total_clips": n_kept,
        "total_train_hours": float(
            out_arrays["duration"][out_arrays["split"] == 0].sum(dtype=np.float64) / 3600.0
        ),
        "build_seconds": round(time.perf_counter() - t0, 2),
    }
    atomic_json(staging_root / "catalog.json", summary)
    atomic_json(
        staging_root / "CATALOG_COMPLETE",
        {"rows": n_kept, "shards": len(v4_catalog["shards"]), "vocab_size": fe.vocab_size},
    )
    print(
        f"OVERLAY_V5_COMPLETE: {n_kept:,} clips, {len(v4_catalog['shards'])} reused shards, "
        f"varieties={variety_counts}, catt_ar_msa={catt_applied:,}, "
        f"build_seconds={summary['build_seconds']}s",
        flush=True,
    )


def main() -> None:
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--v4-root", type=Path, default=V4_ROOT)
    p.add_argument("--out-root", type=Path, default=V5_ROOT)
    p.add_argument("--tokenizer", type=Path, default=V5_TOKENIZER_PATH)
    p.add_argument("--pin", type=Path, default=V5_FRONTEND_PIN_PATH)
    p.add_argument("--assets-dir", type=Path, default=V5_ASSETS_DIR)
    p.add_argument("--en-accent-preds", type=Path, default=V5_ROOT / "en-accent-preds.json")
    p.add_argument("--ar-msa-catt", type=Path, default=V5_ROOT / "ar_msa_catt.json")
    p.add_argument("--workers", type=int, default=min(32, os.cpu_count() or 1))
    p.add_argument("--cpu-zh", action="store_true")
    args = p.parse_args()

    dest = args.out_root.resolve()
    if dest == args.v4_root.resolve():
        raise ValueError("Refusing to write V5 overlay into V4_ROOT!")
    dest.mkdir(parents=True, exist_ok=True)
    with tempfile.TemporaryDirectory(dir=dest, prefix=".v5-overlay-") as staging:
        root = Path(staging)
        build_overlay(args, root)
        directory = os.open(dest, os.O_RDONLY)
        try:
            fcntl.flock(directory, fcntl.LOCK_EX)
            (dest / "CATALOG_COMPLETE").unlink(missing_ok=True)
            for path in root.iterdir():
                if path.name != "CATALOG_COMPLETE":
                    path.replace(dest / path.name)
            (root / "CATALOG_COMPLETE").replace(dest / "CATALOG_COMPLETE")
        finally:
            os.close(directory)


if __name__ == "__main__":
    main()
