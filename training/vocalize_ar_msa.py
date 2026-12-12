"""Offline CATT-EO ONNX vocalization for unvocalized ar-MSA clips in V4_ROOT.

Reads V4_ROOT/catalog.sqlite strictly read-only, selects ONLY clips where
`language='ar' AND variety='ar-MSA'` that lack gold Arabic diacritics, runs
Abjad AI's CATT-EO (TigreGotico/catt-diacritizer Apache-2.0 stitched ONNX),
and aligns predicted tashkeel back onto original text so all punctuation and
spacing are preserved verbatim.

NEVER vocalizes dialectal Arabic (`ar-EG`, `ar-LEV`, `ar-GLF`, `ar-MAG`) or
untagged dialectal clips (`darbuka`, `mgb2`, `meta`).
"""

from __future__ import annotations

import argparse
import json
import os
import re
import sqlite3
import sys
import time
from pathlib import Path

import numpy as np
import onnxruntime as ort

from pokka.constants import V4_ROOT, V5_ROOT
from pokka.frontend import has_arabic_diacritics, strip_arabic_diacritics

DEFAULT_CATT_DIR = Path(
    os.environ.get("POKKA_CATT_DIR", "data/assets/catt_diacritizer")
)

# Contiguous runs of Arabic letters + spaces (processed cleanly by CATT while
# preserving external punctuation, numbers, and non-Arabic tokens verbatim).
_AR_RUN_RE = re.compile(r"[\u0621-\u064A]+(?:\s+[\u0621-\u064A]+)*")
_AR_LETTER_RE = re.compile(r"[\u0621-\u064A]")


class CattEODiacritizer:
    """Thin batched wrapper over TigreGotico/catt-diacritizer stitched catt_eo.onnx."""

    def __init__(self, model_dir: Path = DEFAULT_CATT_DIR, use_cuda: bool = True):
        model_dir = Path(model_dir)
        if str(model_dir) not in sys.path:
            sys.path.insert(0, str(model_dir))
        from tashkeel_tokenizer_onnx import TashkeelTokenizer

        self.tokenizer = TashkeelTokenizer()
        self.pad_id = int(self.tokenizer.letters_map["<PAD>"])
        self.space_id = int(self.tokenizer.letters_map[" "])
        self.no_tashkeel_id = int(self.tokenizer.tashkeel_map[self.tokenizer.no_tashkeel_tag])
        self.max_len = 512

        onnx_path = model_dir / "catt_eo.onnx"
        sess_opts = ort.SessionOptions()
        sess_opts.intra_op_num_threads = 4
        sess_opts.inter_op_num_threads = 1
        providers = (
            ["CUDAExecutionProvider", "CPUExecutionProvider"]
            if use_cuda and "CUDAExecutionProvider" in ort.get_available_providers()
            else ["CPUExecutionProvider"]
        )
        self.session = ort.InferenceSession(
            str(onnx_path), sess_options=sess_opts, providers=providers
        )
        self.input_names = [inp.name for inp in self.session.get_inputs()]
        print(
            f"Loaded CATT-EO ONNX ({onnx_path.name}) with providers={self.session.get_providers()}",
            flush=True,
        )

    def _diacritize_chunks(self, chunks: list[str], batch_size: int = 64) -> list[str]:
        """Run CATT-EO via TashkeelTokenizer Buckwalter encode/decode."""
        if not chunks:
            return []
        out: list[str] = []

        for b0 in range(0, len(chunks), batch_size):
            batch = chunks[b0 : b0 + batch_size]
            seqs: list[np.ndarray] = []
            for s in batch:
                inp_ids, _ = self.tokenizer.encode(s, test_match=False)
                # Encoder-only CATT strips <BOS> and <EOS> tokens.
                seq = inp_ids[1:-1] if len(inp_ids) >= 2 else inp_ids
                seqs.append(seq)
            max_l = max((len(s) for s in seqs), default=1)
            src = np.full((len(batch), max_l), self.pad_id, dtype=np.int64)
            for bi, s in enumerate(seqs):
                if len(s):
                    src[bi, : len(s)] = s

            pad_mask = src != self.pad_id  # [B, L]
            mask_shape = self.session.get_inputs()[1].shape
            if len(mask_shape) == 4 and mask_shape[2] == mask_shape[3]:
                src_mask = (pad_mask[:, None, :, None] & pad_mask[:, None, None, :]).astype(bool)
            else:
                src_mask = pad_mask[:, None, None, :].astype(bool)

            logits = self.session.run(
                None, {self.input_names[0]: src, self.input_names[1]: src_mask}
            )[0]
            preds = np.argmax(logits, axis=-1)  # [B, L]
            # Never emit tashkeel on space or pad positions.
            preds = np.where((src == self.space_id) | (src == self.pad_id), self.no_tashkeel_id, preds)
            decoded = self.tokenizer.decode(src, preds)
            out.extend(decoded)
        return out

    def diacritize_batch(self, texts: list[str], batch_size: int = 64) -> list[str]:
        """Diacritize Arabic runs while preserving all punctuation and non-Arabic text."""
        # Collect all Arabic runs (splitting long runs > 480 chars on word boundaries).
        run_entries: list[tuple[int, int, int, str]] = []  # (text_idx, start, end, chunk)
        split_plans: list[list[tuple[int, int, list[int]]]] = []

        flat_chunks: list[str] = []
        for ti, text in enumerate(texts):
            plan = []
            for m in _AR_RUN_RE.finditer(text):
                span = m.group(0)
                sub_indices: list[int] = []
                # Split span on whitespace if longer than 480 chars
                if len(span) <= 480:
                    sub_indices.append(len(flat_chunks))
                    flat_chunks.append(span)
                else:
                    words = span.split(" ")
                    cur: list[str] = []
                    cur_len = 0
                    for w in words:
                        if cur and cur_len + 1 + len(w) > 480:
                            sub_indices.append(len(flat_chunks))
                            flat_chunks.append(" ".join(cur))
                            cur = [w]
                            cur_len = len(w)
                        else:
                            cur.append(w)
                            cur_len += len(w) + (1 if cur_len else 0)
                    if cur:
                        sub_indices.append(len(flat_chunks))
                        flat_chunks.append(" ".join(cur))
                plan.append((m.start(), m.end(), sub_indices))
            split_plans.append(plan)

        diac_chunks = self._diacritize_chunks(flat_chunks, batch_size=batch_size)

        results: list[str] = []
        for text, plan in zip(texts, split_plans, strict=True):
            if not plan:
                results.append(text)
                continue
            parts: list[str] = []
            cursor = 0
            for start, end, sub_indices in plan:
                parts.append(text[cursor:start])
                parts.append(" ".join(diac_chunks[idx] for idx in sub_indices))
                cursor = end
            parts.append(text[cursor:])
            results.append("".join(parts))
        return results


def main() -> None:
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--v4-root", type=Path, default=V4_ROOT)
    p.add_argument("--model-dir", type=Path, default=DEFAULT_CATT_DIR)
    p.add_argument("--out", type=Path, default=V5_ROOT / "ar_msa_catt.json")
    p.add_argument("--batch-size", type=int, default=64)
    p.add_argument("--cpu", action="store_true")
    args = p.parse_args()

    t0 = time.perf_counter()
    db = sqlite3.connect(f"file:{args.v4_root / 'catalog.sqlite'}?mode=ro", uri=True)
    rows = db.execute(
        "SELECT id, source, text FROM clips WHERE language='ar' AND variety='ar-MSA' ORDER BY idx"
    ).fetchall()
    db.close()

    already_gold = 0
    todo: list[tuple[str, str, str]] = []
    for cid, src, text in rows:
        if has_arabic_diacritics(text):
            already_gold += 1
        else:
            todo.append((cid, src, text))

    print(
        f"ar-MSA clips: total={len(rows):,}, already_gold_vocalized={already_gold:,}, "
        f"to_vocalize_with_catt={len(todo):,}",
        flush=True,
    )

    catt = CattEODiacritizer(args.model_dir, use_cuda=not args.cpu)
    texts = [t for _, _, t in todo]
    vocalized = catt.diacritize_batch(texts, batch_size=args.batch_size)

    # Strict sanity check: stripping diacritics from CATT output MUST equal stripped input!
    out_map: dict[str, str] = {}
    mismatch = 0
    for (cid, src, orig), voc in zip(todo, vocalized, strict=True):
        if strip_arabic_diacritics(voc) != strip_arabic_diacritics(orig):
            mismatch += 1
            continue
        if has_arabic_diacritics(voc):
            out_map[cid] = voc

    args.out.parent.mkdir(parents=True, exist_ok=True)
    tmp = args.out.with_suffix(".json.tmp")
    tmp.write_text(json.dumps(out_map, ensure_ascii=False, indent=2) + "\n")
    tmp.replace(args.out)

    dt = time.perf_counter() - t0
    print(
        f"CATT_AR_MSA_DONE: vocalized={len(out_map):,}/{len(todo):,} "
        f"(mismatches={mismatch}) in {dt:.1f}s -> {args.out}",
        flush=True,
    )
    for cid, voc in list(out_map.items())[:5]:
        print(f"  sample {cid}: {voc}", flush=True)


if __name__ == "__main__":
    main()
