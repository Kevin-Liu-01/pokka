"""Audit Pokka v5 normalization & frontend coverage on 1,000 lines/language from V4_ROOT.

Run on BYU RC before building V5_ROOT/v5_tokens.safetensors:
  python -m rc.multilingual_v5.audit_normalizer --n-per-lang 1000 --out /tmp/v5_norm_audit.json
"""

from __future__ import annotations

import argparse
import json
import sqlite3
from pathlib import Path

from pokka.constants import LANGUAGES, V4_ROOT, V5_ASSETS_DIR, V5_FRONTEND_PIN_PATH, V5_TOKENIZER_PATH
from pokka.frontend import PokkaV5Frontend, normalize_text


def main() -> None:
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--v4-root", type=Path, default=V4_ROOT)
    p.add_argument("--n-per-lang", type=int, default=1000)
    p.add_argument("--out", type=Path, default=Path("/tmp/v5_norm_audit.json"))
    args = p.parse_args()

    fe = PokkaV5Frontend(
        tokenizer_path=V5_TOKENIZER_PATH,
        pin_path=V5_FRONTEND_PIN_PATH,
        assets_dir=V5_ASSETS_DIR,
        verify_pin=True,
        g2p_backend="pypinyin_phrase",
    )
    en_lex, _ = fe._get_en_dict("en-US")

    db = sqlite3.connect(f"file:{args.v4_root / 'catalog.sqlite'}?mode=ro", uri=True)
    report: dict[str, dict] = {}
    anomalies_total = 0

    for lang in LANGUAGES:
        # Deterministic pseudo-random sample across the full catalog for this language.
        rows = db.execute(
            "SELECT id, source, variety, text FROM clips WHERE language=? "
            "ORDER BY ((idx * 2654435761) & 4294967295) LIMIT ?",
            (lang, args.n_per_lang),
        ).fetchall()

        changed = 0
        empty_after = 0
        pua_leak = 0
        len_explosion = 0
        samples_changed: list[dict] = []
        samples_anomalies: list[dict] = []

        phon_words = 0
        total_words = 0
        total_toks = 0
        total_chars = 0

        for cid, src, var, raw in rows:
            norm = normalize_text(
                raw, lang, en_known_words=en_lex if lang == "en" else None
            )
            if not norm:
                empty_after += 1
                samples_anomalies.append({"id": cid, "reason": "empty", "raw": raw})
                continue
            if "\ue000" in norm or "\ue001" in norm:
                pua_leak += 1
                samples_anomalies.append({"id": cid, "reason": "pua_leak", "raw": raw, "norm": norm})
            if len(norm) > max(80, 4 * len(raw)):
                len_explosion += 1
                samples_anomalies.append({"id": cid, "reason": "len_explosion", "raw": raw, "norm": norm})
            if norm != raw:
                changed += 1
                if len(samples_changed) < 12:
                    samples_changed.append({"id": cid, "source": src, "raw": raw, "norm": norm})

            # Quick tokenization & coverage check for EN/FR/RU
            use_var = var if var in fe.variety_token_ids else None
            if lang in ("en", "fr", "ru"):
                phon, raw_ids, spans = fe.encode_with_word_spans(lang, raw, variety=use_var)
                total_toks += len(phon)
                total_chars += len(raw)
                for _, _, droppable in spans:
                    total_words += 1
                    if droppable:
                        phon_words += 1
            else:
                ids = fe.encode(lang, raw, variety=use_var)
                total_toks += len(ids) - (2 if use_var else 1)
                total_chars += len(raw)

        anomalies = empty_after + pua_leak + len_explosion
        anomalies_total += anomalies
        entry = {
            "n_sampled": len(rows),
            "n_changed": changed,
            "pct_changed": round(100.0 * changed / max(1, len(rows)), 2),
            "empty_after": empty_after,
            "pua_leak": pua_leak,
            "len_explosion": len_explosion,
            "tokens_per_char": round(total_toks / max(1, total_chars), 3),
            "changed_samples": samples_changed,
            "anomaly_samples": samples_anomalies[:10],
        }
        if lang in ("en", "fr", "ru"):
            entry["droppable_span_pct"] = round(100.0 * phon_words / max(1, total_words), 2)
        report[lang] = entry
        print(
            f"[{lang:3s}] n={len(rows):4d} changed={changed:4d} ({entry['pct_changed']:5.1f}%) "
            f"anom={anomalies} t/c={entry['tokens_per_char']:.2f}"
            + (f" phon_span={entry['droppable_span_pct']:.1f}%" if lang in ("en", "fr", "ru") else ""),
            flush=True,
        )

    args.out.parent.mkdir(parents=True, exist_ok=True)
    args.out.write_text(json.dumps(report, ensure_ascii=False, indent=2) + "\n")
    print(f"\nAUDIT COMPLETE: total_anomalies={anomalies_total} | report={args.out}", flush=True)


if __name__ == "__main__":
    main()
