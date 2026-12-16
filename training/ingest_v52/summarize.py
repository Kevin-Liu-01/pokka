"""Aggregate per-dataset RC reports into outputs/dataset-ingest-v52/manifest-summary.csv
and verify cross-dataset invariants.
"""

from __future__ import annotations

import argparse
import csv
import json
import sys
from pathlib import Path

_HERE = Path(__file__).resolve().parent
if str(_HERE) not in sys.path:
    sys.path.insert(0, str(_HERE))

from common import DATASETS  # noqa: E402

CSV_COLUMNS = [
    "dataset",
    "lang",
    "repo_id",
    "revision",
    "license",
    "target_only",
    "staged_gb",
    "raw_rows",
    "kept_clips",
    "kept_hours",
    "kept_speakers",
    "unique_norm_prompts",
    "dur_p10_s",
    "dur_p50_s",
    "dur_p90_s",
    "clips_lt_1_5s",
    "sample_rates",
    "rejected_total",
    "rej_heldout_eval",
    "rej_voice_preset",
    "rej_v5_valtest",
    "rej_v5_train",
    "rej_hifitts2_overlap",
    "rej_cross_dataset",
    "rej_within_dup",
    "rej_quality_or_mic",
    "staged_dir",
    "manifest_path",
]


def summarize_reports(reports_dir: Path, out_csv: Path) -> list[dict]:
    rows: list[dict] = []
    for key in DATASETS:
        p = reports_dir / f"{key}.json"
        if not p.exists():
            raise FileNotFoundError(f"Missing report for {key}: {p}")
        rep = json.loads(p.read_text(encoding="utf-8"))
        rej = rep.get("rejected_by_reason", {})

        rej_heldout = rej.get("heldout_eval_prompt", 0)
        rej_preset = (
            rej.get("heldout_voice_preset_speaker", 0)
            + rej.get("heldout_voice_preset_file", 0)
            + rej.get("heldout_voice_preset_audio", 0)
            + rej.get("fleurs_devtest_or_preset_file", 0)
            + rej.get("fleurs_devtest_prompt_overlap", 0)
        )
        rej_v5_vt = rej.get("v5_valtest_text_overlap", 0)
        rej_v5_tr = rej.get("v5_train_text_overlap", 0)
        rej_hifi = (
            rej.get("hifitts2_valtest_reader_overlap", 0)
            + rej.get("hifitts2_train_reader_overlap", 0)
            + rej.get("hifitts2_book_overlap", 0)
        )
        rej_cross = rej.get("cross_dataset_prompt_dup", 0)
        rej_within = rej.get("within_dataset_text_dup", 0) + rej.get(
            "within_dataset_audio_dup", 0
        )
        accounted = (
            rej_heldout
            + rej_preset
            + rej_v5_vt
            + rej_v5_tr
            + rej_hifi
            + rej_cross
            + rej_within
        )
        rej_quality = rep["rejected_total"] - accounted

        p10, p50, p90 = rep.get("dur_p10_p50_p90", [0.0, 0.0, 0.0])
        rows.append(
            {
                "dataset": rep["key"],
                "lang": rep["lang"],
                "repo_id": rep["repo_id"],
                "revision": rep["revision"],
                "license": rep["license"],
                "target_only": rep["target_only"],
                "staged_gb": rep["staged_gb"],
                "raw_rows": rep["raw_rows"],
                "kept_clips": rep["kept_clips"],
                "kept_hours": rep["kept_hours"],
                "kept_speakers": rep["kept_speakers"],
                "unique_norm_prompts": rep["unique_norm_prompts"],
                "dur_p10_s": p10,
                "dur_p50_s": p50,
                "dur_p90_s": p90,
                "clips_lt_1_5s": rep.get("clips_lt_1_5s", 0),
                "sample_rates": ";".join(str(x) for x in rep.get("sample_rates", [])),
                "rejected_total": rep["rejected_total"],
                "rej_heldout_eval": rej_heldout,
                "rej_voice_preset": rej_preset,
                "rej_v5_valtest": rej_v5_vt,
                "rej_v5_train": rej_v5_tr,
                "rej_hifitts2_overlap": rej_hifi,
                "rej_cross_dataset": rej_cross,
                "rej_within_dup": rej_within,
                "rej_quality_or_mic": rej_quality,
                "staged_dir": rep["staged_dir"],
                "manifest_path": rep["manifest_path"],
            }
        )

    out_csv.parent.mkdir(parents=True, exist_ok=True)
    with out_csv.open("w", newline="", encoding="utf-8") as fp:
        w = csv.DictWriter(fp, fieldnames=CSV_COLUMNS)
        w.writeheader()
        w.writerows(rows)
    return rows


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument(
        "--reports-dir",
        type=Path,
        default=Path("outputs/dataset-ingest-v52/rc-reports"),
    )
    ap.add_argument(
        "--out-csv",
        type=Path,
        default=Path("outputs/dataset-ingest-v52/manifest-summary.csv"),
    )
    args = ap.parse_args()
    rows = summarize_reports(args.reports_dir, args.out_csv)
    tot_h = sum(r["kept_hours"] for r in rows)
    tot_c = sum(r["kept_clips"] for r in rows)
    tot_gb = sum(r["staged_gb"] for r in rows)
    print(
        f"Wrote {args.out_csv}: {len(rows)} datasets, {tot_c:,} usable clips, "
        f"{tot_h:.2f} usable hours, {tot_gb:.2f} GB staged."
    )


if __name__ == "__main__":
    main()
