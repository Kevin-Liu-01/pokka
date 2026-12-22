"""Merge RC Whisper transcripts + RC UTMOS22/WavLM/energy acoustics with local FunASR transcripts into scored.json."""

from pathlib import Path
from common import CER, ROOT, read, write
from score import edits, units

FUNASR_LANGS = {"zh", "yue"}


def main():
    # Optional cross-check of any pre-existing local mlx-whisper transcripts vs RC openai-whisper
    parity_clips = 0
    parity_exact_norm = 0
    parity_mlx_edits = 0
    parity_rc_edits = 0
    parity_units = 0

    for manifest in sorted(ROOT.glob("*/*/*/manifest.json")):
        lang = manifest.parent.name
        rc_t = manifest.with_name("transcripts_rc.json")
        loc_t = manifest.with_name("transcripts.json")
        rc_a = manifest.with_name("acoustics_rc.json")
        rows = read(manifest)

        if lang not in FUNASR_LANGS and rc_t.exists():
            rc_texts = read(rc_t)
            if loc_t.exists():
                loc_texts = read(loc_t)
                for r in rows:
                    cid = r["id"]
                    if cid in loc_texts and cid in rc_texts:
                        want = units(r["text"], lang)
                        u_loc = units(loc_texts[cid], lang)
                        u_rc = units(rc_texts[cid], lang)
                        parity_clips += 1
                        parity_exact_norm += int(u_loc == u_rc)
                        parity_mlx_edits += edits(want, u_loc)
                        parity_rc_edits += edits(want, u_rc)
                        parity_units += len(want)
            write(loc_t, rc_texts)

        if not loc_t.exists() or not rc_a.exists():
            print(f"MISSING inputs for {manifest.parent.relative_to(ROOT)}: t={loc_t.exists()} a={rc_a.exists()}")
            continue

        texts = read(loc_t)
        acoustics = read(rc_a)
        for r in rows:
            cid = r["id"]
            hyp = texts[cid]
            want, got = units(r["text"], lang), units(hyp, lang)
            r.update(
                transcript=hyp,
                edits=edits(want, got),
                units=len(want),
                heard=len(got),
                **acoustics[cid],
            )
        write(manifest.with_name("scored.json"), rows)

    if parity_clips:
        print(
            f"Whisper MLX vs RC-CUDA parity ({parity_clips} clips): "
            f"exact_norm={100.0 * parity_exact_norm / parity_clips:.2f}%, "
            f"mlx_err={100.0 * parity_mlx_edits / max(parity_units, 1):.3f}%, "
            f"rc_err={100.0 * parity_rc_edits / max(parity_units, 1):.3f}%"
        )
    scored_count = len(list(ROOT.glob("*/*/*/scored.json")))
    manifest_count = len(list(ROOT.glob("*/*/*/manifest.json")))
    print(f"Merged scored.json: {scored_count} / {manifest_count} manifests")


if __name__ == "__main__":
    main()
