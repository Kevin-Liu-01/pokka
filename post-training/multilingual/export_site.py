"""Update the per-language scores on the benchmarks page (site/src/benchmarks/languages.json).

A clip that never stops is scored by how long we let it run, and that limit differs by model.
So `err`, `utmos` and `sim` cover finished clips only, for every model. `all` is the error with
every clip included, and `unfinished` counts the clips left out.
"""

import json
from pathlib import Path

from common import ROOT, read

SITE = Path(__file__).resolve().parents[2] / "site/src/benchmarks/languages.json"
MODELS = ("pokka", "mini", "qwen", "pocket", "kokoro")


def error(rows):
    return round(100 * sum(r["edits"] for r in rows) / sum(r["units"] for r in rows), 2)


def mean(rows, key, digits):
    values = [r[key] for r in rows if r[key] is not None]
    return round(sum(values) / len(values), digits)


def main():
    languages = json.loads(SITE.read_text(encoding="utf-8"))
    for row in languages:
        for model in MODELS:
            clips = [r for f in sorted(ROOT.glob(f"{model}/*/{row['code']}/scored.json")) for r in read(f)]
            if not clips:
                continue
            done = [r for r in clips if not r["hit_cap"]]
            row[model] = dict(
                err=error(done),
                all=error(clips),
                clips=len(clips),
                unfinished=len(clips) - len(done),
                utmos=mean(done, "utmos", 3),
            )
            if model != "kokoro":
                row[model]["sim"] = mean(done, "sim", 4)
            row.pop("clips", None)
    languages.sort(key=lambda r: (r["pokka"]["err"] is None, r["pokka"]["err"]))
    SITE.write_text("[\n  " + ",\n  ".join(json.dumps(r) for r in languages) + "\n]\n", encoding="utf-8")


if __name__ == "__main__":
    main()
