"""Compare reproduced Pokka, Pokka Mini, and Kokoro metrics against the first published run (v1.0.0 docs/benchmarks.md)."""

from common import ROOT, read

# Published numbers from docs/benchmarks.md at commit d17f499 (Section 1: 8-lang MiniMax shootout; Section 4: 21-lang MiniMax).
PUBLISHED = {
    "pokka": {
        "ar": (0.46, 2.715, 0.9592),
        "uk": (0.75, 2.984, 0.9519),
        "en": (1.03, 4.272, 0.9626),
        "es": (3.17, 3.222, 0.9451),
        "it": (1.49, 3.132, 0.9781),
        "de": (1.68, 3.101, 0.9461),
        "pt": (3.91, 3.256, 0.9740),
        "cs": (4.60, 3.117, 0.9819),
        "hi": (5.44, 3.268, 0.9746),
        "fr": (4.71, 3.225, 0.9428),
        "ru": (5.35, 2.972, 0.9122),
        "zh": (1.42, 3.173, 0.9348),
        "ko": (3.55, 3.256, 0.9745),
        "ja": (6.65, 3.309, 0.9535),
        "vi": (0.37, 3.030, 0.9128),
        "id": (0.62, 2.891, 0.9583),
        "nl": (1.21, 3.552, 0.9627),
        "tr": (1.26, 3.415, 0.9428),
        "th": (5.03, 3.026, 0.9610),
        "pl": (5.25, 2.485, 0.9461),
        "yue": (2.06, 3.205, 0.9579),
    },
    "mini": {
        "ar": (0.42, 2.497, 0.9539),
        "uk": (0.75, 2.973, 0.9467),
        "en": (0.68, 3.946, 0.9561),
        "es": (1.27, 3.140, 0.9622),
        "it": (1.89, 2.763, 0.9796),
        "de": (0.48, 2.841, 0.9467),
        "pt": (2.24, 3.068, 0.9687),
        "cs": (5.04, 2.914, 0.9759),
        "hi": (4.92, 2.745, 0.9605),
        "fr": (4.26, 2.876, 0.9402),
        "ru": (5.35, 2.720, 0.9072),
        "zh": (0.75, 2.837, 0.9296),
        "ko": (2.91, 2.811, 0.9751),
        "ja": (5.72, 2.871, 0.9473),
    },
    "kokoro": {
        "en": (1.03, 4.514, None),
        "es": (1.77, 3.702, None),
        "pt": (2.24, 3.720, None),
        "it": (1.22, 4.005, None),
        "fr": (3.81, 3.669, None),
        "zh": (1.49, 3.930, None),
        "hi": (3.52, 4.297, None),
        "ja": (5.84, 3.782, None),
    },
}


def main():
    summary = read(ROOT / "summary.json")
    for model in ("pokka", "mini", "kokoro"):
        print(f"\n=== Validation vs first published run: {model} ===")
        print(f"{'lang':4s} {'pub_err':>8s} {'s470_err':>9s} {'d_470':>7s} {'all3_err':>9s} {'pub_mos':>8s} {'s470_mos':>9s} {'pub_sim':>8s} {'s470_sim':>9s}")
        diffs_470 = []
        diffs_mos = []
        diffs_sim = []
        for lang, (pe, pm, ps) in PUBLISHED[model].items():
            m = summary["models"][model][lang]
            s470 = m["by_seed"]["470"]
            e470 = s470["pooled_error_pct"]
            m470 = s470["utmos_mean"]
            sim470 = s470["sim_mean"]
            de = e470 - pe
            diffs_470.append(abs(de))
            if m470 is not None:
                diffs_mos.append(abs(m470 - pm))
            if ps is not None and sim470 is not None:
                diffs_sim.append(abs(sim470 - ps))
            ps_s = f"{ps:.4f}" if ps is not None else "—"
            s4_s = f"{sim470:.4f}" if sim470 is not None else "—"
            print(
                f"{lang:4s} {pe:7.2f}% {e470:8.2f}% {de:+6.2f} {m['pooled_error_pct']:8.2f}% "
                f"{pm:8.3f} {m470:9.3f} {ps_s:>8s} {s4_s:>9s}"
            )
        print(
            f"MAE(seed470 vs pub): err={sum(diffs_470)/len(diffs_470):.3f}pp, "
            f"utmos={sum(diffs_mos)/len(diffs_mos):.4f}"
            + (f", sim={sum(diffs_sim)/len(diffs_sim):.4f}" if diffs_sim else "")
        )


if __name__ == "__main__":
    main()
