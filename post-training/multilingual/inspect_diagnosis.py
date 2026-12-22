"""Print detailed validation, per-language comparison table, and Pokka vs Mini failure inspection."""

from collections import Counter
from common import CER, ROOT, SHARED, SUPPORTED, read
from score import units


def main():
    s = read(ROOT / "summary.json")
    models = s["models"]

    print("=== PER-LANGUAGE TABLE (POOLED ERROR % / UTMOS / SIM) ===")
    header = f"{'lang':4s} {'met':3s} | {'pokka':>18s} | {'mini':>18s} | {'qwen':>18s} | {'pocket':>18s} | {'kokoro':>13s}"
    print(header)
    print("-" * len(header))
    for lang in SUPPORTED["pokka"]:
        met = "CER" if lang in CER else "WER"
        cells = []
        for m in ("pokka", "mini", "qwen", "pocket", "kokoro"):
            v = models.get(m, {}).get(lang)
            if not v:
                cells.append(f"{'—':>18s}" if m != "kokoro" else f"{'—':>13s}")
            elif m == "kokoro":
                cells.append(f"{v['pooled_error_pct']:5.2f}% ({v['utmos_mean']:.2f})")
            else:
                sim = f"{v['sim_mean']:.3f}" if v["sim_mean"] is not None else "  —  "
                cells.append(f"{v['pooled_error_pct']:5.2f}%/{v['utmos_mean']:.2f}/{sim}")
        print(f"{lang:4s} {met:3s} | " + " | ".join(cells))

    print("\n=== MACRO AVERAGES (PROMPT-BOOTSTRAPPED 95% CI) ===")
    for name, grp in s["macros"].items():
        print(f"\n[{name}] ({', '.join(next(iter(grp.values()))['languages'])})")
        for m, v in grp.items():
            ci = v["bootstrap_95"]["macro_error_pct"]
            sim = f"{v['sim_macro']:.4f}" if v["sim_macro"] is not None else "—"
            print(
                f"  {m:7s}: err={v['macro_error_pct']:5.2f}% [{ci[0]:5.2f}, {ci[1]:5.2f}]  "
                f"UTMOS={v['utmos_macro']:.3f}  SIM={sim}  caps={v['hit_cap']}  clips={v['clips']}"
            )

    diag = s.get("pokka_vs_mini")
    if not diag:
        return

    print("\n=== POKKA VS MINI PAIRED DIAGNOSIS (SHARED-14) ===")
    for k, sub in diag["subsets"].items():
        ci = sub["macro_diff_95"]
        pci = sub["pooled_diff_95"]
        print(
            f"  {k:18s}: kept={sub['kept_pairs']:4d}/{sub['total_pairs']} (drop={sub['dropped_pairs']:3d}) | "
            f"macro Pokka={sub['pokka_macro_err_pct']:5.2f}% Mini={sub['mini_macro_err_pct']:5.2f}% "
            f"diff={sub['macro_diff_pp']:+5.2f}pp [{ci[0]:+5.2f}, {ci[1]:+5.2f}] | "
            f"pooled diff={sub['pooled_diff_pp']:+5.2f}pp [{pci[0]:+5.2f}, {pci[1]:+5.2f}]"
        )

    print("\n=== FAILURE COUNTS (SHARED-14, 2100 CLIPS EACH) ===")
    for m in ("pokka", "mini"):
        print(f"  {m:6s}:", diag["failure_counts"][m]["total"])

    print("\n=== PER-LANGUAGE POKKA VS MINI (ALL vs NO-SEVERE) ===")
    all_l = diag["subsets"]["all_paired"]["by_language"]
    clean_l = diag["subsets"]["no_severe"]["by_language"]
    for lang in SHARED:
        a, c = all_l[lang], clean_l[lang]
        pf = diag["failure_counts"]["pokka"]["by_language"][lang]
        mf = diag["failure_counts"]["mini"]["by_language"][lang]
        print(
            f"  {lang:3s}: ALL P={a['pokka_err_pct']:5.2f}% M={a['mini_err_pct']:5.2f}% ({a['diff_pp']:+5.2f}pp) | "
            f"CLEAN P={c['pokka_err_pct']:5.2f}% M={c['mini_err_pct']:5.2f}% ({c['diff_pp']:+5.2f}pp, drop={c['dropped']:2d}) | "
            f"P_fail={pf} M_fail={mf}"
        )

    print("\n=== TOP 30 WORST POKKA CLIPS VS MINI ===")
    for i, w in enumerate(diag["worst_pokka_vs_mini"][:30], 1):
        print(
            f"{i:2d}. {w['id']} s={w['seed']} {w['metric']} P={w['edits']}/{w['units']} ({w['err_pct']}%) "
            f"vs M={w['rival_edits']}/{w['units']} ({w['rival_err_pct']}%) "
            f"aud={w['audio_s']}s act={w['active_s']}s rms={w['rms']} flags={w['flags']}"
        )
        print(f"    REF : {w['text']}")
        print(f"    POKK: {w['transcript']}")
        print(f"    MINI: {w['rival_transcript']}")


if __name__ == "__main__":
    main()
