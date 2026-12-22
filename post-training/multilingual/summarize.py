"""Aggregate scored clips, bootstrap 95% intervals over prompts, diagnose Pokka vs Mini, and write summary.json."""

from collections import Counter, defaultdict
import os
from pathlib import Path
import sys

import numpy as np
from common import CER, ROOT, SEEDS, SHARED, SUPPORTED, read, write
from score import units

N_BOOT = int(os.getenv("POKKA_BOOTSTRAP", "5000"))
BOOT_SEED = 2026

MACRO_SETS = {
    "all_21": (list(SUPPORTED["pokka"]), ["pokka"]),
    "flagship_7": ([l for l in SUPPORTED["pokka"] if l not in SHARED], ["pokka"]),
    "shared_14": (SHARED, ["pokka", "mini"]),
    "qwen_10": (SUPPORTED["qwen"], ["pokka", "mini", "qwen"]),
    "kokoro_8": (SUPPORTED["kokoro"], ["pokka", "mini", "kokoro"]),
    "qwen_kokoro_7": (sorted(set(SUPPORTED["qwen"]) & set(SUPPORTED["kokoro"])), ["pokka", "mini", "qwen", "kokoro"]),
    "pocket_7": (SUPPORTED["pocket"], ["pokka", "pocket"]),
    "pocket_6": (sorted(set(SUPPORTED["pocket"]) & set(SHARED)), ["pokka", "mini", "qwen", "pocket"]),
    "all_5_models_5": (
        sorted(set(SHARED) & set(SUPPORTED["qwen"]) & set(SUPPORTED["pocket"]) & set(SUPPORTED["kokoro"])),
        ["pokka", "mini", "qwen", "pocket", "kokoro"],
    ),
}


def classify_clip(row):
    """Classify severe failure modes: cap hit, near-silent, repeat, truncation, or excess."""
    lang = row["language"]
    ref = units(row["text"], lang)
    hyp = units(row["transcript"], lang)
    n = 6 if lang in CER else 3

    def spans(seq):
        return Counter(tuple(seq[i : i + n]) for i in range(max(0, len(seq) - n + 1)))

    expected = spans(ref)
    repeated = any(v > max(1, expected[s]) for s, v in spans(hyp).items()) if len(hyp) >= n else False

    rms = row.get("rms", 1.0)
    active_s = row.get("active_s", row.get("audio_s", 1.0))
    audio_s = row.get("audio_s", 0.0)
    cap = bool(row.get("hit_cap", False))
    near_silent = (
        audio_s < 0.25
        or rms < 0.01
        or (active_s < 0.5 and len(ref) >= 4)
        or (len(hyp) == 0 and len(ref) >= 4)
    )
    repeat = (not near_silent) and repeated and len(hyp) >= 1.10 * len(ref)
    trunc = (not near_silent) and len(ref) >= 4 and len(hyp) < 0.65 * len(ref)
    excess = (not near_silent) and len(hyp) > 1.35 * len(ref) and (len(hyp) - len(ref)) >= n
    severe = cap or near_silent or repeat or trunc or excess
    return dict(
        cap=cap,
        near_silent=near_silent,
        repeat=repeat,
        trunc=trunc,
        excess=excess,
        severe=severe,
    )


def _prompt_arrays(rows):
    """Group clip rows by prompt id so bootstrap resamples prompts, never individual seeds."""
    by_prompt = defaultdict(list)
    for r in rows:
        by_prompt[r["id"]].append(r)
    pids = sorted(by_prompt)
    edits_p = np.array([sum(x["edits"] for x in by_prompt[p]) for p in pids], dtype=np.float64)
    units_p = np.array([sum(x["units"] for x in by_prompt[p]) for p in pids], dtype=np.float64)

    def mean_arr(key):
        vals = []
        counts = []
        for p in pids:
            xs = [x[key] for x in by_prompt[p] if x.get(key) is not None and np.isfinite(x[key])]
            vals.append(sum(xs))
            counts.append(len(xs))
        return np.array(vals, dtype=np.float64), np.array(counts, dtype=np.float64)

    utmos_sum, utmos_n = mean_arr("utmos")
    sim_sum, sim_n = mean_arr("sim")
    return pids, edits_p, units_p, utmos_sum, utmos_n, sim_sum, sim_n


def _bootstrap_lang(rows, rng):
    """Bootstrap 95% CIs for pooled error, UTMOS mean, and SIM mean resampling prompts."""
    pids, edits_p, units_p, u_sum, u_n, s_sum, s_n = _prompt_arrays(rows)
    n = len(pids)
    if n == 0:
        return {}
    idx = rng.integers(0, n, size=(N_BOOT, n))
    err = 100.0 * edits_p[idx].sum(axis=1) / np.maximum(units_p[idx].sum(axis=1), 1.0)
    out = {"pooled_error_pct": [round(float(np.percentile(err, 2.5)), 3), round(float(np.percentile(err, 97.5)), 3)]}

    u_den = u_n[idx].sum(axis=1)
    if np.all(u_den > 0):
        u_boot = u_sum[idx].sum(axis=1) / u_den
        out["utmos_mean"] = [round(float(np.percentile(u_boot, 2.5)), 4), round(float(np.percentile(u_boot, 97.5)), 4)]
    else:
        out["utmos_mean"] = None

    s_den = s_n[idx].sum(axis=1)
    if np.all(s_den > 0):
        s_boot = s_sum[idx].sum(axis=1) / s_den
        out["sim_mean"] = [round(float(np.percentile(s_boot, 2.5)), 4), round(float(np.percentile(s_boot, 97.5)), 4)]
    else:
        out["sim_mean"] = None
    return out


def summarize_lang(rows, rng):
    total_edits = sum(r["edits"] for r in rows)
    total_units = sum(r["units"] for r in rows)
    nc_rows = [r for r in rows if not r.get("hit_cap")]
    nc_edits = sum(r["edits"] for r in nc_rows)
    nc_units = sum(r["units"] for r in nc_rows)
    clip_errs = [100.0 * r["edits"] / max(r["units"], 1) for r in rows]
    utmos_vals = [r["utmos"] for r in rows if r.get("utmos") is not None and np.isfinite(r["utmos"])]
    sim_vals = [r["sim"] for r in rows if r.get("sim") is not None and np.isfinite(r["sim"])]

    by_seed = {}
    for seed in sorted(set(r["seed"] for r in rows)):
        srows = [r for r in rows if r["seed"] == seed]
        se = sum(r["edits"] for r in srows)
        su = sum(r["units"] for r in srows)
        su_v = [r["utmos"] for r in srows if r.get("utmos") is not None and np.isfinite(r["utmos"])]
        ss_v = [r["sim"] for r in srows if r.get("sim") is not None and np.isfinite(r["sim"])]
        by_seed[str(seed)] = dict(
            pooled_error_pct=round(100.0 * se / max(su, 1), 3),
            edits=se,
            units=su,
            clips=len(srows),
            hit_cap=sum(1 for r in srows if r.get("hit_cap")),
            utmos_mean=round(float(np.mean(su_v)), 4) if su_v else None,
            sim_mean=round(float(np.mean(ss_v)), 4) if ss_v else None,
        )

    flags = [classify_clip(r) for r in rows]
    audio_total = sum(r.get("audio_s", 0.0) for r in rows)
    gen_total = sum(r.get("gen_s", 0.0) for r in rows)

    return dict(
        metric="CER" if rows[0]["language"] in CER else "WER",
        clips=len(rows),
        prompts=len(set(r["id"] for r in rows)),
        seeds=sorted(set(r["seed"] for r in rows)),
        edits=total_edits,
        units=total_units,
        pooled_error_pct=round(100.0 * total_edits / max(total_units, 1), 3),
        pooled_error_no_cap_pct=round(100.0 * nc_edits / max(nc_units, 1), 3) if nc_units else None,
        median_clip_error_pct=round(float(np.median(clip_errs)), 3),
        utmos_mean=round(float(np.mean(utmos_vals)), 4) if utmos_vals else None,
        utmos_median=round(float(np.median(utmos_vals)), 4) if utmos_vals else None,
        sim_mean=round(float(np.mean(sim_vals)), 4) if sim_vals else None,
        sim_median=round(float(np.median(sim_vals)), 4) if sim_vals else None,
        hit_cap=sum(1 for f in flags if f["cap"]),
        near_silent=sum(1 for f in flags if f["near_silent"]),
        repeat=sum(1 for f in flags if f["repeat"]),
        trunc=sum(1 for f in flags if f["trunc"]),
        excess=sum(1 for f in flags if f["excess"]),
        severe=sum(1 for f in flags if f["severe"]),
        audio_s_mean=round(audio_total / max(len(rows), 1), 3),
        rtf_speed=round(audio_total / max(gen_total, 1e-6), 2),
        by_seed=by_seed,
        bootstrap_95=_bootstrap_lang(rows, rng),
    )


def summarize_macro(data, model, langs, rng):
    """Macro average over langs with prompt-stratified bootstrap 95% CIs."""
    if not all(l in data.get(model, {}) for l in langs):
        return None
    per_lang_arrays = {}
    err_vals, nc_err_vals, u_vals, s_vals = [], [], [], []
    caps = 0
    clips = 0
    for lang in langs:
        rows = data[model][lang]
        pids, ep, up, us, un, ss, sn = _prompt_arrays(rows)
        per_lang_arrays[lang] = (len(pids), ep, up, us, un, ss, sn)
        err_vals.append(100.0 * ep.sum() / max(up.sum(), 1.0))
        nc_rows = [r for r in rows if not r.get("hit_cap")]
        nc_err_vals.append(
            100.0 * sum(r["edits"] for r in nc_rows) / max(sum(r["units"] for r in nc_rows), 1)
        )
        if un.sum() > 0:
            u_vals.append(us.sum() / un.sum())
        if sn.sum() > 0:
            s_vals.append(ss.sum() / sn.sum())
        caps += sum(1 for r in rows if r.get("hit_cap"))
        clips += len(rows)

    boot_err = np.zeros(N_BOOT, dtype=np.float64)
    boot_u = np.zeros(N_BOOT, dtype=np.float64)
    boot_s = np.zeros(N_BOOT, dtype=np.float64)
    has_u = len(u_vals) == len(langs)
    has_s = len(s_vals) == len(langs)

    for lang in langs:
        n, ep, up, us, un, ss, sn = per_lang_arrays[lang]
        idx = rng.integers(0, n, size=(N_BOOT, n))
        boot_err += 100.0 * ep[idx].sum(axis=1) / np.maximum(up[idx].sum(axis=1), 1.0)
        if has_u:
            boot_u += us[idx].sum(axis=1) / np.maximum(un[idx].sum(axis=1), 1.0)
        if has_s:
            boot_s += ss[idx].sum(axis=1) / np.maximum(sn[idx].sum(axis=1), 1.0)

    k = float(len(langs))
    boot_err /= k
    boot_u /= k
    boot_s /= k

    # Per-seed macro pooled error
    common_seeds = sorted(
        set.intersection(*(set(r["seed"] for r in data[model][l]) for l in langs))
    )
    by_seed = {}
    for seed in common_seeds:
        serrs = []
        scaps = 0
        for lang in langs:
            srows = [r for r in data[model][lang] if r["seed"] == seed]
            serrs.append(100.0 * sum(r["edits"] for r in srows) / max(sum(r["units"] for r in srows), 1))
            scaps += sum(1 for r in srows if r.get("hit_cap"))
        by_seed[str(seed)] = dict(macro_error_pct=round(float(np.mean(serrs)), 3), hit_cap=scaps)

    return dict(
        languages=langs,
        clips=clips,
        hit_cap=caps,
        macro_error_pct=round(float(np.mean(err_vals)), 3),
        macro_error_no_cap_pct=round(float(np.mean(nc_err_vals)), 3),
        utmos_macro=round(float(np.mean(u_vals)), 4) if has_u else None,
        sim_macro=round(float(np.mean(s_vals)), 4) if has_s else None,
        by_seed=by_seed,
        bootstrap_95=dict(
            macro_error_pct=[round(float(np.percentile(boot_err, 2.5)), 3), round(float(np.percentile(boot_err, 97.5)), 3)],
            utmos_macro=[round(float(np.percentile(boot_u, 2.5)), 4), round(float(np.percentile(boot_u, 97.5)), 4)] if has_u else None,
            sim_macro=[round(float(np.percentile(boot_s, 2.5)), 4), round(float(np.percentile(boot_s, 97.5)), 4)] if has_s else None,
        ),
    )


def diagnose_pokka_vs_mini(data, rng):
    """Paired prompt-level diagnosis of Pokka vs Pokka Mini across Shared-14."""
    if not (all(l in data.get("pokka", {}) for l in SHARED) and all(l in data.get("mini", {}) for l in SHARED)):
        return None

    # Pair by (lang, prompt_id, seed)
    pairs_by_lang = {}
    for lang in SHARED:
        pmap = {(r["id"], r["seed"]): (r, classify_clip(r)) for r in data["pokka"][lang]}
        mmap = {(r["id"], r["seed"]): (r, classify_clip(r)) for r in data["mini"][lang]}
        keys = sorted(set(pmap) & set(mmap))
        pairs_by_lang[lang] = [(pmap[k], mmap[k]) for k in keys]

    def eval_subset(name, keep_fn):
        """keep_fn(pf, mf) -> bool for a pair (pokka_flags, mini_flags)."""
        lang_stats = {}
        pokka_errs, mini_errs, diffs = [], [], []
        p_u_all, m_u_all, p_s_all, m_s_all = [], [], [], []
        total_pairs = 0
        kept_pairs = 0
        boot_p = np.zeros(N_BOOT, dtype=np.float64)
        boot_m = np.zeros(N_BOOT, dtype=np.float64)
        boot_d = np.zeros(N_BOOT, dtype=np.float64)
        boot_p_pooled_e = np.zeros(N_BOOT, dtype=np.float64)
        boot_m_pooled_e = np.zeros(N_BOOT, dtype=np.float64)
        boot_pooled_u = np.zeros(N_BOOT, dtype=np.float64)

        for lang in SHARED:
            pairs = pairs_by_lang[lang]
            total_pairs += len(pairs)
            by_pid = defaultdict(list)
            for (pr, pf), (mr, mf) in pairs:
                by_pid[pr["id"]].append((pr, pf, mr, mf))
            pids = sorted(by_pid)
            pe_arr = np.zeros(len(pids), dtype=np.float64)
            me_arr = np.zeros(len(pids), dtype=np.float64)
            u_arr = np.zeros(len(pids), dtype=np.float64)
            k_lang = 0
            pu_l, mu_l, ps_l, ms_l = [], [], [], []
            for idx_p, pid in enumerate(pids):
                for pr, pf, mr, mf in by_pid[pid]:
                    if not keep_fn(pf, mf):
                        continue
                    k_lang += 1
                    pe_arr[idx_p] += pr["edits"]
                    me_arr[idx_p] += mr["edits"]
                    u_arr[idx_p] += pr["units"]
                    if pr.get("utmos") is not None and mr.get("utmos") is not None:
                        pu_l.append(pr["utmos"])
                        mu_l.append(mr["utmos"])
                    if pr.get("sim") is not None and mr.get("sim") is not None:
                        ps_l.append(pr["sim"])
                        ms_l.append(mr["sim"])
            kept_pairs += k_lang
            p_err = 100.0 * pe_arr.sum() / max(u_arr.sum(), 1.0)
            m_err = 100.0 * me_arr.sum() / max(u_arr.sum(), 1.0)
            pokka_errs.append(p_err)
            mini_errs.append(m_err)
            diffs.append(p_err - m_err)
            if pu_l:
                p_u_all.append(float(np.mean(pu_l)))
                m_u_all.append(float(np.mean(mu_l)))
            if ps_l:
                p_s_all.append(float(np.mean(ps_l)))
                m_s_all.append(float(np.mean(ms_l)))

            # Paired prompt bootstrap within this language
            bidx = rng.integers(0, len(pids), size=(N_BOOT, len(pids)))
            pe_b = pe_arr[bidx].sum(axis=1)
            me_b = me_arr[bidx].sum(axis=1)
            u_b = np.maximum(u_arr[bidx].sum(axis=1), 1.0)
            p_b = 100.0 * pe_b / u_b
            m_b = 100.0 * me_b / u_b
            d_b = p_b - m_b
            boot_p += p_b
            boot_m += m_b
            boot_d += d_b
            boot_p_pooled_e += pe_b
            boot_m_pooled_e += me_b
            boot_pooled_u += u_arr[bidx].sum(axis=1)

            lang_stats[lang] = dict(
                kept=k_lang,
                dropped=len(pairs) - k_lang,
                pokka_err_pct=round(p_err, 3),
                mini_err_pct=round(m_err, 3),
                diff_pp=round(p_err - m_err, 3),
                diff_95=[round(float(np.percentile(d_b, 2.5)), 3), round(float(np.percentile(d_b, 97.5)), 3)],
            )

        k = float(len(SHARED))
        boot_p /= k
        boot_m /= k
        boot_d /= k
        pooled_p = 100.0 * boot_p_pooled_e / np.maximum(boot_pooled_u, 1.0)
        pooled_m = 100.0 * boot_m_pooled_e / np.maximum(boot_pooled_u, 1.0)
        pooled_d = pooled_p - pooled_m

        all_pe = sum(
            pr["edits"]
            for l in SHARED
            for (pr, pf), (mr, mf) in pairs_by_lang[l]
            if keep_fn(pf, mf)
        )
        all_me = sum(
            mr["edits"]
            for l in SHARED
            for (pr, pf), (mr, mf) in pairs_by_lang[l]
            if keep_fn(pf, mf)
        )
        all_u = sum(
            pr["units"]
            for l in SHARED
            for (pr, pf), (mr, mf) in pairs_by_lang[l]
            if keep_fn(pf, mf)
        )

        return dict(
            subset=name,
            total_pairs=total_pairs,
            kept_pairs=kept_pairs,
            dropped_pairs=total_pairs - kept_pairs,
            pokka_macro_err_pct=round(float(np.mean(pokka_errs)), 3),
            mini_macro_err_pct=round(float(np.mean(mini_errs)), 3),
            macro_diff_pp=round(float(np.mean(diffs)), 3),
            macro_diff_95=[round(float(np.percentile(boot_d, 2.5)), 3), round(float(np.percentile(boot_d, 97.5)), 3)],
            pokka_pooled_err_pct=round(100.0 * all_pe / max(all_u, 1), 3),
            mini_pooled_err_pct=round(100.0 * all_me / max(all_u, 1), 3),
            pooled_diff_pp=round(100.0 * (all_pe - all_me) / max(all_u, 1), 3),
            pooled_diff_95=[round(float(np.percentile(pooled_d, 2.5)), 3), round(float(np.percentile(pooled_d, 97.5)), 3)],
            pokka_utmos_macro=round(float(np.mean(p_u_all)), 4) if p_u_all else None,
            mini_utmos_macro=round(float(np.mean(m_u_all)), 4) if m_u_all else None,
            pokka_sim_macro=round(float(np.mean(p_s_all)), 4) if p_s_all else None,
            mini_sim_macro=round(float(np.mean(m_s_all)), 4) if m_s_all else None,
            by_language=lang_stats,
        )

    subsets = {
        "all_paired": eval_subset("all_paired", lambda pf, mf: True),
        "no_cap": eval_subset("no_cap", lambda pf, mf: not (pf["cap"] or mf["cap"])),
        "no_cap_or_silent": eval_subset(
            "no_cap_or_silent", lambda pf, mf: not (pf["cap"] or mf["cap"] or pf["near_silent"] or mf["near_silent"])
        ),
        "no_severe": eval_subset("no_severe", lambda pf, mf: not (pf["severe"] or mf["severe"])),
    }

    # Failure counts per model across Shared-14
    failure_counts = {}
    for model in ("pokka", "mini"):
        c = Counter()
        by_l = {}
        for lang in SHARED:
            lc = Counter()
            for r in data[model][lang]:
                f = classify_clip(r)
                for k, v in f.items():
                    if v:
                        c[k] += 1
                        lc[k] += 1
            by_l[lang] = dict(lc)
        failure_counts[model] = dict(total=dict(c), by_language=by_l)

    # Worst clips for inspection (sorted by excess edits vs paired rival, and by absolute edits)
    worst_pokka = []
    worst_mini = []
    for lang in SHARED:
        for (pr, pf), (mr, mf) in pairs_by_lang[lang]:
            def pack(r, f, rival):
                return dict(
                    id=r["id"],
                    language=lang,
                    seed=r["seed"],
                    metric="CER" if lang in CER else "WER",
                    edits=r["edits"],
                    units=r["units"],
                    err_pct=round(100.0 * r["edits"] / max(r["units"], 1), 2),
                    rival_edits=rival["edits"],
                    rival_err_pct=round(100.0 * rival["edits"] / max(rival["units"], 1), 2),
                    audio_s=round(r.get("audio_s", 0.0), 2),
                    active_s=r.get("active_s"),
                    rms=r.get("rms"),
                    utmos=round(r["utmos"], 3) if r.get("utmos") is not None else None,
                    flags=[k for k, v in f.items() if v and k != "severe"],
                    text=r["text"],
                    transcript=r["transcript"],
                    rival_transcript=rival["transcript"],
                )
            if pr["edits"] > 0:
                worst_pokka.append(pack(pr, pf, mr))
            if mr["edits"] > 0:
                worst_mini.append(pack(mr, mf, pr))

    worst_pokka.sort(key=lambda x: (x["edits"] - x["rival_edits"], x["edits"]), reverse=True)
    worst_mini.sort(key=lambda x: (x["edits"] - x["rival_edits"], x["edits"]), reverse=True)

    return dict(
        subsets=subsets,
        failure_counts=failure_counts,
        worst_pokka_vs_mini=worst_pokka[:40],
        worst_mini_vs_pokka=worst_mini[:25],
    )


def main():
    rng = np.random.default_rng(BOOT_SEED)
    data = defaultdict(lambda: defaultdict(list))
    for path in sorted(ROOT.glob("*/*/*/scored.json")):
        lang = path.parent.name
        model = path.parent.parent.parent.name
        rows = read(path)
        data[model][lang].extend(rows)

    models_out = {}
    for model in sorted(data):
        models_out[model] = {}
        for lang in sorted(data[model]):
            models_out[model][lang] = summarize_lang(data[model][lang], rng)

    macros_out = {}
    for set_name, (langs, set_models) in MACRO_SETS.items():
        group = {}
        for model in set_models:
            res = summarize_macro(data, model, langs, rng)
            if res is not None:
                group[model] = res
        if group:
            macros_out[set_name] = group

    summary = dict(
        root=str(ROOT.resolve()),
        bootstrap_resamples=N_BOOT,
        bootstrap_unit="prompt",
        models=models_out,
        macros=macros_out,
        pokka_vs_mini=diagnose_pokka_vs_mini(data, rng),
    )
    out_path = ROOT / "summary.json"
    write(out_path, summary)
    print(f"Wrote {out_path}")

    # Compact console overview
    for set_name, group in macros_out.items():
        print(f"\n=== Macro: {set_name} ===")
        for m, v in group.items():
            ci = v["bootstrap_95"]["macro_error_pct"]
            print(
                f"  {m:7s}: err={v['macro_error_pct']:5.2f}% [{ci[0]:.2f}, {ci[1]:.2f}]  "
                f"UTMOS={v['utmos_macro']}  SIM={v['sim_macro']}  caps={v['hit_cap']} (n={v['clips']})"
            )


if __name__ == "__main__":
    main()
