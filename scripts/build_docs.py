"""Generate docs/results.md, docs/faq.md and the note's text (note/text.tex, for note/g10_note.tex) from the results
files. Every number in them comes from the values built here, and `--check` re-renders and compares, so a document can
never disagree with the results it quotes.

    python scripts/build_docs.py            # write the files
    python scripts/build_docs.py --check    # exit 1 if a written file differs from a fresh render
"""
import datetime as dt
import json
import re
import sys
import textwrap
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
FULL = ROOT / "results" / "full"
USD_K = 100 / 1e3
WRAP = 118


def load(rel):
    p = ROOT / rel
    return json.loads(p.read_text()) if p.exists() else None


def usd_k(x):
    return f"{x * USD_K:,.1f}"


def decimals(se):
    """Decimals that show the standard error to two significant figures, at least one."""
    return max(1, 1 - int(np.floor(np.log10(se)))) if se > 0 else 1


def pair_k(mean_k, se_k, signed=False):
    """Mean and SE in thousand USD, with decimals set by the SE (C8's difference is a fraction of a dollar)."""
    d = decimals(se_k)
    return f"{mean_k:{'+' if signed else ''},.{d}f}", f"{se_k:,.{d}f}"


def tex_num(r):
    """Mean +- SE in thousand USD a day, LaTeX, signed."""
    m, se = pair_k(r["mean_usd_k"], r["se_usd_k"], signed=True)
    return f"${m}\\pm{se}$".replace(",", "{,}")


def tex_p(p):
    return "$p<0.001$" if p < 1e-3 else f"$p={p:.2g}$"


def tex_verdict(r):
    if r is None:
        return "not run"
    if r.get("invalid"):
        return f"invalid (P\\&L not finite on {r['nonfinite_days']} of {r['n_days']} days)"
    if r.get("beats"):
        return f"{tex_num(r)} thousand USD a day ({tex_p(r['p'])}, survives Holm's correction)"
    if r.get("holm_reject_at_5pct"):
        return f"{tex_num(r)} thousand USD a day, a loss ({tex_p(r['p'])}, survives Holm's correction)"
    return f"{tex_num(r)} thousand USD a day, no detectable difference ({tex_p(r['p'])})"


def tex_brief(r):
    """The note's short form; Table 1 carries p and the verdict."""
    if r is None:
        return "not run"
    if r.get("invalid"):
        return "invalid (the policy's P\\&L diverged)"
    if r.get("beats"):
        return f"{tex_num(r)} thousand USD a day"
    if r.get("holm_reject_at_5pct"):
        return f"{tex_num(r)} thousand USD a day, a loss"
    return f"{tex_num(r)} thousand USD a day, not significant"


TABLE_ROWS =(("C1", "multi-currency risk against each currency alone"),
              ("C2", "optimal skew and hedging against back-to-back"),
              ("C3", "each tier's adverse selection priced, against not"),
              ("C4", "symmetric last look (100\\,ms) against none"),
              ("C5", "last-look tolerance optimised against fixed (reputation world)"),
              ("C6", "impact-aware hedging against impact-blind"),
              ("C7", "client toxicity learnt, flagged fills hedged at once, against C3"),
              ("C8", "quotes from the Hawkes state against C3"),
              ("C9", "the desk's own fills as a signal against C3"),
              ("C10", "hit-ratio targeting against C3 (win-ratio world)"),
              ("C11", "walk-forward search over C3's residuals against C3"))


# the second family (docs/prereg.md, "Second family"): the papers' methods in full, Holm within the family
FULL_ROWS = (("F8", "Volterra-Riccati quotes (2608.02002, eq.~32) against C3"),
             ("F8b", "the same, state feedback and covariance correction (eq.~44)"),
             ("F1", "C1 under a seasonal covariance forecast"),
             ("F1s", "seasonal forecast against pooled, multi-currency"),
             ("F6", "C6 by the numerical HJB (2601.13421, eq.~11)"),
             ("F5", "C5 by the HJB quote, tolerance and reputation value"),
             ("F9", "broker hedging on filtered informed flow (2401.05257)"),
             ("F7", "optimal unwind of filtered toxic inflow (2407.04510)"),
             ("F11", "PPO with a Hawkes-structured network (2610.16524)"))
FULL_IDS = tuple(cid for cid, _ in FULL_ROWS)


def tex_rows(comps, table_rows):
    rows = []
    for cid, label in table_rows:
        r = comps.get(cid)
        if r is None or r.get("invalid"):
            what = "not run" if r is None else "invalid: P\\&L diverged"
            rows.append(f"{cid} & {label} & \\multicolumn{{3}}{{c}}{{{what}}} \\\\")
            continue
        sign = "" if r["mean"] < 0 else "\\phantom{-}"
        m, se = pair_k(r["mean_usd_k"], r["se_usd_k"])
        num = f"${sign}{m}\\pm{se}$".replace(",", "{,}")
        verdict = "A beats B" if r.get("beats") else ("B beats A" if r.get("holm_reject_at_5pct") else "--")
        rows.append(f"{cid} & {label} & {num} & {tex_p(r['p'])} & {verdict} \\\\")
    return rows


def tex_table(comps, table_rows=TABLE_ROWS):
    rows = tex_rows(comps, table_rows)
    return ("\\begin{tabular}{@{}llccl@{}}\\toprule\n & comparison, A against B & thousand USD a day & $p$ & Holm \\\\"
            "\\midrule\n" + "\n".join(rows) + "\n\\bottomrule\\end{tabular}")


def verdict_values(v, comps, ids):
    """The verdict phrases of the comparisons `ids` in `comps` (one Holm family)."""
    for cid in ids:
        r = comps.get(cid)
        v[f"{cid}_tex"] = tex_verdict(r)
        v[f"{cid}_brief"] = tex_brief(r)
        v[f"{cid}_num"] = tex_num(r) if r and not r.get("invalid") else "n/a"
        if r is None:
            v[cid] = "not run"
            v[f"{cid}_short"] = "not run"
            continue
        if r.get("invalid"):
            v[cid] = f"invalid: the policy's P&L is not finite on {r['nonfinite_days']} of {r['n_days']} days"
            v[f"{cid}_short"] = "invalid (diverged)"
            continue
        m, se = pair_k(r["mean"] * USD_K, r["se"] * USD_K)
        if r.get("beats"):
            v[cid] = f"better by {m} ± {se} thousand USD a day (p {r['p']:.1g}, survives Holm's correction)"
            v[f"{cid}_short"] = f"+{m} ± {se}k a day"
        elif r.get("holm_reject_at_5pct"):
            v[cid] = f"worse by {pair_k(-r['mean'] * USD_K, r['se'] * USD_K)[0]} ± {se} thousand USD a day (p {r['p']:.1g})"
            v[f"{cid}_short"] = f"{m} ± {se}k a day"
        else:
            v[cid] = f"no detectable difference ({m} ± {se} thousand USD a day, p {r['p']:.2g})"
            v[f"{cid}_short"] = f"{m} ± {se}k a day, not significant"


def p_text(p):
    """p to two significant figures; above 0.99 as such (two figures would print 1)."""
    return "p > 0.99" if p > 0.99 else f"p {p:.2g}"


def ctx(r):
    """A comparison outside Holm's correction: signed mean ± SE in thousand USD a day, and p (the mean and SE in
    scientific notation where the SE is below a tenth of a dollar; a mean that rounds to zero unsigned)."""
    if not isinstance(r, dict):
        return "not run"
    if r.get("invalid"):
        return "invalid (the policy's P&L diverged)"
    if 0 < r["se_usd_k"] < 1e-4:
        m, se = f"{r['mean_usd_k']:+.1e}", f"{r['se_usd_k']:.1e}"
    else:
        m, se = pair_k(r["mean_usd_k"], r["se_usd_k"], signed=True)
        if m.lstrip("+-").strip("0.,") == "":
            m = m.lstrip("+-")
    return f"{m} ± {se} thousand USD a day ({p_text(r['p'])})"


def pct(x):
    """A percentage to one decimal, or to two significant figures below 1%."""
    return f"{x:.1f}%" if abs(x) >= 1 else f"{x:.2g}%"


def comparisons_of(folder, family="comparisons"):
    return (load(f"results/full/{folder}/comparisons.json") or {}).get(family, {})


def wrap_items(items, first="- ", rest="  "):
    return "\n".join(textwrap.fill(x, WRAP, initial_indent=first, subsequent_indent=rest) for x in items)


def second_family(v):
    """README's bullets and the FAQ's paragraph for the second family, from the values already in `v`."""
    items = [
        f"Volterra-Riccati quoting along each tier's Hawkes forecast (arXiv:2608.02002, eq. 32) against C3 (F8): "
        f"{v['F8']}. With the paper's state feedback and covariance correction (eq. 44, F8b): {v['F8b']}; outside "
        f"Holm's correction, state feedback alone (eq. 42) against C3 {v['F8b_sf']}, the correction alone "
        f"{v['F8b_noise']}.",
        f"C1 under a seasonal covariance forecast (HAR-RV daily levels, an FFF intraday pattern with event dummies, "
        f"hourly correlations; time-dependent Riccati coefficients; gamma {v['gamma_f1']}), multi-currency against "
        f"single-currency (F1): {v['F1']}. The seasonal multi-currency rule against the first family's on the pooled "
        f"forecast (F1s): {v['F1s']}.",
        f"C6 by arXiv:2601.13421's HJB (eq. 11) solved numerically for each currency with the exact quote and execution "
        f"Hamiltonians, gamma {v['gamma_f6']} (F6): {v['F6']}; the blind numerical rule against the first family's "
        f"impact-blind closed form {v['F6_ctx']} (outside Holm's correction).",
        f"C5 with each last-look request's quote and tolerance from arXiv:2603.07752's joint optimum and each tier's "
        f"reputation value (F5): {v['F5']}.",
        f"arXiv:2401.05257's broker rule, hedging on a Kalman-Bucy filter of the informed flow, against C3 (F9): "
        f"{v['F9']}.",
        f"arXiv:2407.04510's optimal unwind of each currency's filtered inflow toxicity (terminal penalty "
        f"{v['alpha_f7']}) against C3 (F7): {v['F7']}.",
        f"PPO with arXiv:2610.16524's Hawkes-Structured Network setting two residuals of C3's quote, trained "
        f"walk-forward, against C3 (F11): {v['F11']}{v['f11_train']}.",
    ]
    explo = []
    if v.get("micro"):
        explo.append(v["micro"])
    if v.get("grid"):
        explo.append(v["grid"])
    if explo:
        items.append("Exploratory, outside Holm's correction: " + " ".join(explo))
    return wrap_items(items)


def april_baseline(days):
    """C2-C4 of the primary run on `days` (the grid runs' days), on the 100 ms grid."""
    import pandas as pd
    sys.path.insert(0, str(ROOT))
    from g10desk import analysis
    p = FULL / "apr-jun" / "runs.parquet"
    if not p.exists() or not days:
        return "n/a on the 100 ms grid"
    runs = pd.read_parquet(p)
    c = analysis.analyse(runs[runs["day"].isin(days)])
    return "on the 100 ms grid: " + ", ".join(f"{cid} {ctx(c.get(cid))}" for cid in ("C2", "C3", "C4"))


def second_family_values(v):
    """The second family's context comparisons, settings and exploratory results."""
    f8b = comparisons_of("f8b-state-feedback", "context")
    v["F8b_sf"] = ctx(f8b.get("F8b decomposition: state feedback alone (eq. 42)"))
    v["F8b_noise"] = ctx(f8b.get("F8b decomposition: covariance correction alone"))
    f6 = comparisons_of("f6-numerical", "context")
    v["F6_ctx"] = ctx(f6.get("F6 context: per-currency numerical rule vs the multi-currency closed form, both "
                             "impact-blind"))
    for key, rel, field in (("gamma_f1", "f1-seasonal/gamma_seasonal.json", "gamma"),
                            ("gamma_f6", "f6-numerical/gamma_f6.json", "gamma"),
                            ("alpha_f7", "f7-unwind/alpha_f7.json", "alpha")):
        x = load(f"results/full/{rel}")
        v[key] = f"{x[field]:.3g}" if x else "n/a"
    months = []                                    # F11's training: mean episode reward, first and last ten updates
    for f in sorted((FULL / "f11-hsn" / "cache").glob("f11_*.npz")):
        r = np.load(f)["rewards"] * USD_K
        months.append(f"{f.stem[4:]} {r[:10].mean():,.1f} to {r[-10:].mean():,.1f}")
    v["f11_train"] = ("; its mean episode reward (thousand USD) over the first and last ten of its 100 updates: "
                      + ", ".join(months)) if months and v["F11"] != "not run" else ""
    m4 = load("results/full/acceptance_m4_full.json")
    if m4:
        for key in ("seasonal", "pooled"):
            r = m4["results"][key]
            k = key[0]
            v[f"mzh_{k}"] = f"{r['hourly']['equal weight']['slope']:.2f}"
            v[f"mzh_{k}_se"] = f"{r['hourly']['equal weight']['slope_se']:.2f}"
            v[f"mzd_{k}"] = f"{r['daily']['equal weight']['slope']:.2f}"
            v[f"mzd_{k}_se"] = f"{r['daily']['equal weight']['slope_se']:.2f}"
    micro = load("results/micro/microprice_EURUSD.json")
    if micro:
        oos = micro["out_of_sample"]
        r2 = {h: oos[h]["r2_micro_vs_mid"] * 100 for h in ("60", "300", "600")}
        w = {h: (1 - oos[h]["mse"]["weighted mid"] / oos[h]["mse"]["mid"]) * 100 for h in ("60", "600")}
        v["micro"] = (f"Stoikov's micro-price on Dukascopy's EURUSD top of book, fitted on {len(micro['fit_days'])} "
                      f"days and tested on the next {len(micro['test_days'])}, explains {pct(r2['60'])}, "
                      f"{pct(r2['300'])} and {pct(r2['600'])} of the mean squared mid move 1, 5 and 10 minutes ahead "
                      f"(the size-weighted mid: {pct(w['60'])} and {pct(w['600'])} at 1 and 10 minutes).")
        r = comparisons_of("micro-desk", "context").get("Micro-price exploratory: C3 quoting EURUSD around the "
                                                         "micro-price")
        if r:
            v["micro"] += (f" Quoting each EURUSD request around it, against C3 on the {r['n_days']} test days with "
                           f"simulated client flow: {ctx(r)}.")
    grid, days = [], None
    for folder, lat in (("grid10-lat100", "100"), ("grid10-lat10", "10")):
        res = load(f"results/full/{folder}/comparisons.json")
        if res:
            days = days or res.get("days")
            c = res.get("comparisons", {})
            grid.append(f"with the desk's latency at {lat} ms: "
                        + ", ".join(f"{cid} {ctx(c.get(cid))}" for cid in ("C2", "C3", "C4")))
    if grid:
        v["grid"] = (f"The first family's comparisons on {len(days)} of April's evaluation days on a 10 ms grid "
                     "with simulated client flow, "
                     + "; ".join(grid) + f"; {april_baseline(days)}.")


THIRD_IDS = ("I1", "I2", "I3")


def scaled(r, scale=USD_K, signed=True):
    """(mean, SE) of a result in bp USD m (or counts with scale 1), formatted by the SE."""
    return pair_k(r["mean"] * scale, r["se"] * scale, signed=signed)


def risk_values(v):
    """The risk layer (docs/prereg.md, 15:45 UTC note): R1-R3 under Holm, each part alone as context."""
    r = load("results/full/r-dec-mar/comparisons.json")
    if not r:
        return
    risk, parts = r["risk"], r["risk_parts"]
    v["r_days"] = str(r["n_days"])
    held = lambda x: "survives Holm's correction" if x.get("holm_reject_at_5pct") else "no detectable difference"
    x = risk.get("R1")
    if x and not x.get("invalid"):
        m, se = scaled(x)
        v["R1"] = f"{m} ± {se} thousand USD a day (p {x['p']:.2g}, {held(x)})"
    x = risk.get("R2")
    if x and not x.get("invalid"):
        m, se = scaled(x, signed=False)
        word = "lower" if x["mean"] < 0 else "higher"
        v["R2"] = f"{word} by {m.lstrip('-')} ± {se} thousand USD (p {x['p']:.2g}, {held(x)})"
    x = risk.get("R3")
    if x and not x.get("invalid"):
        m, se = scaled(x, scale=1.0)
        v["R3"] = f"{m} ± {se} a day (p {x['p']:.2g}, {held(x)})"
    for key, name in (("mkt", "C3, market scaling only"), ("dd", "C3, drawdown control only"),
                      ("cap", "C3, position caps only")):
        for metric, tag in (("total", "pnl"), ("max_drawdown", "dd")):
            x = parts.get(f"{name}: {metric}")
            if x and not x.get("invalid"):
                m, se = scaled(x)
                v[f"r_{key}_{tag}"] = f"{m} ± {se} (p {x['p']:.2g})"


def frontier_values(v):
    """The third family's risk-return frontier (post hoc context): the impact-aware rule's P&L at C3's risk, C3's
    curve's highest P&L against its registered operating point."""
    f = load("results/full/frontier.json")
    if not f:
        return
    for part, tag in (("primary", "p"), ("secondary", "s")):
        x = f[part]
        lo, hi = x["bootstrap_95_usd_k"]
        d = x["impact_aware_minus_c3_at_c3_risk_usd_k"]
        v[f"front_{tag}"] = f"{abs(d):.1f} thousand USD a day {'less' if d < 0 else 'more'} than C3"
        v[f"front_{tag}_ci"] = f"{lo:+.1f} to {hi:+.1f}"
        c3 = x["c3_at_registered_gamma"]
        v[f"front_{tag}_gamma"] = f"{x['gamma_c3_registered_rule']:.3g}"
        v[f"front_{tag}_pnl"], v[f"front_{tag}_risk"] = f"{c3['pnl_usd_k']:,.1f}", f"{c3['risk_1h_usd_k']:.1f}"
        curve = x["curves"]["C3"]
        best = max(curve, key=lambda c: c["pnl_usd_k"])
        edge = best["gamma"] in (min(c["gamma"] for c in curve), max(c["gamma"] for c in curve))
        v[f"front_{tag}_best_gamma"] = f"{best['gamma']:g}" + (" (the grid's edge)" if edge else "")
        v[f"front_{tag}_best_pnl"], v[f"front_{tag}_best_risk"] = f"{best['pnl_usd_k']:,.1f}", f"{best['risk_1h_usd_k']:.1f}"
        v[f"front_{tag}_days"] = str(x["days"])


def stress_values(v):
    """The stress days (docs/prereg.md, 11:49 UTC note): each on its own, the mean over 4 streams and their SE."""
    s = load("results/full/stress/stress.json")
    if not s:
        return
    days = s["days"]
    one = lambda r: "{} ± {}".format(*pair_k(r["mean_usd_k"], r["seed_se_usd_k"], signed=True))
    snb = days.get("2015-01-15")
    if snb:
        v["st_snb_c4"], v["st_snb_c2"] = one(snb["comparisons"]["C4"]), one(snb["comparisons"]["C2"])
        for src in ("dukascopy", "histdata"):
            lay = snb["risk_layer"].get(src, {}).get("C3 with the risk layer")
            if lay:
                v[f"st_snb_layer_{src}"] = (f"{one(lay['total'])} in P&L and {one(lay['max_drawdown'])} in the day's "
                                            "largest drawdown")
    apr = [d for d in days if d.startswith("2025-04")]
    if apr:
        c4 = [days[d]["comparisons"]["C4"]["mean_usd_k"] for d in apr]
        c2 = [days[d]["comparisons"]["C2"]["mean_usd_k"] for d in apr]
        v["st_apr_n"] = str(len(apr))
        v["st_apr_c4"] = f"{min(c4):+,.0f} to {max(c4):+,.0f}"
        v["st_apr_c2"] = f"{min(c2):+,.0f} to {max(c2):+,.0f}"
        lay = [days[d]["risk_layer"]["histdata"]["C3 with the risk layer"]["total"]["mean_usd_k"] for d in apr]
        v["st_apr_layer"] = f"{min(lay):+,.0f} to {max(lay):+,.0f}"
    gbp = days.get("2016-10-07")
    if gbp:
        v["st_gbp_c4"] = one(gbp["comparisons"]["C4"])
    top = [d for d, x in days.items()
           if max(x["comparisons"], key=lambda c: x["comparisons"][c]["mean_usd_k"]) == "C4"]
    v["st_c4_top"] = f"{len(top)} of the {len(days)} days"
    others = [dt.date.fromisoformat(d) for d in days if d not in top]
    v["st_c4_not"] = (" (not on " + ", ".join(f"{d.day} {d:%B %Y}" for d in others) + ")") if others else ""
    v["st_n"] = str(len(days))
    v["st_gamma"] = f"{s['gamma']:.3g}"


def third_family(v):
    """README's bullets and the FAQ's paragraph for the third family, its frontier, the risk layer and the stress
    days."""
    items = [
        f"The frontier as one policy (I1): arXiv:2601.13421's impact-aware hedging carried to every currency at once "
        f"with arXiv:2603.07752's fair last look, against C3, on {v['i_days']} days no comparison had used (10 Dec 2025-"
        f"31 Mar 2026), in a world with the desk's own transient impact and the tiers' reputation feedback, each policy "
        f"at its own gamma for 80% internalisation: {v['I1']}. Impact-aware hedging alone (I2): {v['I2']}; the fair last "
        f"look alone (I3): {v['I3']}. Holm's correction over the {v['n_third']}.",
        f"Its parts (context): the fair last look on the impact-aware rule {v['i_ll_part']}; impact-aware hedging under "
        f"the fair last look {v['i_hedge_part']}. At the same internalisation the impact-aware rule ran at gamma "
        f"{v['i_gamma_lq']} against C3's {v['i_gamma_c3']} and carried {v['i_risk_lq']} thousand USD of 1-hour risk "
        f"against {v['i_risk_c3']}. On the secondary days (1 Jul-23 Oct 2026, whole-second stamps, outside Holm's "
        f"correction) I2 is {v['I2_sec']}.",
        f"The risk-return frontier (post hoc, context): at C3's 1-hour risk the impact-aware rule earns "
        f"{v['front_p']} on the primary days (95% bootstrap interval of the difference {v['front_p_ci']}) and "
        f"{v['front_s']} on the secondary ({v['front_s_ci']}). C3's own P&L is highest at gamma "
        f"{v['front_p_best_gamma']} on the primary days ({v['front_p_best_pnl']} thousand USD a day at "
        f"{v['front_p_best_risk']} thousand of risk, against {v['front_p_pnl']} at {v['front_p_risk']} at its "
        f"registered gamma {v['front_p_gamma']}), but at gamma {v['front_s_best_gamma']} on the secondary days "
        f"({v['front_s_best_pnl']} against {v['front_s_pnl']} at gamma {v['front_s_gamma']}): the P&L-best risk "
        f"aversion is not stable across the two samples.",
    ]
    return wrap_items(items)


def risk_layer(v):
    items = [
        f"A layer over C3 (registered before its run): the rule's risk aversion scaled with the market's variance "
        f"forecast, raised after a drawdown for the rest of the day, positions capped; each setting from the rule's "
        f"theory or estimated walk-forward. On {v['r_days']} days (10 Dec 2025-31 Mar 2026), each at its own gamma for "
        f"80% internalisation, the layer against C3: daily P&L (R1) {v['R1']}; the day's largest drawdown (R2) "
        f"{v['R2']}; hourly 99% VaR breaches (R3) {v['R3']}.",
        f"Its parts alone (context, P&L then the day's largest drawdown, thousand USD): the market scaling "
        f"{v['r_mkt_pnl']}, {v['r_mkt_dd']}; the drawdown control {v['r_dd_pnl']}, {v['r_dd_dd']}; the caps "
        f"{v['r_cap_pnl']}, {v['r_cap_dd']}. Of the parts alone only the drawdown control lowers the drawdown; the "
        f"scaling and the caps raise it.",
    ]
    return wrap_items(items)


def stress_days(v):
    items = [
        f"The first family's core comparisons on {v['st_n']} stress days, each on its own (4 client streams, the SE "
        f"across them; gamma {v['st_gamma']}, each day calibrated on its month's earlier days). The SNB's removal of "
        f"the EUR/CHF floor (15 Jan 2015): last look against none (C4) {v['st_snb_c4']} thousand USD, optimal skew and "
        f"hedging against back-to-back (C2) {v['st_snb_c2']}; the risk layer against C3 on Dukascopy's ticks "
        f"{v['st_snb_layer_dukascopy']} (on histdata's, which miss an hour of USDCHF, {v['st_snb_layer_histdata']}).",
        f"The {v['st_apr_n']} trading days after the US tariff announcement of 2 April 2025: C4 {v['st_apr_c4']} "
        f"thousand USD a day, C2 {v['st_apr_c2']}, the layer against C3 {v['st_apr_layer']}. The day after the "
        f"sterling flash crash (7 Oct 2016): C4 {v['st_gbp_c4']}. The last look is the largest of the four "
        f"comparisons on {v['st_c4_top']}{v['st_c4_not']}.",
    ]
    return wrap_items(items)


def third_values(v):
    holm3 = load("results/full/holm3.json") or {"comparisons": {}}
    third = holm3["comparisons"]
    verdict_values(v, third, THIRD_IDS)
    v["n_third"] = {0: "none", 1: "one", 2: "two", 3: "three"}.get(holm3.get("n_comparisons", 0), "n/a")
    r = load("results/full/i-dec-mar/comparisons.json")
    if r:
        v["i_days"] = str(r["n_days"])
        c = r.get("context", {})
        v["i_ll_part"] = ctx(c.get("I decomposition: the fair last look on the impact-aware rule"))
        v["i_hedge_part"] = ctx(c.get("I decomposition: impact-aware hedging under the fair last look"))
        p = r["policies"]
        v["i_risk_lq"] = usd_k(p["impact-aware multi-currency hedging"]["risk_1h"])
        v["i_risk_c3"] = usd_k(p["tier adverse selection (C3)"]["risk_1h"])
    g = load("results/full/i-dec-mar/gamma_i.json")
    if g:
        v["i_gamma_lq"], v["i_gamma_c3"] = f"{g['gamma']['lq']:.3g}", f"{g['gamma']['c3']:.3g}"
    sec = (load("results/full/i-jul-oct/comparisons.json") or {}).get("third", {}).get("I2")
    if sec and not sec.get("invalid"):
        m, se = pair_k(sec["mean_usd_k"], sec["se_usd_k"], signed=True)
        v["I2_sec"] = f"{m} ± {se} thousand USD a day (p {sec['p']:.2g})"
    frontier_values(v)
    risk_values(v)
    stress_values(v)


def values():
    """Every number the documents quote, as strings, with the verdict phrases derived from them."""
    v = {}
    holm = load("results/full/holm.json") or {"comparisons": {}}
    comps = holm["comparisons"]
    verdict_values(v, comps, [cid for cid, _ in TABLE_ROWS])
    v["n_comparisons"] = str(holm.get("n_comparisons", 0))
    holm2 = load("results/full/holm2.json") or {"comparisons": {}}
    full = holm2["comparisons"]
    verdict_values(v, full, FULL_IDS)
    v["n_full"] = str(holm2.get("n_comparisons", 0))
    second_family_values(v)
    base = load("results/full/apr-jun/comparisons.json")
    v["n_days"] = str(base["n_days"]) if base else "n/a"
    v["seeds"] = str(base["seeds_per_day"]) if base else "n/a"
    if base:
        p = base["policies"]
        m, s = p.get("multi-currency optimal"), p.get("single-currency optimal")
        b = p.get("back-to-back")
        if m and s:
            v["risk_multi"], v["risk_single"] = usd_k(m["risk_1h"]), usd_k(s["risk_1h"])
            v["sd_multi"], v["sd_single"] = usd_k(m["daily_pnl_sd"]), usd_k(s["daily_pnl_sd"])
            v["int_multi"] = f"{m['internalisation'] * 100:.0f}%"
            v["pnl_multi"] = usd_k(m["total"])
            if m.get("var_hours"):
                v["var_rate"] = f"{m['var_rate'] * 100:.2f}%"
                v["var_n"] = f"{m['var_hours']:,}"
                v["kupiec_p"] = f"{m['kupiec_p']:.2g}"
        if b:
            v["pnl_b2b"] = usd_k(b["total"])
    g = load("results/full/apr-jun/cache/gamma.json")
    v["gamma"] = f"{g['gamma']:.3g}" if g else "n/a"
    ws = load("results/full/whole_second_days.json")
    if ws and ws["whole_second_days"]:
        days = [dt.date.fromisoformat(d) for d in ws["whole_second_days"]]
        when = (f"{days[0].day} {days[0]:%B}" if len(days) == 1 else
                ", ".join(str(d.day) for d in days[:-1]) + f" and {days[-1].day} {days[-1]:%B}")
        changes = ws["first_family"]["verdict_changes"] + ws["second_family"]["verdict_changes"]
        clause = f"whole seconds on {when}, without which " + (
            "no Holm verdict changes" if changes == 0 else f"{changes} Holm verdicts change")
        v["stamps"], v["ws_paren"] = f"millisecond stamps; {clause}", f" ({clause})"
    else:
        v["stamps"], v["ws_paren"] = "millisecond stamps", ""
    rep = load("results/reproductions/2112.02269.json")
    if rep:
        r = rep["by_gamma"]["0.002"]
        v["rep_less"] = f"{r['tob_spread_less_sensitive']:.3f}"
        v["rep_more"] = f"{r['tob_spread_price_sensitive']:.3f}"
        v["rep_turnover"] = f"{r['turnover_eur_bn_per_day']:.1f}"
    acc = load("results/full/acceptance_m5_m7.json")
    if acc:
        v["hold_eur"] = f"{acc['holding_minutes']['EUR']:.1f}" if acc["holding_minutes"].get("EUR") else "n/a"
        v["tox_auc"] = f"{acc['toxicity_auc']:.2f}" if acc.get("toxicity_auc") is not None else "n/a"
    m4 = load("results/full/acceptance_m4.json")
    if m4:
        eq = m4["results"]["equal weight"]
        v["mz_slope"] = f"{eq['slope']:.2f}"
        v["mz_slope_se"] = f"{eq['slope_se']:.2f}"
        v["mz_ratio"] = f"{eq['mean_ratio']:.2f}"
    c7 = load("results/full/c7-clients/comparisons.json")
    if c7:
        p = c7["policies"]
        g, lrn = p.get("client toxicity learnt + externalisation gate"), p.get("client toxicity learnt")
        if g and lrn:
            v["c7_inv_saved"] = usd_k(g["inventory"] - lrn["inventory"])
            v["c7_hedge_extra"] = usd_k(lrn["hedge_spread"] + lrn["hedge_impact"] - g["hedge_spread"]
                                        - g["hedge_impact"])
        o = c7.get("context", {}).get("oracle client toxicity")
        if o and not o.get("invalid"):
            v["c7_oracle"] = f"{o['mean_usd_k']:,.1f} ± {o['se_usd_k']:,.1f}"
            v["c7_oracle_tex"] = f"${o['mean_usd_k']:,.1f}\\pm{o['se_usd_k']:,.1f}$"
    v["c6_reason"] = ""
    stab = load("results/full/c6-impact/stability.json")
    if stab and (comps.get("C6") or {}).get("invalid"):
        med = list(stab["keff_over_two_a_median"].values())
        v["c6_ratio"] = f"{min(med):.1f}-{max(med):.1f}"
        v["c6_ratio_tex"] = f"{min(med):.1f}--{max(med):.1f}"
        v["c6_days"] = f"{stab['days_with_an_unstable_currency']} of {stab['n_days']}"
        v["c6_reason"] = (f"; arXiv:2601.13421's stationary rule needs 2A > k(1 - B0), which fails in every currency "
                          f"on {v['c6_days']} days at the pre-registered gamma")
    plc = load("results/full/robust-placebo/comparisons.json")
    r = (plc or {}).get("comparisons", {}).get("C3")
    if r and not r.get("invalid"):
        v["C3_placebo"] = "{} ± {} thousand USD a day (p {:.2g})".format(*pair_k(r["mean_usd_k"], r["se_usd_k"]), r["p"])
    reg = (load("results/full/registered.json") or {}).get("registered", {})
    for cid in ("C8", "C10", "C11"):
        r = reg.get(f"{cid}, registered comparator")
        v[f"{cid}_reg"] = ("{} ± {} thousand USD a day (p {:.2g})".format(*pair_k(r["mean_usd_k"], r["se_usd_k"]), r["p"])
                           if isinstance(r, dict) and not r.get("invalid") else "not run")
    m10 = load("results/reproductions/2512.04603.json")
    if m10:
        c = m10["fig3"]["comparison"].values()
        n = sum(x["n"] for x in c)
        v["m10_within"] = f"{sum(x['within_one'] for x in c)} of {n}"
        v["m10_exact"] = str(sum(x["exact"] for x in c))
        sig = [x["sigma_implied_bp_per_root_s"] for x in m10["tables"].values() if x["sigma_implied_bp_per_root_s"]]
        v["m10_sigma"] = f"{min(sig):.2f}-{max(sig):.2f}"
    v["comp_table"] = tex_table(comps)
    v["full_table"] = tex_table(full, FULL_ROWS)
    run = [c for c in FULL_IDS if c in full and not full[c].get("invalid")]
    beat = sum(bool(full[c].get("beats")) for c in run)
    lose = sum(bool(full[c].get("holm_reject_at_5pct")) and full[c]["mean"] < 0 for c in run)
    words = ["none", "one", "two", "three", "four", "five", "six", "seven", "eight", "nine"]
    v["F_head"] = ("The papers' methods in full: registered, not yet run." if not run else
                   f"The papers' methods in full: {words[beat]} of {len(run)} beat the rule they replace"
                   + (f", {words[lose]} lose{'s' if lose == 1 else ''}." if lose else "."))
    for key in ("int_multi", "var_rate"):
        if key in v:
            v[f"{key}_tex"] = v[key].replace("%", "\\%")
    if "kupiec_p" in v:
        mant, _, exp = f"{float(v['kupiec_p']):.1e}".partition("e")
        v["kupiec_p_tex"] = f"${mant}\\times10^{{{int(exp)}}}$" if float(v["kupiec_p"]) < 1e-3 else v["kupiec_p"]
    m9 = (load("results/full/m9-readers/comparisons.json") or {}).get("context", {})
    r = m9.get("M9 exploratory: flat ladder for readers")
    v["M9_tex"] = (f"{tex_num(r)} thousand USD a day ({tex_p(r['p'])}, exploratory, outside Holm's correction)"
                   if r and not r.get("invalid") else "not run")
    v["M9"] = ("{} ± {} thousand USD a day (p {:.2g}, exploratory)".format(
        *pair_k(r["mean_usd_k"], r["se_usd_k"], signed=True), r["p"]) if r and not r.get("invalid") else "not run")
    c6x = (load("results/full/c6x-no-self-marking/comparisons.json") or {}).get("context", {})
    r = c6x.get("C6 exploratory: no self-marking")
    if r and not r.get("invalid"):
        m, se = pair_k(r["mean_usd_k"], r["se_usd_k"], signed=True)
        v["c6x"] = f"{m} ± {se} thousand USD a day (p {r['p']:.2g}, exploratory, outside Holm's correction)"
        v["c6x_tex"] = f"{tex_num(r)} thousand USD a day ({tex_p(r['p'])}, exploratory)"
    c11 = load("results/full/c11-policy-search/training.json")
    if c11:
        gains = [m["gain"] * 100 for m in c11["months"].values()]
        v["c11_gain"] = f"{min(gains):.0f}-{max(gains):.0f}%"
        v["c11_gain_tex"] = f"{min(gains):.0f}--{max(gains):.0f}\\%"
        v["c11_evals"] = str(next(iter(c11["months"].values()))["evaluations"])
    m13 = load("results/m13/fix_study.json")
    if m13:
        cell = m13["cells"]
        for key, name in (("base", "base (C6 world)"), ("slow", "slow decay (100 a day)")):
            for pol, tag in (("in the window", "win"), ("pre-hedge 100%", "pre"), ("after the window", "after")):
                c = cell[f"{name} | 500 | {pol}"]
                v[f"m13_{key}_{tag}_client"] = f"{c['client_impact_bp']:.2f}"
                v[f"m13_{key}_{tag}_pnl"] = f"{c['desk_pnl_bp']:+.2f}"
                v[f"m13_{key}_{tag}_sd"] = f"{c['desk_pnl_sd_bp']:.1f}"
        v["m13_days"] = str(m13["days"])
    robust_pos = []
    for cid in ("C1", "C3", "C4"):
        n_pos = n = 0
        for f in FULL.glob("robust-*/comparisons.json"):
            if "placebo" in f.parent.name:
                continue
            c = json.loads(f.read_text())["comparisons"].get(cid)
            if c:
                n += 1
                n_pos += c["mean"] > 0
        v[f"{cid}_robust"] = f"{n_pos} of {n}" if n else "n/a"
        robust_pos.append(n)
    sens = load("results/full/sensitivity.json")
    if sens:
        held, broke = [], []
        for cid, c in sens["comparisons"].items():
            base, var = c["base"]["mean_usd_k"], c["variants"].values()
            k = sum((x["mean_usd_k"] > 0) == (base > 0) for x in var)
            (held if k == len(c["variants"]) else broke).append(f"{cid} ({k} of {len(c['variants'])})")
        join = lambda xs: ", ".join(xs[:-1]) + " and " + xs[-1] if len(xs) > 1 else (xs[0] if xs else "none")
        v["sens_held"], v["sens_broke"] = join(held), join(broke)
    v["second_family"] = second_family(v)
    third_values(v)
    v["third_family"] = third_family(v)
    v["risk_layer"] = risk_layer(v)
    v["stress_days"] = stress_days(v)
    return v


README = """# Results in full

A research simulation of a G10 electronic FX dealer desk: client tiers, pricing and skew, multi-currency risk,
internalisation and hedging, last look and analytics, on a year of public tick data with simulated client flow, and
the current dealer market-making results compared as policies on one harness.

**Client flow is simulated.** No public client data exists: pair mix, tier mix and hit curves come from published
figures (BIS Triennial 2025; arXiv:2112.02269), the rest are stated assumptions, and every P&L figure depends on them.

## Results (1 Apr - 30 Jun 2026, {n_days} days, {seeds} common client streams a day)

- Multi-currency risk against pricing each currency alone: {C1}; risk carried {risk_multi} against {risk_single}
  thousand USD (1-hour SD), daily P&L SD {sd_multi} against {sd_single}.
- Optimal skew and hedging against back-to-back: {C2}.
- Pricing each tier's adverse selection: {C3}. Last look (100 ms, symmetric): {C4}.
- Last-look tolerance optimised under reputation feedback: {C5}. Hedging aware of the desk's own transient impact:
  {C6}{c6_reason}; without its self-marking term, keeping the decay of the desk's own displacement: {c6x}. Client
  toxicity learnt online with gated externalisation: {C7}.
- Quoting from the Hawkes state: {C8}. Hit-ratio targeting under win-ratio feedback: {C10}. Learning challenger: {C11}
  (it raised its value on its six training days a month by {c11_gain}: overfitting).
  These three are compared with C3's policy, on which each is built; against multi-currency optimal, the registered
  comparator (outside Holm's correction): C8 {C8_reg}, C10 {C10_reg}, C11 {C11_reg}.
- The desk's own fills read as a drift signal (C9): {C9}.
- Holm's correction over {n_comparisons} comparisons; pre-registered in docs/prereg.md before any run, with the
  amendments recorded there.
- Exploratory, outside Holm's correction: in a world where hedge funds read the desk's skew, showing them a flat ladder
  (M9): {M9}. Orders at the 4 pm WM/R fix (M13, {m13_days} days, nine currencies, 500 USD m orders, impact assumed):
  executing inside the window costs the client {m13_base_win_client} bp of fix impact; pre-hedging all of it over the
  15 minutes before cuts that to {m13_base_pre_client} bp when the desk's impact decays within a minute, but raises the
  desk's P&L standard deviation from {m13_base_win_sd} to {m13_base_pre_sd} bp; with a 10-minute half-life the same
  pre-hedge raises the client's fix impact from {m13_slow_win_client} to {m13_slow_pre_client} bp while the desk gains
  {m13_slow_pre_pnl} bp, so pre-hedging serves the client only where the impact decays before the window.

## Second family: the papers' methods in full

Opened after the first family's results were in, so that no method is judged on a simplified form: each method above that ran
in a simplified form runs here as published, against the policy the first family tested it against, on the same days
with simulated client flow, each registered in docs/prereg.md before its run, with Holm's correction over the {n_full}
comparisons of this family. The first family's results stand.

{second_family}

## Third family: the integrated rule

Registered before its run (docs/prereg.md), with simulated client flow:

{third_family}

## The risk layer

{risk_layer}

## Stress days

{stress_days}

## How it works

The desk's value function is quadratic in its nine currency positions (the approximation of Gueant, Bergault et al.
and Barzykin, Bergault and Gueant): one matrix Riccati equation with a closed-form solution gives the skew, the
pricing ladder and the hedging rule, and a logistic hit curve gives each quote in closed form (Lambert W). An
event-driven simulator (numba, with a bit-identical C++ core) replays real 100 ms mids, quotes simulated requests,
applies last look and hedges every second. Calibration is walk-forward on the 20 previous days; gamma is set for 80%
internalisation ({gamma}). Details: docs/method.md; figures and tables: results/full/report.

## Checks

The closed-form quote matches a grid search; the Riccati solution solves the HJB exactly and reduces to
arXiv:2601.13421's one-currency closed form; arXiv:2112.02269's EURUSD example is reproduced (top-of-book spreads
{rep_less} and {rep_more} bp against the printed 0.55 and 0.26; turnover {rep_turnover} bn EUR a day against about 10);
arXiv:2512.04603's execution boundaries (Fig. 3) are rebuilt from the paper's equations, {m10_within} within one
inventory unit and {m10_exact} exact; P&L attribution reconciles with a cash ledger to 1e-10; histdata equals Dukascopy
tick for tick after the per-week clock correction.

Out-of-sample evaluations, reported as they came out: the covariance forecast (30-second returns over the 20 previous
days) overstates the next day's realised variance (realised over forecast {mz_ratio} for an equal-weight book) and
barely tracks its changes from day to day (Mincer-Zarnowitz slope {mz_slope} ± {mz_slope_se}); the hourly 99% VaR is
exceeded in {var_rate} of hours (Kupiec p {kupiec_p}). The second family's seasonal forecast (HAR-RV, FFF, hourly
correlations) tracks the changes better for the same book: slope {mzd_s} ± {mzd_s_se} from day to day against
{mzd_p} ± {mzd_p_se} for the pooled forecast, and {mzh_s} ± {mzh_s_se} from hour to hour against {mzh_p} ± {mzh_p_se}.
The desk's EUR inventory takes {hold_eur} minutes to decay to
1/e, against Butz and Oomen's 1.39 minutes for a tier-1 dealer with 6.6% of the market; this desk is set at 1%, so
offsetting flow arrives about seven times more slowly. Online toxicity learning ranks clients by their true informed
share with an AUC of {tox_auc}.

## Limits

Simulated flow; a retail ECN's spreads as the hedge venue; one quarter of evaluation days; in the first family the
memory-aware rule and the learning challenger are simplified forms of the papers' methods, which the second family runs
in full (docs/method.md).

## Run

`python -m pytest -q`; `python scripts/run_queue.py` (data must be converted first:
`python -m g10desk.data.histdata fetch` then `convert`); `python scripts/full_report.py`;
`python dashboard/panel_app.py --day 2026-06-17`.
"""


FAQ = """# Questions a desk practitioner is likely to ask

Answered from the results files: `scripts/build_docs.py` writes this page and `--check` confirms it matches them.
**Client flow is simulated**; every P&L figure depends on it.

**1. What is real and what is simulated?**
Market data are real: a year of histdata.com ticks for 16 G10 pairs, equal tick for tick to Dukascopy's after a
per-week clock correction. Client flow is simulated: six tiers with Hawkes arrivals, sizes and logistic hit curves.
The pair mix and tier notional come from the BIS Triennial Survey 2025 and the hit curves from arXiv:2112.02269's
fitted tiers; informed shares, flow memory and the desk's size are assumptions, and the robustness runs move them. No
public client data exists.

**2. How are prices set?**
The desk's value function is quadratic in its nine currency positions. One matrix Riccati equation with a closed form
gives the skew, the pricing ladder and the hedging rule, and a logistic hit curve gives each quote in closed form
(Lambert W). Risk aversion is fixed before the evaluation at the value that internalises 80% of client risk on
calibration days ({gamma}); on the primary sample the multi-currency rule internalises {int_multi}.

**3. Does managing the nine currencies as one book pay?**
Against pricing each currency alone at the same risk aversion: {C1}. Risk carried is {risk_multi} against
{risk_single} thousand USD (1-hour standard deviation), and the daily P&L standard deviation {sd_multi} against
{sd_single} thousand.

**4. Why not hedge every trade back to back?**
Optimal skew and hedging against back-to-back: {C2}. Back-to-back pays the hedge venue's spread on every trade, here a
retail ECN's, and averages {pnl_b2b} thousand USD a day against {pnl_multi} for the multi-currency rule.

**5. Does pricing each tier's adverse selection pay?**
Against the same rule without it: {C3}. The tier estimates are walk-forward 60-second markouts; with the estimates
shuffled across tiers (the placebo) the difference is {C3_placebo}.

**6. What does last look do?**
A symmetric last look with a 100 ms hold: {C4}. In a world where rejections lower a tier's future flow
(arXiv:2603.07752's example values), a tolerance optimised on calibration days against a fixed one: {C5}.

**7. Does hedging that knows the desk's own impact help?**
C6 is {C6_short}. arXiv:2601.13421's stationary rule hedges on -(2A - k(1 - B0)) q - B0 x: buying moves the mid and
raises the mark of the position, so the rule needs the desk's inventory aversion 2A to exceed its own impact net of
decay, k(1 - B0). At the risk aversion fixed for 80% internalisation that fails in every currency on {c6_days} days
(medians of k(1 - B0) / 2A of {c6_ratio}), the rule adds to positions and the hedge diverges. Dropping the
self-marking term k(1 - B0) q and keeping -B0 x, so that the desk only waits for its own displacement to decay, gives
{c6x} against impact-blind hedging.

**8. Can the desk learn which clients are toxic?**
Online learning of each client's adverse move with a toxicity-gated externalisation: {C7}. The gate cuts inventory
losses by {c7_inv_saved} thousand USD a day but pays {c7_hedge_extra} thousand more in hedging, because it hedges a
flagged fill at once. With each client's informed share known (an oracle), toxicity pricing earns
{c7_oracle} thousand USD a day more than C3's tier pricing.

**9. Do flow memory, hit-ratio targeting or a learned policy add anything?**
Quoting from the Hawkes state: {C8}. Hit-ratio targeting under win-ratio feedback: {C10}. A walk-forward search over
the control rule's residuals: {C11}; each month it raised its value on its six training days by {c11_gain}
({c11_evals} candidates), so the loss on the days it had not seen is overfitting. All three are compared with C3's
policy, on which each is built. The memory rule is a simplified form of arXiv:2608.02002's Volterra-Riccati rule, and
the search is not reinforcement learning; the second family runs both in full (question 12).

**10. How far do the results hold?**
Holm's correction over {n_comparisons} comparisons. C1, C3 and C4 keep their sign in {C1_robust}, {C3_robust} and
{C4_robust} of the capacity and sensitivity runs. Counting the reruns under each assumption moved as well
(`results/full/sensitivity.json`: every registered variant of every comparison), the base result's sign holds in
every variant for {sens_held}, and not in every one for {sens_broke}. The 1-hour 99% VaR of the multi-currency book
is exceeded in
{var_rate} of {var_n} hours (Kupiec p {kupiec_p}), so a normal VaR on this book understates its tails. Limits:
simulated flow, a retail ECN as the hedge venue, one quarter of millisecond data{ws_paren}, and in the first family
the simplified memory and learning methods.

**11. How should the desk work a client's order at the 4 pm fix?**
On {m13_days} days of real ticks around the WM/R window, nine currencies and 500 USD m orders (sizes and impact are
assumptions): a TWAP inside the window costs the client {m13_base_win_client} bp of fix impact, and the desk's P&L on
the order varies with a standard deviation of {m13_base_win_sd} bp. Pre-hedging the whole order over the 15 minutes
before the window cuts the client's cost to {m13_base_pre_client} bp when the desk's impact decays within a minute, at
a P&L standard deviation of {m13_base_pre_sd} bp. With a 10-minute half-life the same pre-hedge raises the client's fix
impact from {m13_slow_win_client} to {m13_slow_pre_client} bp while the desk gains {m13_slow_pre_pnl} bp: the conduct
risk the FX Global Code addresses. Trading after the window gives the client the fix without the desk's impact and
leaves the desk the risk ({m13_base_after_sd} bp standard deviation).

**12. Do the published methods in full change the answers?**
A second family, opened after the first family's results were in, runs each simplified method as published against
the policy the first family tested it against, on the same days with simulated client flow; each comparison was
registered before its run, with Holm's correction over the {n_full} comparisons of this family.

{second_family}

**13. Does putting the frontier rules together pay?**
A third family, registered before its run, joins the two parts the second family found worth most and tests them on
days no comparison had used, with simulated client flow.

{third_family}

**14. Does the desk adjust its risk to conditions, as Virtu's risk framework is said to?**
Not in the first three families beyond the rule itself; a risk layer was added and registered before its run.

{risk_layer}

**15. What happens on the days that break desks?**

{stress_days}
"""


NOTE = r"""% written by scripts/build_docs.py from the results files; do not edit
\newcommand{\noteTitle}{A simulated G10 eFX desk: the dealer frontier on one harness}
\newcommand{\noteDate}{November 2026}
\newcommand{\summaryText}{A G10 eFX dealer desk (nine currencies, 16 pairs, six client tiers) runs on every trading
day of April--June 2026 on real ticks, with client flow simulated from published calibrations. The current dealer rules
run as policies on one harness, on the same simulated clients, with comparisons fixed in advance and corrected for
multiple testing. Optimal skew and hedging earn <<C2_num>> thousand USD a day more than back-to-back
hedging, tier pricing adds <<C3_num>>, a 100\,ms last look <<C4_num>>; two published rules fail in this regime. All
P\&L comes from simulated client flow.}
\newcommand{\figCaption}{(a) Pre-registered comparisons, A minus B, 95\% intervals; coloured: survives Holm's
correction. (b) Cumulative P\&L, mean of <<seeds>> client streams a day. (c) Mean daily P\&L against risk carried
(1-hour standard deviation of the book).}
\newcommand{\findOneHead}{Internalisation with optimal skew carries most of the value; the multi-currency book buys
risk rather than P\&L.}
\newcommand{\findOne}{Against back-to-back, the multi-currency rule earns <<C2_brief>> and internalises
<<int_multi_tex>> of client risk (Fig.~1b). Against pricing each currency alone: <<C1_brief>>, with risk carried down from
<<risk_single>> to <<risk_multi>> thousand USD and the daily P\&L SD from <<sd_single>> to <<sd_multi>> thousand
(Fig.~1c).}
\newcommand{\findTwoHead}{Pricing the information in the flow pays; acting on noisy estimates of it does not.}
\newcommand{\findTwo}{Charging each tier its walk-forward adverse move adds <<C3_brief>>. A symmetric 100\,ms last look
adds <<C4_brief>>; optimising its tolerance under rejection feedback, <<C5_brief>>. Learning each client's toxicity
online and hedging flagged fills at once: <<C7_brief>>; the gate cuts inventory losses by <<c7_inv_saved>> thousand USD a
day but pays <<c7_hedge_extra>> thousand more in hedging, while pricing with each client's true informed share gains
<<c7_oracle_tex>> thousand over C3. The desk's own fills as a drift signal (C9): <<C9_brief>>. A flat ladder for
skew-reading hedge funds, in a world where they read it: <<M9_tex>>.}
\newcommand{\findThreeHead}{Frontier rules need their regime.}
\newcommand{\findThree}{arXiv:2601.13421's stationary impact-aware hedge needs the desk's inventory aversion to exceed
its own impact net of decay, $2A>k(1-B_0)$; at the risk aversion fixed for 80\% internalisation, $k(1-B_0)/2A$ has
medians of <<c6_ratio_tex>> across currencies on every day, and the hedge diverges (C6); without the self-marking term
it gains <<c6x_tex>>. Quoting from the Hawkes state
gives <<C8_brief>> (C8) and hit-ratio targeting <<C10_brief>> (C10). A walk-forward search over the rule's residuals
gives <<C11_brief>> (C11) after raising its value on six training days a month by <<c11_gain_tex>>: overfitting.}
\newcommand{\tabCaption}{Pre-registered comparisons: mean daily P\&L difference, A minus B, $\pm$ one SE; two-sided
$p$; verdict after Holm's correction.}
\newcommand{\compTable}{<<comp_table>>}
\newcommand{\findFourHead}{<<F_head>>}
\newcommand{\findFour}{Opened after the first family's results, each method the first family simplified runs here as
published against the policy it was tested against, registered before its run, with Holm's correction within this
family (Table~2). The Volterra-Riccati rule along each tier's Hawkes forecast: <<F8_brief>> (F8); with the paper's
state feedback and covariance correction: <<F8b_brief>> (F8b). Under a seasonal covariance forecast (HAR-RV levels, an
FFF intraday pattern, hourly correlations), multi-currency against single-currency: <<F1_brief>> (F1); against the
pooled forecast: <<F1s_brief>> (F1s). arXiv:2601.13421's HJB solved numerically, impact-aware against blind:
<<F6_brief>> (F6). arXiv:2603.07752's joint quote and tolerance with reputation values: <<F5_brief>> (F5).
arXiv:2401.05257's broker hedging on filtered informed flow: <<F9_brief>> (F9). arXiv:2407.04510's unwinding of
filtered toxic inflow: <<F7_brief>> (F7). PPO with arXiv:2610.16524's Hawkes-structured network: <<F11_brief>>
(F11).}
\newcommand{\tabTwoCaption}{Second family, the papers' methods in full: mean daily P\&L difference, A minus B, $\pm$
one SE; two-sided $p$; verdict after Holm's correction within the family.}
\newcommand{\fullTable}{<<full_table>>}
\newcommand{\dataText}{histdata.com ticks, 16 G10 pairs, November 2025--October 2026, with the clock offset measured
for each trading week (then equal to Dukascopy tick for tick); primary sample April--June 2026 (<<stamps>>).
Six simulated tiers with Hawkes arrivals, size ladders and logistic hit curves, calibrated to BIS 2025 (1\% desk share)
and arXiv:2112.02269; informed shares after Menkhoff et al.\ and Ranaldo and Somogyi. Value function quadratic in nine
currency positions; closed-form quotes; dead-zone hedging on a retail ECN's spreads.}
\newcommand{\testText}{Day-level paired $t$-tests, Holm at 5\%; walk-forward calibration on 20 days; risk aversion
<<gamma>>, fixed beforehand for 80\% internalisation; registered in docs/prereg.md. Limits: simulated flow; a retail
ECN as hedge venue; one quarter of millisecond data; C8 and C11 simplify the papers' methods, and C8, C10 and C11 are
compared with C3's policy (registered comparators reported separately); the second family (Table~2) runs those
methods in full.}
\newcommand{\checksText}{Quotes against a grid search; the Riccati solution solves the HJB; arXiv:2112.02269's EURUSD
spreads <<rep_less>> and <<rep_more>> bp (printed 0.55, 0.26); P\&L against a cash ledger to $10^{-10}$; C1, C3 and C4
keep their sign in <<C1_robust>>, <<C3_robust>> and <<C4_robust>> robustness runs; arXiv:2512.04603's execution
boundaries rebuilt within one unit at <<m10_within>> points; the 1-hour 99\% VaR is exceeded in <<var_rate_tex>> of
hours (Kupiec $p$ = <<kupiec_p_tex>>).}
\newcommand{\refText}{Gu\'eant, arXiv:1605.01862; Bergault, Evangelista, Gu\'eant, Vieira, 1810.04383; Barzykin,
Bergault, Gu\'eant, 2106.06974, 2112.02269, 2207.04100; the rules tested, arXiv 2601.13421, 2603.07752, 2604.20406,
2607.11328, 2608.02002, 2407.04510, 2401.05257, 2610.16524, 2508.20225, 2512.04603; Corsi, JFEC 2009; Andersen,
Bollerslev, NBER WP 5783; BIS Triennial Survey 2025; Menkhoff et al., BIS WP 405; Ranaldo, Somogyi, St.\ Gallen WP
2018/20.}
"""


def fill(template, v):
    return re.sub(r"<<(\w+)>>", lambda m: str(v.get(m.group(1), "n/a")), template)


def render():
    v = values()

    class Default(dict):
        def __missing__(self, key):
            return "n/a"
    return {"docs/results.md": README.format_map(Default(v)), "docs/faq.md": FAQ.format_map(Default(v)),
            "note/text.tex": fill(NOTE, v)}


def main():
    files = render()
    check = "--check" in sys.argv
    bad = []
    for rel, text in files.items():
        p = ROOT / rel
        if check:
            if not p.exists() or p.read_text(encoding="utf-8") != text:
                bad.append(rel)
        else:
            p.parent.mkdir(parents=True, exist_ok=True)
            p.write_text(text, encoding="utf-8")
            print("wrote", rel)
    if check:
        print("all documents match the results" if not bad else f"out of date: {bad}")
        sys.exit(1 if bad else 0)


if __name__ == "__main__":
    main()
