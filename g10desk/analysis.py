"""Pre-registered statistics on harness output (docs/prereg.md): day-level paired differences (seeds averaged within a
day first), two-sided t-tests, Holm's correction across every comparison actually run, and the secondary metrics.

    python -m g10desk.analysis results/full/apr-jun
"""
import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd
from scipy import stats

COMPARISONS = {
    "C1": ("multi-currency optimal", "single-currency optimal"),
    "C2": ("multi-currency optimal", "back-to-back"),
    "C3": ("multi-currency + tier adverse selection", "multi-currency optimal"),
    "C4": ("multi-currency + tier adverse selection", "multi-currency + tier adverse selection, no last look"),
    "C5": ("fair last look, tolerance optimised", "fair last look, fixed tolerance"),
    "C6": ("impact-aware hedging (arXiv:2601.13421)", "impact-blind hedging"),
    "C7": ("client toxicity learnt + externalisation gate", "tier adverse selection (C3)"),
    "C8": ("memory-aware quoting (Hawkes state)", "tier adverse selection (C3)"),
    "C9": ("client flow as a signal (M9b)", "tier adverse selection (C3)"),
    "C10":("hit-ratio targeting", "tier adverse selection (C3)"),
    "C11": ("policy search (cross-entropy, residuals of C3)", "tier adverse selection (C3)"),
}
# context comparisons, reported but outside the pre-registered set and Holm's correction
CONTEXT = {
    "C4 in the reputation world": ("symmetric last look", "no last look"),
    "fair protocol vs symmetric (reputation world)": ("fair last look, fixed tolerance", "symmetric last look"),
    "client learning alone": ("client toxicity learnt", "tier adverse selection (C3)"),
    "oracle client toxicity": ("client toxicity known (oracle)", "tier adverse selection (C3)"),
    "C6 exploratory: no self-marking": ("displacement-aware hedging, no self-marking (exploratory)",
                                        "impact-blind hedging"),
    "M9 exploratory: flat ladder for readers": ("flat ladder for readers (M9)", "tier adverse selection (C3)"),
    "F8b decomposition: state feedback alone (eq. 42)": ("Volterra-Riccati, state feedback (eq. 42)",
                                                         "tier adverse selection (C3)"),
    "F8b decomposition: covariance correction alone": (
        "Volterra-Riccati, state feedback and covariance correction (eq. 44)", "Volterra-Riccati, state feedback (eq. 42)"),
    "F6 context: per-currency numerical rule vs the multi-currency closed form, both impact-blind": (
        "impact-blind, numerical HJB", "impact-blind hedging"),
    "Micro-price exploratory: C3 quoting EURUSD around the micro-price": (
        "C3 quoting around the micro-price (exploratory)", "tier adverse selection (C3)"),
    "F7 context, post hoc: the unwind without its toxicity term against C3": (
        "optimal unwind without the toxicity term (post hoc)", "tier adverse selection (C3)"),
    "F7 context, post hoc: the toxicity term (F7 against the unwind without it)": (
        "toxicity filtered, optimal unwind (arXiv:2407.04510)", "optimal unwind without the toxicity term (post hoc)"),
    "I decomposition: the fair last look on the impact-aware rule": (
        "integrated: impact-aware hedging and the fair last look", "impact-aware multi-currency hedging"),
    "I decomposition: impact-aware hedging under the fair last look": (
        "integrated: impact-aware hedging and the fair last look", "fair last look from the HJB, on C3"),
}
# the second family (docs/prereg.md, "Second family"): the papers' methods in full, each registered before its run,
# with Holm's correction within the family (analysis combine2)
FULL = {
    "F8": ("Volterra-Riccati quoting (arXiv:2608.02002)", "tier adverse selection (C3)"),
    "F8b": ("Volterra-Riccati, state feedback and covariance correction (eq. 44)", "tier adverse selection (C3)"),
    "F1": ("multi-currency optimal, seasonal covariance", "single-currency optimal, seasonal covariance"),
    "F1s": ("multi-currency optimal, seasonal covariance", "multi-currency optimal"),
    "F6": ("impact-aware, numerical HJB (arXiv:2601.13421, eq. 11)", "impact-blind, numerical HJB"),
    "F5": ("fair last look, quote and tolerance from the HJB (arXiv:2603.07752)", "fair last look, fixed tolerance"),
    "F9": ("broker's equilibrium hedging (arXiv:2401.05257)", "tier adverse selection (C3)"),
    "F11": ("PPO with the Hawkes-Structured Network (arXiv:2610.16524)", "tier adverse selection (C3)"),
    "F7": ("toxicity filtered, optimal unwind (arXiv:2407.04510)", "tier adverse selection (C3)"),
}
# the third family (docs/prereg.md, "Third family"): the integrated rule, Holm within the family on its primary days
# (analysis combine3); on the secondary days only I2 runs, reported outside Holm's correction
THIRD = {
    "I1": ("integrated: impact-aware hedging and the fair last look", "tier adverse selection (C3)"),
    "I2": ("impact-aware multi-currency hedging", "tier adverse selection (C3)"),
    "I3": ("fair last look from the HJB, on C3", "tier adverse selection (C3)"),
}
# the risk layer (docs/prereg.md, its note): the layer against C3 on three daily measures, Holm over the three; each
# part alone against C3 as context
LAYER = "C3 with the risk layer"
RISK_BASE = "tier adverse selection (C3)"
RISK = {"R1": (LAYER, "total"), "R2": (LAYER, "max_drawdown"), "R3": (LAYER, "var_exceed")}
RISK_PARTS = ("C3, market scaling only", "C3, drawdown control only", "C3, position caps only")
# the registered comparators of C8, C10 and C11 (docs/prereg.md, amendment before C8, C10 and C11), outside Holm's
# correction: (label, run of A, policy A, run of B, policy B), paired on common days across runs where needed
REGISTERED = [
    ("C8, registered comparator", "c8-memory", "memory-aware quoting (Hawkes state)", "apr-jun",
     "multi-currency optimal"),
    ("C10, registered comparator", "c10-hit-ratio", "hit-ratio targeting", "c10-hit-ratio", "multi-currency optimal"),
    ("C11, registered comparator", "c11-policy-search", "policy search (cross-entropy, residuals of C3)", "apr-jun",
     "multi-currency optimal"),
]
# one policy in two runs on the same days and streams: identical daily P&L shows the streams are common
SAME_POLICY = [("c8-memory", "tier adverse selection (C3)", "apr-jun", "multi-currency + tier adverse selection"),
               ("c11-policy-search", "tier adverse selection (C3)", "apr-jun", "multi-currency + tier adverse selection")]
USD_K = 100 / 1e3


def day_means(runs, metric):
    return runs.groupby(["day", "policy"])[metric].mean().unstack("policy")


def paired(d):
    """Day-level paired t-test. A difference that is not finite on some day (a policy whose P&L diverged) makes the
    comparison invalid: no test, and it is kept out of Holm's correction."""
    d = np.asarray(d, dtype=float)
    n = d.size
    if not np.isfinite(d).all():
        return dict(n_days=int(n), mean=None, se=None, t=None, p=None, invalid=True,
                    nonfinite_days=int((~np.isfinite(d)).sum()))
    mean, se = d.mean(), d.std(ddof=1) / np.sqrt(n)
    t = mean / se if se > 0 else np.inf
    return dict(n_days=int(n), mean=float(mean), se=float(se), t=float(t), p=float(2 * stats.t.sf(abs(t), n - 1)))


def holm(pvals, alpha=0.05):
    order = np.argsort(pvals)
    m = len(pvals)
    reject = np.zeros(m, bool)
    for rank, i in enumerate(order):
        if pvals[i] <= alpha / (m - rank):
            reject[i] = True
        else:
            break
    return reject


def analyse(runs, comparisons=COMPARISONS):
    total = day_means(runs, "total")
    out = {}
    for cid, (a, b) in comparisons.items():
        if a in total and b in total:
            res = paired(total[a] - total[b])
            ok = not res.get("invalid")
            res.update(a=a, b=b, mean_usd_k=res["mean"] * USD_K if ok else None,
                       se_usd_k=res["se"] * USD_K if ok else None)
            for metric in ("risk_1h", "internalisation", "hedge_spread", "hedge_impact", "inventory", "spread"):
                dm = day_means(runs, metric)
                res[f"{metric}_a"], res[f"{metric}_b"] = float(dm[a].mean()), float(dm[b].mean())
            res["daily_pnl_sd_a_usd_k"] = float(total[a].std(ddof=1) * USD_K)
            res["daily_pnl_sd_b_usd_k"] = float(total[b].std(ddof=1) * USD_K)
            out[cid] = res
    _holm_valid(out)
    return out


def _risk_pair(runs, a, b, metric):
    r = paired(day_means(runs, metric)[a] - day_means(runs, metric)[b])
    r.update(a=a, b=b, metric=metric)
    if metric != "var_exceed" and not r.get("invalid"):
        r.update(mean_usd_k=r["mean"] * USD_K, se_usd_k=r["se"] * USD_K)
    return r


def analyse_risk(runs):
    """R1-R3: the layer minus C3 in daily P&L, the day's largest intraday drawdown and its hourly VaR breaches (day-level
    paired t-tests), Holm over the three; 'better' when Holm rejects and the layer's P&L is higher or its drawdown and
    breaches lower. Context: each part alone against C3, in P&L and drawdown."""
    pols = set(runs["policy"])
    if not {LAYER, RISK_BASE} <= pols:
        return {}, {}
    fam = {cid: _risk_pair(runs, a, RISK_BASE, metric) for cid, (a, metric) in RISK.items()}
    _holm_valid(fam)
    for cid, r in fam.items():
        if not r.get("invalid"):
            r["better"] = bool(r["holm_reject_at_5pct"]
                               and (r["mean"] > 0 if RISK[cid][1] == "total" else r["mean"] < 0))
    ctx = {}
    for p in RISK_PARTS:
        if p in pols:
            for m in ("total", "max_drawdown"):
                ctx[f"{p}: {m}"] = _risk_pair(runs, p, RISK_BASE, m)
    return fam, ctx


def _holm_valid(out):
    """Holm's correction over the valid comparisons of `out`; invalid ones get no verdict."""
    ids = [c for c in out if not out[c].get("invalid")]
    rej = holm(np.array([out[c]["p"] for c in ids])) if ids else []
    for c, r in zip(ids, rej):
        out[c]["holm_reject_at_5pct"] = bool(r)
        out[c]["beats"] = bool(r and out[c]["mean"] > 0)
    for c in out:
        if out[c].get("invalid"):
            out[c]["holm_reject_at_5pct"], out[c]["beats"] = None, False
    return len(ids)


def _line(cid, r):
    if r.get("invalid"):
        return f"{cid} {r['a']} - {r['b']}: invalid, P&L not finite on {r['nonfinite_days']} of {r['n_days']} days"
    return (f"{cid} {r['a']} - {r['b']}: {r['mean_usd_k']:,.1f} +- {r['se_usd_k']:,.1f} USD k/day, t {r['t']:.2f}, "
            f"p {r['p']:.2g} (n={r['n_days']})")


def kupiec(x, n, p=0.01):
    """Kupiec's proportion-of-failures test: likelihood ratio and p-value for x exceedances in n at coverage p."""
    if n == 0:
        return None, None
    phat = x / n
    ll0 = (n - x) * np.log(1 - p) + x * np.log(p)
    ll1 = (n - x) * np.log(1 - phat) + (x * np.log(phat) if x > 0 else 0.0) if phat < 1 else 0.0
    lr = -2 * (ll0 - ll1)
    return float(lr), float(stats.chi2.sf(lr, 1))


def policy_table(runs):
    tiers = sorted({int(c.split("_")[-1]) for c in runs.columns if c.startswith("fills_")})
    rows = {}
    for pol, g in runs.groupby("policy"):
        d = g.groupby("day")
        r = {k: float(d[k].mean().mean()) for k in ("total", "spread", "inventory", "hedge_spread", "hedge_impact",
                                                     "internalisation", "risk_1h", "client_volume")}
        r["daily_pnl_sd"] = float(d["total"].mean().std(ddof=1))
        if "var_exceed" in g:
            x, n = int(g["var_exceed"].sum()), int(g["var_hours"].sum())
            lr, pv = kupiec(x, n)
            r.update(var_exceed=x, var_hours=n, var_rate=x / n if n else None, kupiec_lr=lr, kupiec_p=pv)
        for t in tiers:
            vol = g[f"volume_by_tier_{t}"].sum()
            for h in (1, 60, 300):
                col = f"markout_num_{h}s_{t}"
                if col in g:
                    r[f"markout_{h}s_{t}"] = float(g[col].sum() / vol) if vol > 0 else None
            hit = g[f"fills_{t}"].sum() + g[f"rejects_{t}"].sum()
            r[f"reject_rate_{t}"] = float(g[f"rejects_{t}"].sum() / hit) if hit > 0 else None
        rows[pol] = r
    return rows


def main(folder):
    folder = Path(folder)
    runs = pd.read_parquet(folder / "runs.parquet")
    risk, risk_parts = analyse_risk(runs)
    result = dict(comparisons=analyse(runs), context=analyse(runs, CONTEXT), full=analyse(runs, FULL),
                  third=analyse(runs, THIRD), risk=risk, risk_parts=risk_parts, policies=policy_table(runs),
                  n_days=int(runs["day"].nunique()),
                  days=sorted(runs["day"].unique().tolist()),
                  seeds_per_day=int(runs.groupby("day")["seed"].nunique().min()))
    (folder / "comparisons.json").write_text(json.dumps(result, indent=1))
    for cid, r in {**result["comparisons"], **result["context"], **result["full"], **result["third"]}.items():
        print(_line(cid, r))
    for cid, r in {**risk, **risk_parts}.items():
        print(cid, r.get("metric"), "invalid" if r.get("invalid") else
              f"{r['mean']:+.4g} +- {r['se']:.2g} (p {r['p']:.2g}){', better' if r.get('better') else ''}")


def combine(folders, out, family="comparisons"):
    """Holm's correction across every comparison of `family` ("comparisons": the registered first family; "full":
    the second family of full methods, docs/prereg.md) run in any of `folders`."""
    allc = {}
    for f in folders:
        c = json.loads((Path(f) / "comparisons.json").read_text()).get(family, {})
        for cid, r in c.items():
            allc[cid] = dict(r, folder=str(f))
    allc = dict(sorted(allc.items()))
    n = _holm_valid(allc)
    Path(out).write_text(json.dumps(dict(comparisons=allc, n_comparisons=n), indent=1))
    for c, r in allc.items():
        print(_line(c, r) + ("" if r.get("invalid") else
                             f", Holm {'reject' if r['holm_reject_at_5pct'] else 'keep'}"))


def registered(full, out):
    """Secondary results outside Holm's correction: the registered comparators of C8, C10 and C11, with the check that
    C3's policy has the same daily P&L in the runs being paired."""
    full, totals = Path(full), {}

    def total(folder):
        if folder not in totals:
            p = full / folder / "runs.parquet"
            totals[folder] = day_means(pd.read_parquet(p), "total") if p.exists() else None
        return totals[folder]
    res = {}
    for label, fa, a, fb, b in REGISTERED:
        ta, tb = total(fa), total(fb)
        if ta is None or tb is None or a not in ta or b not in tb:
            res[label] = "not run"
            continue
        days = ta.index.intersection(tb.index)
        r = paired(ta.loc[days, a] - tb.loc[days, b])
        ok = not r.get("invalid")
        r.update(a=f"{a} ({fa})", b=f"{b} ({fb})", mean_usd_k=r["mean"] * USD_K if ok else None,
                 se_usd_k=r["se"] * USD_K if ok else None)
        res[label] = r
        print(_line(label, r))
    checks = {}
    for fa, a, fb, b in SAME_POLICY:
        ta, tb = total(fa), total(fb)
        if ta is not None and tb is not None and a in ta and b in tb:
            checks[f"{a} ({fa}) vs {b} ({fb})"] = float((ta[a] - tb[b]).abs().max())
    print("same policy, largest daily difference (bp x USD m):", checks)
    Path(out).write_text(json.dumps(dict(registered=res, same_policy_max_abs_diff=checks), indent=1))


if __name__ == "__main__":
    if sys.argv[1] == "combine":
        combine(sys.argv[3:], sys.argv[2])
    elif sys.argv[1] == "combine2":
        combine(sys.argv[3:], sys.argv[2], family="full")
    elif sys.argv[1] == "combine3":
        combine(sys.argv[3:], sys.argv[2], family="third")
    elif sys.argv[1] == "registered":
        registered(sys.argv[2], sys.argv[3])
    else:
        main(sys.argv[1])
