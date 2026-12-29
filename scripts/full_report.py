"""Build results/full/report.html (and its figures) from the results files only: the pre-registered comparisons with
Holm's correction, robustness, the secondary set, the VaR backtest, the reproductions and the data checks. A
comparison or run that has not been made is reported as not run."""
import base64
import html
import json
import sys
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
FULL = ROOT / "results" / "full"
OUT = FULL / "report"
SERIES = ["#2a78d6", "#eb6834", "#1baf7a", "#eda100", "#e87ba4", "#008300", "#6250d6", "#e34948"]
INK, INK2, MUTED, GRID, AXIS, SURFACE = "#0b0b0b", "#52514e", "#898781", "#e1e0d9", "#c3c2b7", "#fcfcfb"
plt.rcParams.update({
    "figure.facecolor": SURFACE, "axes.facecolor": SURFACE, "savefig.facecolor": SURFACE, "font.size": 9,
    "font.family": ["Segoe UI", "DejaVu Sans"], "axes.edgecolor": AXIS, "axes.labelcolor": INK2,
    "xtick.color": MUTED, "ytick.color": MUTED, "axes.grid": True, "grid.color": GRID, "grid.linewidth": 0.6,
    "axes.spines.top": False, "axes.spines.right": False, "lines.linewidth": 2, "legend.frameon": False,
    "axes.titlesize": 10, "axes.titlecolor": INK, "axes.titleweight": "semibold", "axes.titlelocation": "left"})
USD_K = 100 / 1e3
PRE = {"C1": "multi-currency against single-currency risk", "C2": "optimal skew and hedging against back-to-back",
       "C3": "pricing each tier's adverse selection", "C4": "symmetric last look (100 ms) against none",
       "C5": "last-look tolerance optimised (fair protocol, reputation world)",
       "C6": "hedging aware of the desk's transient impact (arXiv:2601.13421)",
       "C7": "client toxicity learnt online, with toxicity-gated externalisation",
       "C8": "quoting from the Hawkes state (memory-aware)", "C9": "client flow as a signal",
       "C10": "hit-ratio targeting in the win-ratio reputation world",
       "C11": "learning challenger: walk-forward policy search over the control rule's residuals"}
VARIANTS = [("capacity-0.5", "flow x0.5"), ("capacity-2", "flow x2"), ("capacity-4", "flow x4"),
            ("informed-0.5", "informed shares x0.5"), ("informed-1.5", "informed shares x1.5"),
            ("hit-0.5", "hit ratios x0.5"), ("hit-1.5", "hit ratios x1.5"), ("spread-0.5", "pair spreads x0.5"),
            ("spread-1.5", "pair spreads x1.5"), ("placebo", "placebo: tiers' estimates shuffled")]


def load(path):
    p = FULL / path
    return json.loads(p.read_text()) if p.exists() else None


def k(x, nd=1):
    return "n/a" if x is None else f"{x * USD_K:,.{nd}f}"


def img(name, alt):
    data = base64.b64encode((OUT / name).read_bytes()).decode()
    return (f'<figure><img src="data:image/png;base64,{data}" alt="{html.escape(alt)}">'
            f'<figcaption>{html.escape(alt)}</figcaption></figure>')


def fig_forest(rows):
    fig, ax = plt.subplots(figsize=(8, 0.42 * len(rows) + 1.2))
    for i, (cid, r) in enumerate(rows):
        y = len(rows) - 1 - i
        if r is None or r.get("invalid"):
            ax.text(0, y, f"{cid}: {'not run' if r is None else 'invalid (P&L diverged)'}", va="center", fontsize=8,
                    color=MUTED)
            continue
        m, se = r["mean"] * USD_K, r["se"] * USD_K
        color = SERIES[0] if r.get("holm_reject_at_5pct") else MUTED
        ax.errorbar(m, y, xerr=1.96 * se, fmt="o", color=color, ms=5, capsize=3, lw=1.5)
    ax.axvline(0, color=AXIS, lw=1)
    ax.set_yticks(range(len(rows)), [cid for cid, _ in rows][::-1])
    ax.set_xlabel("difference in mean daily P&L, USD thousands a day (simulated flow), 95% interval")
    ax.set_title("Pre-registered comparisons, 1 Apr - 30 Jun 2026 (blue: survives Holm's correction)")
    fig.tight_layout()
    fig.savefig(OUT / "fig_forest.png", dpi=150)
    plt.close(fig)


def fig_robust(table):
    fig, axes = plt.subplots(1, 4, figsize=(11, 3.6), sharey=True)
    labels = ["base"] + [lab for _, lab in VARIANTS]
    for ax, cid in zip(axes, ("C1", "C2", "C3", "C4")):
        for i, lab in enumerate(labels):
            r = table.get(lab, {}).get(cid)
            if r is None:
                continue
            ax.errorbar(r["mean"] * USD_K, len(labels) - 1 - i, xerr=1.96 * r["se"] * USD_K, fmt="o",
                        color=SERIES[0] if i == 0 else SERIES[1], ms=4, capsize=2, lw=1)
        ax.axvline(0, color=AXIS, lw=1)
        ax.set_title(cid)
        ax.set_xlabel("USD k a day")
    axes[0].set_yticks(range(len(labels)), labels[::-1], fontsize=7.5)
    fig.suptitle("Each comparison under each robustness run (desk recalibrated each time; 95% intervals)",
                 x=0.01, ha="left", fontsize=10, fontweight="semibold")
    fig.tight_layout()
    fig.savefig(OUT / "fig_robust.png", dpi=150)
    plt.close(fig)


def fig_daily(runs):
    if runs is None:
        return False
    d = runs.groupby(["day", "policy"])["total"].mean().unstack("policy")
    fig, ax = plt.subplots(figsize=(9, 3.6))
    for i, p in enumerate(["back-to-back", "warehouse to a limit", "single-currency optimal", "multi-currency optimal",
                           "multi-currency + tier adverse selection"]):
        if p in d:
            ax.plot(pd.to_datetime(d.index), d[p].cumsum() * USD_K / 1e3, color=SERIES[i], label=p, lw=1.6)
    ax.set_ylabel("cumulative P&L, USD m (simulated flow)")
    ax.set_title("Cumulative P&L over the primary sample, mean of four streams a day")
    ax.legend(fontsize=7.5, ncol=3, loc="upper left")
    fig.tight_layout()
    fig.savefig(OUT / "fig_daily.png", dpi=150)
    plt.close(fig)
    return True


def fig_gamma(g):
    if g is None:
        return False
    xs = sorted(float(x) for x in g["internalisation_by_gamma"])
    ys = [g["internalisation_by_gamma"][str(x) if str(x) in g["internalisation_by_gamma"] else repr(x)] * 100
          for x in xs]
    fig, ax = plt.subplots(figsize=(6, 3.2))
    ax.plot(xs, ys, "o-", color=SERIES[0], ms=4)
    ax.axhline(g["target"] * 100, color=MUTED, ls=":")
    ax.axvline(g["gamma"], color=MUTED, ls="--")
    ax.set_xscale("log")
    ax.set(xlabel="risk aversion gamma (1 / (bp x USD m))", ylabel="risk internalised, %",
           title=f"Gamma fixed at {g['gamma']:.3g} for 80% internalisation on calibration days")
    fig.tight_layout()
    fig.savefig(OUT / "fig_gamma.png", dpi=150)
    plt.close(fig)
    return True


def comp_table(rows):
    out = []
    for cid, r in rows:
        if r is None or r.get("invalid"):
            what = ("not run" if r is None else
                    f"invalid: the policy's P&L is not finite on {r['nonfinite_days']} of {r['n_days']} days")
            out.append(f"<tr><td>{cid}</td><td>{html.escape(PRE.get(cid, ''))}</td><td colspan=5>{what}</td></tr>")
            continue
        verdict = "beats" if r.get("beats") else ("survives, negative" if r.get("holm_reject_at_5pct") else "no")
        out.append(f"<tr><td>{cid}</td><td>{html.escape(PRE.get(cid, ''))}</td><td>{k(r['mean'])}</td>"
                   f"<td>{k(r['se'])}</td><td>{r['t']:.2f}</td><td>{r['p']:.2g}</td><td>{verdict}</td></tr>")
    return ("<table><thead><tr><th>id</th><th>comparison (A minus B)</th><th>USD k a day</th><th>SE</th><th>t</th>"
            "<th>p</th><th>A beats B after Holm</th></tr></thead><tbody>" + "".join(out) + "</tbody></table>")


def policy_table(pol):
    if not pol:
        return "<p>not run</p>"
    rows = []
    for name, r in pol.items():
        var = (f"{r['var_exceed']}/{r['var_hours']} ({r['var_rate'] * 100:.2f}%), Kupiec p {r['kupiec_p']:.2g}"
               if r.get("var_hours") else "n/a")
        rows.append(f"<tr><td>{html.escape(name)}</td><td>{k(r['total'])}</td><td>{k(r['daily_pnl_sd'])}</td>"
                    f"<td>{k(r['spread'])}</td><td>{k(r['inventory'])}</td>"
                    f"<td>{k(r['hedge_spread'] + r['hedge_impact'])}</td><td>{r['internalisation'] * 100:.0f}%</td>"
                    f"<td>{k(r['risk_1h'])}</td><td>{var}</td></tr>")
    return ("<table><thead><tr><th>policy</th><th>mean daily P&amp;L</th><th>SD across days</th><th>spread capture</th>"
            "<th>inventory</th><th>hedging cost</th><th>internalised</th><th>risk carried (1-h SD)</th>"
            "<th>hourly 99% VaR exceedances</th></tr></thead><tbody>" + "".join(rows) + "</tbody></table>")


def main():
    OUT.mkdir(parents=True, exist_ok=True)
    holm = load("holm.json")
    base = load("apr-jun/comparisons.json")
    comps = (holm or {}).get("comparisons", {})
    rows = [(cid, comps.get(cid)) for cid in PRE]
    fig_forest(rows)
    robust = {"base": (base or {}).get("comparisons", {})}
    for folder, label in VARIANTS:
        c = load(f"robust-{folder}/comparisons.json")
        if c:
            robust[label] = c["comparisons"]
    fig_robust(robust)
    runs_path = FULL / "apr-jun" / "runs.parquet"
    has_daily = fig_daily(pd.read_parquet(runs_path) if runs_path.exists() else None)
    g = load("apr-jun/cache/gamma.json")
    has_gamma = fig_gamma(g)
    secondary = {}
    for folder in ("jul-oct", "jul-oct-c6", "jul-oct-c7"):
        c = load(f"{folder}/comparisons.json")
        if c:
            secondary.update({cid: r for cid, r in c["comparisons"].items() if cid not in ("C4", "C5")})
    rep = json.loads((ROOT / "results" / "reproductions" / "2112.02269.json").read_text()) \
        if (ROOT / "results" / "reproductions" / "2112.02269.json").exists() else None
    sign_rows = []
    for cid in ("C1", "C2", "C3", "C4"):
        signs = [robust[lab][cid]["mean"] > 0 for lab in robust if lab not in ("base", "placebo: tiers' estimates shuffled")
                 and cid in robust[lab]]
        sign_rows.append(f"<tr><td>{cid}</td><td>{sum(signs)} of {len(signs)}</td></tr>")
    stab = load("c6-impact/stability.json")
    c6_note = ""
    if stab and (comps.get("C6") or {}).get("invalid"):
        med = stab["keff_over_two_a_median"].values()
        c6_note = f"""<p><b>Why C6 is invalid.</b> arXiv:2601.13421's stationary rule hedges on
-(2A - k(1 - B0)) q - B0 x, which needs the desk's inventory aversion 2A to exceed its own price impact net of decay,
k(1 - B0). At the gamma fixed for 80% internalisation the C6 world violates this in every currency on
{stab['days_with_an_unstable_currency']} of {stab['n_days']} days (k(1 - B0) / 2A has medians
{min(med):.1f}-{max(med):.1f} across currencies), so the rule adds to positions and the hedge diverges
(scripts/c6_stability.py). The comparison is reported as invalid and kept out of Holm's correction.</p>"""
    css = (ROOT / "scripts" / "proto_report.py").read_text().split('CSS = """')[1].split('"""')[0]
    parts = [f"""<!doctype html><html lang="en"><head><meta charset="utf-8">
<meta name="viewport" content="width=device-width,initial-scale=1"><title>G10 eFX desk results</title>
<style>{css}</style></head><body><main>
<h1>G10 eFX desk: full-year results</h1>
<p class="lede">The desk of the prototype, calibrated to published figures, on every complete trading day from 1 April to
30 June 2026 (histdata.com ticks with millisecond timestamps, equal tick for tick to Dukascopy's after the per-week
clock correction), every policy on the same four simulated
client streams a day, calibration walk-forward on the 20 previous days, comparisons fixed in advance in
docs/prereg.md.</p>
<div class="note"><b>Client flow is simulated.</b> No public client data exists. Tier sizes, hit curves and the pair mix
come from published figures (docs/calibration.md); informed shares, Hawkes memory and the desk's size are assumptions
that the robustness runs move. Every P&amp;L figure is conditional on that flow.</div>
<h2>1. Pre-registered comparisons</h2>
{img("fig_forest.png", "Mean daily P&L difference, A minus B, with 95% intervals from day-level paired differences.")}
<div class="wrap">{comp_table(rows)}</div>
<p class="small">Holm's correction over every comparison run ({(holm or {}).get('n_comparisons', 0)}). Day-level paired
t-tests on {base['n_days'] if base else 'n/a'} days with {base['seeds_per_day'] if base else 'n/a'} streams a day
averaged within each day.</p>
{c6_note}
<h2>2. Policies on the primary sample</h2>
<div class="wrap">{policy_table((base or {}).get('policies'))}</div>
"""]
    if has_daily:
        parts.append(img("fig_daily.png", "Cumulative P&L over the 60 days, mean of four streams a day."))
    if has_gamma:
        parts.append(img("fig_gamma.png", "Risk internalised by the multi-currency rule against gamma on the five "
                                          "calibration days before 1 April; gamma fixed where it crosses 80%."))
    parts.append(f"""<h2>3. Robustness</h2>
{img("fig_robust.png", "C1-C4 under each robustness run, with the base run on top.")}
<table class="narrow"><thead><tr><th>comparison</th><th>positive in the capacity and sensitivity runs</th></tr></thead>
<tbody>{''.join(sign_rows)}</tbody></table>
<h2>4. Secondary set: 1 Jul - 23 Oct 2026 (whole-second timestamps)</h2>
<div class="wrap">{comp_table([(cid, r) for cid, r in secondary.items()]) if secondary else '<p>not run</p>'}</div>
<h2>5. Reproductions</h2>
""")
    if rep:
        g1 = rep["by_gamma"].get("0.002")
        parts.append(f"""<p>arXiv:2112.02269's EURUSD example through this repository's quadratic approximation and
simulator: top-of-book spreads {g1['tob_spread_less_sensitive']:.3f} and {g1['tob_spread_price_sensitive']:.3f} bp against
the printed 0.55 and 0.26; turnover {g1['turnover_eur_bn_per_day']:.1f} bn EUR a day against about 10; maximum turnover
{rep['max_turnover_eur_bn']:.1f} bn against about 31. arXiv:2601.13421: one currency without hedging gives
omega = sigma sqrt(2 gamma xi), 558 a day against the printed 560 (tests/test_papers.py).</p>""")
    parts.append("""<h2>6. Limits</h2><ul>
<li>Client flow is simulated; informed shares, Hawkes memory and the desk's size are assumptions.</li>
<li>The hedge venue is Dukascopy's book, a retail ECN, wider than primary interbank venues.</li>
<li>C8 uses a memory-aware form of the quadratic approximation, not the paper's Volterra-Riccati rule; C11 is a policy
search over residuals, not PPO or SAC with the Hawkes-structured network of arXiv:2610.16524. Both, and C10, are
compared with C3's policy, on which each is built; the registered comparators are reported outside Holm's correction
(docs/prereg.md, amendment before C8, C10 and C11).</li></ul>
</main></body></html>""")
    (OUT / "index.html").write_text("".join(parts), encoding="utf-8")
    print(OUT / "index.html")


if __name__ == "__main__":
    main()
