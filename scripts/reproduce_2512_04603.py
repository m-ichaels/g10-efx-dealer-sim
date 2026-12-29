"""M10 acceptance: reproduce arXiv:2512.04603 (FX market making with internal liquidity) from g10desk/internal.py.

- Fig. 3: the execution boundary q*(rho~) of the iceberg and TWAP clients at t = 0 on the 41-point grid the digitised
  figure suggests, against the digitised values of the paper; acceptance: within one inventory unit at
  95% or more of the points. With the solver's convergence (finer step, wider grid) and the horizon's effect.
- The text's execution regions at rho~ = 0 (iceberg q < -1, TWAP q < 0, full amount q < 5).
- Tables 1 and 2 by Monte Carlo (5,000 paths a cell, the paper's Section 4 settings), with each difference in units of
  the combined standard error (the paper's from its printed standard deviation over 5,000 paths), and the sigma each
  printed P&L standard deviation implies (sigma is not stated in the paper).
- Fig. 4 consistency: internal-exchange volume and the P&L without an internal exchange.

Output: results/reproductions/2512.04603.json. Client flow is the paper's model, not data.
"""
import json
import re
import sys
import time
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from g10desk import internal as il                                       # noqa: E402

RHOS = np.round(np.arange(-1, 1.0001, 0.05), 2)
COLUMNS = (-0.2, 0.0, 0.2)
ALGO_NAMES = {"Iceberg": "iceberg", "TWAP": "twap", "FA": "full amount"}
N_PATHS = 5000
TO_KUSD = 0.1                                   # bp x USD m -> thousand USD


def paper():
    d = json.loads((ROOT / "docs" / "papers" / "2512.04603.json").read_text(encoding="utf-8"))
    text = " ".join(d["examples"][3]["figures_only"])
    fig3 = {"iceberg": json.loads(re.search(r"Iceberg = (\[[^\]]*\])", text).group(1)),
            "twap": json.loads(re.search(r"TWAP = (\[[^\]]*\])", text).group(1))}
    tables = {}
    for r in d["examples"][4]["reported_results"]:
        table, algo, strat, col, measure = r["quantity"].split(" | ")
        rho = float(re.search(r"rho = ([-\d.]+)", col).group(1))
        tables[(int(table[-1]), algo, strat.lower()[:5], rho, measure)] = r["value"]
    return fig3, tables


def boundaries(algo, **kw):
    return [il.solve(algo, r, **kw).q_star() for r in RHOS]


def compare(ours, theirs):
    o, t = np.array(ours), np.array(theirs)
    return dict(exact=int((o == t).sum()), within_one=int((np.abs(o - t) <= 1).sum()), n=int(t.size),
                misses=[[float(r), int(a), int(b)] for r, a, b in zip(RHOS, o, t) if a != b])


def margin(sol, algo, rho, q, l):
    """(M h - h)(q, l) at t = 0: zero inside the execution region, negative outside; how close a point is to a tie."""
    lbar, p = il.ALGOS[algo][:2]
    i = q + sol.q_max
    if l == 1:
        nxt = p * sol.h[i + 1, sol.col(lbar)] + (1 - p) * sol.h[i + 1, sol.col(0)]
    else:
        nxt = sol.h[i + 1, sol.col(l - 1)]
    return float(nxt - rho - sol.h[i, sol.col(l)])


def fig3_part(fig3):
    t0 = time.time()
    ours = {a: boundaries(a) for a in ("iceberg", "twap")}
    per_solve = (time.time() - t0) / (2 * RHOS.size)
    out = dict(rho_tilde=RHOS.tolist(), ours=ours, paper=fig3, seconds_per_solve=per_solve,
               settings=dict(q_max=30, dt=0.01, horizon=il.T))
    out["comparison"] = {a: compare(ours[a], fig3[a]) for a in ours}
    n = sum(c["n"] for c in out["comparison"].values())
    within = sum(c["within_one"] for c in out["comparison"].values())
    out["share_within_one"] = within / n
    out["accepted"] = within / n >= 0.95
    out["convergence"] = {name: {a: boundaries(a, **kw) == ours[a] for a in ours}
                          for name, kw in (("dt 0.005", dict(dt=0.005)), ("q_max 40", dict(q_max=40)))}
    out["horizon"] = {str(hz): {a: compare(boundaries(a, dt=0.05, horizon=hz), fig3[a])["exact"] for a in ours}
                      for hz in (150, 300, 600, 1200)}
    return out


def anchors():
    out = {}
    for name, algo, l, stated in (("iceberg", "iceberg", 1, -2), ("twap", "twap", 1, -1),
                                  ("full amount, l = 10", "full amount", 10, 4), ("full amount, l = 1", "full amount",
                                                                                  1, 4)):
        sol = il.solve(algo, 0.0)
        q = sol.q_star(l)
        out[name] = dict(q_star=q, paper=stated, margin_at_paper_q_star=margin(sol, algo, 0.0, stated, l))
    return out


def tables_part(tables):
    as_sol = il.solve(il.NO_ORDER, 0.0)
    cells = {}
    for label, algo in ALGO_NAMES.items():
        lbar = il.ALGOS[algo][0]
        for rho in COLUMNS:
            sol = il.solve(algo, rho)
            for strat, pol in (("optim", il.optimal_policy(sol)), ("naive", il.naive_policy(as_sol, lbar, rho))):
                r = il.simulate(pol, algo, rho, n_paths=N_PATHS, seed=1)
                pnl = r["edge"] * TO_KUSD
                f = r["first"]
                key = f"{label} | {strat} | {rho:+.1f}"
                p_mean = tables.get((1, label, strat, rho, "P&L mean"))
                p_sd = tables.get((1, label, strat, rho, "P&L standard deviation"))
                se = pnl.std(ddof=1) / np.sqrt(pnl.size)
                se_paper = p_sd / np.sqrt(N_PATHS) if p_sd else None
                var_edge = (r["edge"].var(ddof=1))
                q2 = r["q2"].mean()
                sigma = None
                if p_sd and (p_sd / TO_KUSD) ** 2 > var_edge:
                    sigma = float(np.sqrt(((p_sd / TO_KUSD) ** 2 - var_edge) / q2))
                cells[key] = dict(
                    pnl_mean=float(pnl.mean()), pnl_se=float(se), paper_pnl_mean=p_mean, paper_pnl_sd=p_sd,
                    diff_in_combined_se=(float((pnl.mean() - p_mean) / np.hypot(se, se_paper)) if p_mean else None),
                    sigma_implied_bp_per_root_s=sigma, mean_int_q2=float(q2), edge_sd_kusd=float(np.sqrt(var_edge)
                                                                                                 * TO_KUSD),
                    first_fill_mean=(float(np.nanmean(f)) if np.isfinite(f).any() else None),
                    first_fill_sd=(float(np.nanstd(f)) if np.isfinite(f).any() else None),
                    share_never=float(np.isnan(f).mean()), share_at_zero=float(np.nanmean(f == 0)),
                    paper_first_fill_mean=tables.get((2, label, strat, rho, "time to first fill mean"),
                                                     tables.get((2, label, strat, rho, "time to first fill"))),
                    paper_first_fill_sd=tables.get((2, label, strat, rho, "time to first fill standard deviation")),
                    takes_per_path=float(r["takes"].mean()))
    return cells


def fig4_part():
    as_sol = il.solve(il.NO_ORDER, 0.0)
    bid, ask = as_sol.depths()
    col = as_sol.col(0)
    no_ix = (np.repeat(bid[:, [col], :], 2, axis=1), np.repeat(ask[:, [col], :], 2, axis=1),
             np.zeros((bid.shape[0], 2), dtype=bool), True)
    r = il.simulate(no_ix, "iceberg", 0.0, n_paths=N_PATHS, seed=1)
    opt = il.simulate(il.optimal_policy(il.solve("iceberg", 0.0)), "iceberg", 0.0, n_paths=N_PATHS, seed=1)
    p = il.ALGOS["iceberg"][1]
    return dict(no_ix_pnl_usd_per_s=float(r["edge"].mean() * 100 / il.T), paper_no_ix=12.77,
                optimal_ix_volume_usd_m_per_s=float(opt["takes"].mean() / il.T), paper_optimal_ix_volume=0.0210,
                iceberg_expected_total_units=1 / (1 - p),
                seconds_to_exhaust_at_paper_naive_volume=float(1 / (1 - p) / 0.137))


def main():
    fig3, tables = paper()
    res = dict(paper="arXiv:2512.04603", fig3=fig3_part(fig3), text_anchors=anchors())
    res["tables"] = tables_part(tables)
    res["fig4"] = fig4_part()
    path = ROOT / "results" / "reproductions" / "2512.04603.json"
    path.write_text(json.dumps(res, indent=1))
    f3 = res["fig3"]
    print("Fig. 3:", {a: (c["exact"], c["within_one"], c["n"]) for a, c in f3["comparison"].items()},
          "within one:", f"{f3['share_within_one']:.0%}", "accepted:", f3["accepted"],
          f"({f3['seconds_per_solve']:.2f} s a solve)")
    print("convergence:", f3["convergence"], "horizon (exact matches):", f3["horizon"])
    print("anchors:", res["text_anchors"])
    def fmt(x, spec):
        return "n/a" if x is None else (x if isinstance(x, str) else format(x, spec))
    for k, c in res["tables"].items():
        print(f"{k}: P&L {c['pnl_mean']:.3f} ({c['pnl_se']:.3f}) paper {c['paper_pnl_mean']} "
              f"[{fmt(c['diff_in_combined_se'], '+.1f')} SE]  first fill {fmt(c['first_fill_mean'], '.1f')} "
              f"(zero {c['share_at_zero']:.2f}, never {c['share_never']:.2f}) paper {c['paper_first_fill_mean']}  "
              f"takes {c['takes_per_path']:.1f}  sigma {fmt(c['sigma_implied_bp_per_root_s'], '.3f')}")
    print("Fig. 4:", res["fig4"])


if __name__ == "__main__":
    main()
