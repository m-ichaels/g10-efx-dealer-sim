"""The first family's core comparisons (C1-C4) and the risk layer on the registered stress days (docs/prereg.md, Sample,
and the notes of 2 Nov 2026 on the stress days and the risk layer), each day reported on its own and never pooled.

Only each stress month was downloaded, so a day is calibrated walk-forward on the complete days of its month before it
(up to 20, at least one), with tier adverse selection from one probe stream on each of those days (each calibrated on
the month's days before it, the first on all of them), at the primary sample's registered gamma (the gamma rule needs
five calibrated days before the first evaluation day). The six policies of the first family's run and the risk layer's
six (harness.risk_layer_policies) on 4 common client streams a day, in the neutral world. C5-C11 need days before the
month (optimised settings, memory grids, trained residuals, client priors) and are not run. On 15 Jan 2015 histdata's
USDCHF has no ticks from 09:32 to 10:32 UTC, during the SNB move, so the risk layer also runs, as context, on
Dukascopy's ticks for that day (calibration unchanged). Client flow is simulated.

    python scripts/stress_days.py
"""
import datetime as dt
import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from g10desk import analysis, desk, flow, harness, overlay, seasonal   # noqa: E402
from g10desk.market import Window                                     # noqa: E402

OUT = ROOT / "results" / "full" / "stress"
DAYS = ("2015-01-15", "2016-10-06", "2016-10-07", "2025-04-03", "2025-04-04", "2025-04-07", "2025-04-08", "2025-04-09")
DUKASCOPY = {"2015-01-15"}                      # the risk layer also on Dukascopy's ticks (context)
EVENTS = {"2015-01-15": "the SNB ends the EUR/CHF floor: in Dukascopy's ticks USDCHF's first move beyond 50 bp comes at "
                        "09:30:58 UTC, its mid falls from 1.0219 at 09:30 to 0.7270 at 09:48 (-28.8%) and stands at "
                        "0.8754 at 10:00; histdata's USDCHF has no ticks from 09:32 to 10:32 UTC",
          "2016-10-06": "the day of the sterling flash crash, which came after the desk's day (GBPUSD's largest move "
                        "in histdata's ticks, 154 bp, at 23:13 UTC)",
          "2016-10-07": "the day after the sterling flash crash",
          "2025-04-03": "the first trading day after the US tariff announcement of 2 April"}
NOT_RUN = {"2024-08-04": "a Sunday",
           "2024-08-05": "fails the completeness check: USDJPY has no ticks in the 16, 17 and 20 h UTC hours",
           "2025-04-02": "no complete day of its month before it to calibrate on (1 Apr 2025 is not in the data)"}


def run_day(day, gamma):
    first = day.replace(day=1)
    per = harness.Period(first, day, OUT, lead_days=0)
    prior = [d for d in per.days if d < day][-harness.CAL_DAYS:]
    stats = [per.day_stats(d) for d in prior]
    cal = desk.calibrate(stats)
    num, den = np.zeros(len(flow.TIERS)), np.zeros(len(flow.TIERS))
    sums = []
    for d in prior:
        c = desk.calibrate([s for s in stats if s.day < d] or stats)
        n, m = desk.adverse_selection_sums(per.market(d), c, desk.policies(c, gamma=gamma)[3],
                                           7_000_000 + d.toordinal())
        num, den = num + n, den + m
        sums.append((n, m))
    mu, k_tier = desk.mu_from_sums(cal, num, den)
    # the risk layer: its forecast estimated on the month's earlier days; its settings by the rule's objective on them,
    # each with its nested calibration, its adverse selection from the days before it (none for the first) and its own
    # market scaling from the days before it (none for the first)
    fc = harness.layer_forecast(prior, OUT / "cache")
    probes = []
    for j, d in enumerate(prior):
        c = desk.calibrate([s for s in stats if s.day < d] or stats)
        mu_d = (desk.mu_from_sums(c, sum(x[0] for x in sums[:j]), sum(x[1] for x in sums[:j]))[0] if j
                else np.zeros_like(mu))
        md = per.market(d)
        st = flow.stream(4_000_000 + d.toordinal(), md, desk.LAT, c.pair_scale)
        s_d = (harness.layer_scaling(d, md, c, harness.layer_forecast(prior[:j], OUT / "cache")) if j
               else np.ones(md.value.shape[0]))
        probes.append((c, mu_d, md, st, s_d))
    settings, record = harness.layer_search(probes)
    rows = []
    for source, market in (("histdata", per.market(day)),) + (
            (("dukascopy", Window(day, harness.H0, harness.H1, desk.STEP_MS)),) if day_s_of(day) in DUKASCOPY else ()):
        pols = desk.policies(cal, gamma=gamma, mu=mu) if source == "histdata" else []
        pols += harness.risk_layer_policies(cal, mu, harness.layer_scaling(day, market, cal, fc), settings)
        for seed in harness.seeds_for(day):
            st = flow.stream(seed, market, desk.LAT, cal.pair_scale)
            for pol in pols:
                s = desk.summarise(cal, st, desk.simulate(market, cal, st, pol))
                row = {"day": day.isoformat(), "source": source, "seed": seed, "policy": pol.name}
                row.update({k: v for k, v in s.items() if np.ndim(v) == 0})
                rows.append(row)
    layer = dict(half_life_s=fc["half_life"], fff_harmonics=fc["p"], gamma_c3=settings["gamma_c3"],
                 gamma_layer=settings["gamma_layer"],
                 drawdown_limit_usd_k=settings["dd"] * analysis.USD_K if settings["dd"] else None,
                 drawdown_scale=settings["dmult"] if settings["dd"] else None,
                 caps_usd_m=None if settings["cap"] is None else np.round(settings["cap"], 2).tolist(), search=record)
    return pd.DataFrame(rows), [d.isoformat() for d in prior], k_tier, layer


def day_s_of(day):
    return day.isoformat()


def seed_mean_se(total, a, b):
    d = (total[a] - total[b]).to_numpy()
    return dict(a=a, b=b, mean_usd_k=float(d.mean() * analysis.USD_K),
                seed_se_usd_k=float(d.std(ddof=1) / np.sqrt(d.size) * analysis.USD_K), seeds=int(d.size))


def main():
    OUT.mkdir(parents=True, exist_ok=True)
    gamma = json.loads((ROOT / "results" / "full" / "apr-jun" / "cache" / "gamma.json").read_text())["gamma"]
    frames, days = [], {}
    for day_s in DAYS:
        df, prior, k_tier, limits = run_day(dt.date.fromisoformat(day_s), gamma)
        frames.append(df)
        hd = df[df.source == "histdata"]
        total = hd.pivot(index="seed", columns="policy", values="total")
        comps = {cid: seed_mean_se(total, *analysis.COMPARISONS[cid]) for cid in ("C1", "C2", "C3", "C4")}
        layer = {}
        for source, sub in df.groupby("source"):
            t = sub.pivot(index="seed", columns="policy", values="total")
            dd = sub.pivot(index="seed", columns="policy", values="max_drawdown")
            layer[source] = {name: dict(total=seed_mean_se(t, name, analysis.RISK_BASE),
                                        max_drawdown=seed_mean_se(dd, name, analysis.RISK_BASE))
                             for name in (analysis.LAYER, *analysis.RISK_PARTS)}
            layer[source]["C3"] = dict(total_usd_k=float(t[analysis.RISK_BASE].mean() * analysis.USD_K),
                                       max_drawdown_usd_k=float(dd[analysis.RISK_BASE].mean() * analysis.USD_K))
        days[day_s] = dict(event=EVENTS.get(day_s, ""), calibration_days=prior, comparisons=comps, risk_layer=layer,
                           layer_settings=limits,
                           totals_usd_k={p: float(total[p].mean() * analysis.USD_K) for p in total.columns},
                           internalisation_multi=float(hd[hd.policy == "multi-currency optimal"]["internalisation"].mean()))
        print(day_s, len(prior), "calibration days;", {c: f"{r['mean_usd_k']:+.1f} +- {r['seed_se_usd_k']:.1f}"
                                                         for c, r in comps.items()},
              {s: f"layer {v[analysis.LAYER]['total']['mean_usd_k']:+.1f} (drawdown "
                  f"{v[analysis.LAYER]['max_drawdown']['mean_usd_k']:+.1f})" for s, v in layer.items()}, flush=True)
    pd.concat(frames, ignore_index=True).to_parquet(OUT / "runs.parquet")
    (OUT / "stress.json").write_text(json.dumps(dict(
        gamma=gamma, note="thousand USD a day, simulated client flow; mean over 4 streams, SE across streams (client "
                          "flow only: one market day); each day on its own, never pooled", days=days,
        not_run=NOT_RUN, comparisons_not_run={c: "need days before the stress month" for c in
                                              ("C5", "C6", "C7", "C8", "C9", "C10", "C11")}), indent=1))


if __name__ == "__main__":
    main()
