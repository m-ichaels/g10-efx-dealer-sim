"""The pre-registered comparison over many days (docs/prereg.md).

Every complete trading day in the period, 07:00-21:00 UTC on the 100 ms grid from the histdata Parquet. For each day:
calibrate on the 20 previous complete trading days only (covariance, spreads, latency-arbitrage rate; tier adverse
selection from one calibration stream on each of those days, each run with its own walk-forward calibration), draw
SEEDS client streams shared by every policy, run every policy, and store one row per day, seed and policy.

    python -m g10desk.harness run 2026-04-01 2026-06-30 results/full/apr-jun
"""
import argparse
import dataclasses
import datetime as dt
import json
import time
from pathlib import Path

import numpy as np
import pandas as pd
import pyarrow.parquet as pq

from g10desk import desk, flow, seasonal
from g10desk.data import histdata as hd
from g10desk.market import Window, ticks_hd
from g10desk.universe import USD_PAIRS

H0, H1 = 7, 20
CAL_DAYS = 20
GAMMA_GRID = (0.003, 0.01, 0.03, 0.1, 0.3, 1.0, 3.0, 10.0)
GAMMA_DAYS = 5
TARGET_INTERNALISATION = 0.80
SEEDS = 4
MIN_TICKS_PER_HOUR = 200
MARKOUT_S = (1, 60, 300)


def complete(day):
    """True when all nine USD pairs have at least MIN_TICKS_PER_HOUR ticks in every hour 07:00-21:00 UTC."""
    if day.weekday() >= 5:
        return False
    lo = int(dt.datetime(day.year, day.month, day.day, H0, tzinfo=dt.timezone.utc).timestamp() * 1000)
    for pair in USD_PAIRS:
        path = hd.parquet_path(pair, day)
        if not path.exists():
            return False
        ts = pq.read_table(path, columns=["ts_ms"])["ts_ms"].to_numpy()
        counts = np.bincount(((ts - lo) // 3_600_000)[(ts >= lo) & (ts < lo + (H1 - H0 + 1) * 3_600_000)],
                             minlength=H1 - H0 + 1)
        if counts.min() < MIN_TICKS_PER_HOUR:
            return False
    return True


def trading_days(lo, hi):
    days = [lo + dt.timedelta(days=i) for i in range((hi - lo).days + 1)]
    return [d for d in days if complete(d)]


def seeds_for(day, n=SEEDS):
    base = int(day.strftime("%Y%m%d")) * 10
    return [base + k for k in range(n)]


def gamma_for_target(mean, grid=GAMMA_GRID):
    """The gamma at which internalisation (mean, by gamma on `grid`) reaches TARGET_INTERNALISATION, interpolated in
    log gamma."""
    vals = np.array([mean[g] for g in grid])
    grid = np.array(grid)
    if TARGET_INTERNALISATION >= vals[0]:
        return float(grid[0])
    if TARGET_INTERNALISATION <= vals[-1]:
        return float(grid[-1])
    j = int(np.nonzero(vals <= TARGET_INTERNALISATION)[0][0])
    w = (vals[j - 1] - TARGET_INTERNALISATION) / (vals[j - 1] - vals[j])
    return float(np.exp(np.log(grid[j - 1]) + w * (np.log(grid[j]) - np.log(grid[j - 1]))))


class Period:
    """Market windows, day statistics and adverse-selection sums, cached on disk under `out`."""

    def __init__(self, lo, hi, out, lead_days=45, world=None, stats_cache=None, stream_fn=None, spread_factor=1.0):
        self.out = Path(out)
        (self.out / "cache").mkdir(parents=True, exist_ok=True)
        self.stats_dir = Path(stats_cache) if stats_cache else self.out / "cache"
        self.stats_dir.mkdir(parents=True, exist_ok=True)
        self.world = desk.NEUTRAL if world is None else world
        self.stream_fn = flow.stream if stream_fn is None else stream_fn
        self.spread_factor = spread_factor
        self.days = trading_days(lo - dt.timedelta(days=lead_days), hi)
        self.eval_days = [d for i, d in enumerate(self.days) if lo <= d <= hi and i >= CAL_DAYS]
        self.stats, self.as_sums = {}, {}

    def market(self, day):
        m = Window(day, H0, H1, desk.STEP_MS, loader=ticks_hd)
        if self.spread_factor != 1.0:
            m.half_spread_bp = m.half_spread_bp * self.spread_factor
        return m

    def day_stats(self, day, market=None):
        if day not in self.stats:
            f = self.stats_dir / f"stats_{day}.npz"
            if f.exists():
                z = np.load(f)
                self.stats[day] = desk.DayStats(day, int(z["n"]), z["s"], z["ss"], z["hs"], z["la"], float(z["sec"]))
            else:
                st = desk.day_stats(market if market is not None else self.market(day))
                np.savez(f, n=st.n, s=st.s, ss=st.ss, hs=st.hs, la=st.la_onsets, sec=st.seconds)
                self.stats[day] = st
        return self.stats[day]

    def gamma(self, log=print):
        """docs/prereg.md: the risk aversion at which the multi-currency rule internalises 80% of its risk on one
        calibration stream on each of the GAMMA_DAYS trading days before the first evaluation day (neutral world),
        interpolated in log gamma; stored beside the shared statistics so every experiment on the period uses it."""
        if getattr(self, "_gamma", None) is not None:
            return self._gamma
        f = self.stats_dir / "gamma.json"
        if f.exists():
            self._gamma = json.loads(f.read_text())["gamma"]
            return self._gamma
        i = self.days.index(self.eval_days[0])
        days = self.days[i - GAMMA_DAYS:i]
        ints = {g: [] for g in GAMMA_GRID}
        for d in days:
            cal = self.calibration(d)
            market = self.market(d)
            st = flow.stream(9_700_000 + self.days.index(d), market, desk.LAT, cal.pair_scale)
            for g in GAMMA_GRID:
                res = desk.simulate(market, cal, st, desk.policies(cal, gamma=g)[3], desk.NEUTRAL)
                ints[g].append(desk.summarise(cal, st, res)["internalisation"])
        mean = {g: float(np.mean(v)) for g, v in ints.items()}
        gamma = gamma_for_target(mean)
        f.write_text(json.dumps({"gamma": gamma, "internalisation_by_gamma": {str(k): v for k, v in mean.items()},
                                 "days": [d.isoformat() for d in days], "target": TARGET_INTERNALISATION}))
        log(f"gamma {gamma:.4g} for {TARGET_INTERNALISATION:.0%} internalisation (by gamma: {mean})", flush=True)
        self._gamma = gamma
        return gamma

    def prior(self, day):
        i = self.days.index(day)
        return self.days[i - CAL_DAYS:i] if i >= CAL_DAYS else None

    def calibration(self, day):
        prior = self.prior(day)
        return None if prior is None else desk.calibrate([self.day_stats(d) for d in prior])

    def as_day(self, day, market=None):
        """Adverse-selection sums of one calibration stream on `day`, run with `day`'s own walk-forward calibration."""
        if day not in self.as_sums:
            f = self.out / "cache" / f"as_{day}.npz"
            if f.exists():
                z = np.load(f)
                self.as_sums[day] = (z["num"], z["den"])
            else:
                cal = self.calibration(day)
                if cal is None:
                    return None
                market = market if market is not None else self.market(day)
                pol = desk.policies(cal, gamma=self.gamma())[3]
                num, den = desk.adverse_selection_sums(market, cal, pol, 7_000_000 + self.days.index(day), self.world,
                                                       self.stream_fn)
                np.savez(f, num=num, den=den)
                self.as_sums[day] = (num, den)
        return self.as_sums[day]

    def mu(self, day, cal):
        sums = [self.as_day(d) for d in self.prior(day)]
        sums = [s for s in sums if s is not None]
        num = sum(s[0] for s in sums)
        den = sum(s[1] for s in sums)
        return desk.mu_from_sums(cal, num, den)


VARIANT_KEYS = {"capacity": "rate", "informed": "informed", "hit": "hit"}
SHUFFLE = np.array([2, 0, 4, 5, 1, 3])                     # placebo: each tier priced with another tier's estimate


WORLD_VARIANTS = {"kappa": "kappa0", "decay": "rho_t", "rho": "rep_rho", "rhog": "rep_g"}
OWN_GAMMA = ("spread", "eta", "target")                    # variants whose gamma (and statistics) are their own


def world_variant(world, variant):
    """The world of a sensitivity run (docs/assumptions.md): kappa:x and decay:x scale C6's transient impact and its
    decay rate, rho:x and rhog:x C5's reputation memory and feedback; any other variant leaves the world as it is."""
    key = variant.split(":")[0] if variant else None
    if key not in WORLD_VARIANTS:
        return world
    field = WORLD_VARIANTS[key]
    return dataclasses.replace(world, **{field: getattr(world, field) * float(variant.split(":")[1])})


def apply_variant(variant):
    """Scale the illustrative flow for a robustness run (docs/prereg.md): capacity:x scales arrival rates and the
    latency-arbitrage firing probability, informed:x the informed shares, hit:x the hit ratios (capped at 0.95);
    spread:x and placebo are applied by run_period and run_experiment. Sensitivity runs (docs/assumptions.md):
    eta:x scales the temporary hedging cost, target:x sets the internalisation target, gate:x scales the win-ratio
    gate's midpoint; the world's variants are world_variant's. Returns (spread_factor, placebo)."""
    global TARGET_INTERNALISATION
    if not variant:
        return 1.0, False
    if variant == "placebo":
        return 1.0, True
    if variant == "poisson":                                       # same mean rates, no self-excitation
        flow.TIERS = tuple(dict(t, branching=0.0) if "rate" in t else t for t in flow.TIERS)
        return 1.0, False
    key, x = variant.split(":")
    x = float(x)
    if key == "spread":
        return x, False
    if key == "eta":
        desk.ETA0 = desk.ETA0 * x
        return 1.0, False
    if key == "target":
        TARGET_INTERNALISATION = x
        return 1.0, False
    if key == "gate":
        desk.GATE_MID = desk.GATE_MID * x
        return 1.0, False
    if key in WORLD_VARIANTS:
        return 1.0, False
    tiers = []
    for t in flow.TIERS:
        t = dict(t)
        if key == "capacity":
            if "rate" in t:
                t["rate"] *= x
            else:
                t["fire"] = min(t["fire"] * x, 1.0)
        elif key == "informed" and "informed" in t:
            t["informed"] = min(t["informed"] * x, 1.0)
        elif key == "hit" and "hit" in t:
            t["hit"] = min(t["hit"] * x, 0.95)
        tiers.append(t)
    flow.TIERS = tuple(tiers)
    return 1.0, False


def run_period(lo, hi, out, log=print, stats_cache=None, variant=None):
    t0 = time.time()
    spread_factor, placebo = apply_variant(variant)
    own = bool(variant) and variant.split(":")[0] in OWN_GAMMA
    per = Period(lo, hi, out, stats_cache=None if own else stats_cache, spread_factor=spread_factor)
    log(f"{len(per.days)} complete days in the lead-in and period, {len(per.eval_days)} evaluation days", flush=True)
    for d in per.days:                                         # statistics for every day first (calibration inputs)
        per.day_stats(d)
    for d in per.days:                                         # adverse-selection sums where a calibration exists
        if per.prior(d) is not None and d < per.eval_days[-1]:
            per.as_day(d)
    rows, marks = [], []
    for d in per.eval_days:
        f = per.out / "cache" / f"runs_{d}.parquet"
        if f.exists():
            rows.append(pd.read_parquet(f))
            continue
        market = per.market(d)
        cal = per.calibration(d)
        mu, k_tier = per.mu(d, cal)
        pols = desk.policies(cal, gamma=per.gamma(), mu=mu[SHUFFLE] if placebo else mu)
        day_rows = []
        for seed in seeds_for(d):
            st = flow.stream(seed, market, desk.LAT, cal.pair_scale)
            for pol in pols:
                res = desk.simulate(market, cal, st, pol)
                s = desk.summarise(cal, st, res)
                fmask, mk = desk.markouts(market, st, res, MARKOUT_S)
                row = {"day": d.isoformat(), "seed": seed, "policy": pol.name}
                row.update({k: v for k, v in s.items() if np.ndim(v) == 0})
                for k in ("fills", "rejects", "reject_pnl", "spread_by_tier", "volume_by_tier", "requests"):
                    for t, v in enumerate(s[k]):
                        row[f"{k}_{t}"] = float(v)
                for j, h in enumerate(MARKOUT_S):
                    w = st["z"][fmask]
                    num = np.bincount(st["tier"][fmask], weights=w * mk[:, j], minlength=len(flow.TIERS))
                    for t in range(len(flow.TIERS)):
                        row[f"markout_num_{h}s_{t}"] = float(num[t])
                day_rows.append(row)
        df = pd.DataFrame(day_rows)
        df["k_tier"] = json.dumps(np.round(k_tier, 6).tolist())
        df.to_parquet(f)
        rows.append(df)
        log(f"{d}: {len(day_rows)} runs, {time.time() - t0:.0f} s elapsed", flush=True)
    allrows = pd.concat(rows, ignore_index=True)
    allrows.to_parquet(per.out / "runs.parquet")
    log(f"done: {len(allrows)} runs over {len(per.eval_days)} days in {time.time() - t0:.0f} s", flush=True)
    return allrows


TOL_GRID = (0.1, 0.2, 0.3, 0.5, 0.8, 1.2, 2.0)
OPT_DAYS = 5
# C5: reputation feedback with arXiv:2603.07752's example values (rho = 0.01 per request, rho_g = 0.1, Section 2.4)
WORLD_C5 = desk.World(rep_rho=0.01, rep_g=0.1)
# C6: pure transient impact with arXiv:2601.13421's example values (k = 0.005 bp/M, beta = 1000 a day, Section 4)
WORLD_C6 = desk.World(kappa0=0.005, rho_t=1000 / 86_400, theta_p=0.0)


def fair(pols_as, mu, tol, name):
    p = pols_as
    return desk.Policy(name, p.a, p.b, True, 0, mu, True, 2, tol)


def optimised_tolerance(per, day, log=print):
    """The tolerance (one for every ESP tier, EURUSD-spread bp) maximising mean P&L of the fair protocol over one
    calibration stream on each of the OPT_DAYS trading days before the evaluation month starts; cached per month."""
    key = f"{day.year:04d}-{day.month:02d}"
    f = per.out / "cache" / f"tol_{key}.json"
    if f.exists():
        return json.loads(f.read_text())["tol"]
    first = min(d for d in per.eval_days if (d.year, d.month) == (day.year, day.month))
    i = per.days.index(first)
    opt_days = per.days[i - OPT_DAYS:i]
    totals = {t: [] for t in TOL_GRID}
    for d in opt_days:
        cal = per.calibration(d)
        mu, _ = per.mu(d, cal)
        base = desk.policies(cal, gamma=per.gamma(), mu=mu)[4]
        market = per.market(d)
        st = flow.stream(9_000_000 + per.days.index(d), market, desk.LAT, cal.pair_scale)
        for t in TOL_GRID:
            res = desk.simulate(market, cal, st, fair(base, mu, t, "opt"), per.world)
            totals[t].append(res["spread"] + res["inventory"] - res["hedge_spread"] - res["hedge_impact"])
    means = {t: float(np.mean(v)) for t, v in totals.items()}
    best = max(means, key=means.get)
    f.write_text(json.dumps({"tol": best, "means": {str(k): v for k, v in means.items()},
                             "days": [d.isoformat() for d in opt_days]}))
    log(f"{key}: tolerance {best} (mean P&L by tolerance {means})", flush=True)
    return best


def policies_c5(per, day, cal, mu):
    base = desk.policies(cal, gamma=per.gamma(), mu=mu)[4]
    return [fair(base, mu, desk.TOL, "fair last look, fixed tolerance"),
            fair(base, mu, optimised_tolerance(per, day), "fair last look, tolerance optimised"),
            dataclasses.replace(base, name="symmetric last look"),
            dataclasses.replace(base, name="no last look", last_look=False)]


def policies_c6(per, day, cal, mu):
    return desk.impact_policies(cal, per.world, gamma=per.gamma(), mu=mu)


def policies_c6x(per, day, cal, mu):
    """Exploratory, after C6 proved invalid (outside the pre-registered set and Holm's correction): the impact-aware
    rule without its self-marking term keff q, keeping -B0 x, the displacement still in the price."""
    blind, aware = desk.impact_policies(cal, per.world, gamma=per.gamma(), mu=mu)
    return [blind, dataclasses.replace(aware, name="displacement-aware hedging, no self-marking (exploratory)",
                                       keff=np.zeros_like(aware.keff))]


def policies_c7(per, day, cal, mu):
    """C3's tier pricing against client-level toxicity learnt online (with and without the externalisation gate),
    and an oracle that knows each client's informed share, on the same client-level streams."""
    base = desk.policies(cal, gamma=per.gamma(), mu=mu)[4]
    _, k_tier = per.mu(day, cal)
    c_tier, c_share = flow.client_universe()
    k_prior = np.clip(k_tier, 0, None)[c_tier]
    tier_share = np.array([t.get("informed", 1.0) for t in flow.TIERS])[c_tier]
    oracle = np.where(tier_share > 0, k_prior * c_share / np.maximum(tier_share, 1e-12), 0.0)
    oracle = np.where(c_tier == flow.LA, k_prior, oracle)          # latency arbitrageurs are informed by construction
    return [dataclasses.replace(base, name="tier adverse selection (C3)"),
            dataclasses.replace(base, name="client toxicity learnt", learn=True, k_prior=k_prior),
            dataclasses.replace(base, name="client toxicity learnt + externalisation gate", learn=True,
                                ext_gate=True, k_prior=k_prior),
            dataclasses.replace(base, name="client toxicity known (oracle)", learn=True, k_prior=oracle, w0=1e12)]


WORLD_C10 = desk.World(rfq_gate=True)
KAPPA_GRID = (0.0, 1.0, 2.0, 4.0, 8.0)


def hit_ratio_policy(base, kappa):
    rfq = np.array([t["channel"] == "RFQ" for t in flow.TIERS])
    hit = np.array([t.get("hit", 0.0) for t in flow.TIERS])
    target = desk.GATE_MID * hit + 0.05
    return dataclasses.replace(base, name="hit-ratio targeting", hr_kappa=np.where(rfq, kappa, 0.0),
                               hr_target=np.where(rfq, target, 0.0))


def optimised_kappa(per, day, log=print):
    """The hit-ratio penalty maximising mean P&L over one calibration stream on each of the OPT_DAYS trading days before
    the evaluation month (cached per month)."""
    key = f"{day.year:04d}-{day.month:02d}"
    f = per.out / "cache" / f"kappa_{key}.json"
    if f.exists():
        return json.loads(f.read_text())["kappa"]
    first = min(d for d in per.eval_days if (d.year, d.month) == (day.year, day.month))
    i = per.days.index(first)
    totals = {k: [] for k in KAPPA_GRID}
    for d in per.days[i - OPT_DAYS:i]:
        cal = per.calibration(d)
        mu, _ = per.mu(d, cal)
        base = desk.policies(cal, gamma=per.gamma(), mu=mu)[4]
        market = per.market(d)
        st = flow.stream(9_500_000 + per.days.index(d), market, desk.LAT, cal.pair_scale)
        for k in KAPPA_GRID:
            res = desk.simulate(market, cal, st, hit_ratio_policy(base, k), per.world)
            totals[k].append(res["spread"] + res["inventory"] - res["hedge_spread"] - res["hedge_impact"])
    means = {k: float(np.mean(v)) for k, v in totals.items()}
    best = max(means, key=means.get)
    f.write_text(json.dumps({"kappa": best, "means": {str(k): v for k, v in means.items()}}))
    log(f"{key}: kappa {best} (mean P&L by kappa {means})", flush=True)
    return best


def policies_c10(per, day, cal, mu):
    """C3's policy, hit-ratio targeting built on it, and multi-currency optimal (the registered comparator, reported
    outside Holm's correction; docs/prereg.md, amendment before C8, C10 and C11)."""
    pols = desk.policies(cal, gamma=per.gamma(), mu=mu)
    base = pols[4]
    return [dataclasses.replace(base, name="tier adverse selection (C3)"),
            hit_ratio_policy(base, optimised_kappa(per, day)), pols[3]]


CEM_POP, CEM_ELITE, CEM_ITERS, CEM_DAYS, CEM_SIGMA0 = 10, 3, 6, 6, 0.3


def residual_policy(base, theta, cal, name="policy search (cross-entropy, residuals of C3)"):
    """The control policy with seven residuals: theta[0] scales A and B by exp(theta[0]); theta[1:6] add markup offsets
    (bp, EURUSD-spread units) to the five Hawkes tiers; theta[6] scales the last-look tolerance by exp(theta[6]).
    theta = 0 is the control policy itself."""
    theta = np.asarray(theta, float)
    scale = float(np.exp(theta[0]))
    offsets = np.zeros(len(flow.TIERS))
    offsets[:5] = theta[1:6]
    mu = base.mu + offsets[:, None] * cal.pair_scale[None, :]
    return dataclasses.replace(base, name=name, a=base.a * scale, b=base.b * scale, mu=mu,
                               tol=base.tol * float(np.exp(theta[6])))


def train_residual(per, day, log=print):
    """Cross-entropy policy search on one calibration stream on each of the CEM_DAYS trading days before the evaluation
    month (common streams for every candidate), from the warm start theta = 0; cached per month."""
    key = f"{day.year:04d}-{day.month:02d}"
    f = per.out / "cache" / f"theta_{key}.json"
    if f.exists():
        return np.array(json.loads(f.read_text())["theta"])
    first = min(d for d in per.eval_days if (d.year, d.month) == (day.year, day.month))
    i = per.days.index(first)
    train = []
    for d in per.days[i - CEM_DAYS:i]:
        cal = per.calibration(d)
        mu, _ = per.mu(d, cal)
        market = per.market(d)
        st = flow.stream(9_900_000 + per.days.index(d), market, desk.LAT, cal.pair_scale)
        train.append((market, cal, desk.policies(cal, gamma=per.gamma(), mu=mu)[4], st))

    def objective(theta):
        tot = []
        for market, cal, base, st in train:
            res = desk.simulate(market, cal, st, residual_policy(base, theta, cal), per.world)
            tot.append(res["spread"] + res["inventory"] - res["hedge_spread"] - res["hedge_impact"])
        return float(np.mean(tot))

    rng = np.random.default_rng(int(day.strftime("%Y%m")))
    mean, sd = np.zeros(7), np.full(7, CEM_SIGMA0)
    best_theta, best_val = np.zeros(7), objective(np.zeros(7))
    history = [best_val]
    for _ in range(CEM_ITERS):
        cand = mean + sd * rng.standard_normal((CEM_POP, 7))
        vals = np.array([objective(c) for c in cand])
        elite = cand[np.argsort(vals)[-CEM_ELITE:]]
        mean = 0.3 * mean + 0.7 * elite.mean(axis=0)
        sd = 0.3 * sd + 0.7 * elite.std(axis=0) + 1e-3
        if vals.max() > best_val:
            best_val, best_theta = float(vals.max()), cand[int(np.argmax(vals))]
        history.append(float(vals.max()))
    f.write_text(json.dumps({"theta": best_theta.tolist(), "train_value": best_val, "warm_start_value": history[0],
                             "history": history, "evaluations": 1 + CEM_ITERS * CEM_POP}))
    log(f"{key}: theta {np.round(best_theta, 3).tolist()} (training value {best_val:.0f} from {history[0]:.0f})",
        flush=True)
    return best_theta


def policies_c11(per, day, cal, mu):
    base = desk.policies(cal, gamma=per.gamma(), mu=mu)[4]
    return [dataclasses.replace(base, name="tier adverse selection (C3)"),
            residual_policy(base, train_residual(per, day), cal)]


def policies_c8(per, day, cal, mu):
    """C3's static rule against the memory-aware rule (M8) on the same streams."""
    base = desk.policies(cal, gamma=per.gamma(), mu=mu)[4]
    return [dataclasses.replace(base, name="tier adverse selection (C3)"),
            desk.memory_policy(cal, gamma=per.gamma(), mu=mu)]


def policies_c9(per, day, cal, mu):
    """C3's rule against the same rule reading its own fills as a signal (M9b) on the same streams."""
    base = desk.policies(cal, gamma=per.gamma(), mu=mu)[4]
    return [dataclasses.replace(base, name="tier adverse selection (C3)"),
            desk.signal_policy(cal, gamma=per.gamma(), mu=mu)]


# M9 (exploratory, outside the pre-registered set): hedge funds read the desk's skew with fx-skew-internalisation's fxmm engine's
# sensitivity (rho = 3, Q = 20 M)
WORLD_M9 = desk.World(readers=3.0, reader_tier=2, reader_q=20.0)


def policies_m9(per, day, cal, mu):
    """C3's rule against the same rule showing the reader tier a flat ladder, in the reader world."""
    base = desk.policies(cal, gamma=per.gamma(), mu=mu)[4]
    return [dataclasses.replace(base, name="tier adverse selection (C3)"),
            desk.flat_policy(base, [WORLD_M9.reader_tier])]


def policies_f8(per, day, cal, mu):
    """Second family, F8: C3's rule against the Volterra-Riccati rule (M8 in full) on the same streams."""
    base = desk.policies(cal, gamma=per.gamma(), mu=mu)[4]
    return [dataclasses.replace(base, name="tier adverse selection (C3)"),
            desk.vr_policy(cal, gamma=per.gamma(), mu=mu)]


def policies_f8b(per, day, cal, mu):
    """Second family, F8b: C3's rule against the paper's state-feedback rules, eq. 42 (mean) and eq. 44 (with the
    covariance correction), on the same streams."""
    base = desk.policies(cal, gamma=per.gamma(), mu=mu)[4]
    return [dataclasses.replace(base, name="tier adverse selection (C3)"),
            desk.vr_policy(cal, gamma=per.gamma(), mu=mu, level="sf",
                           name="Volterra-Riccati, state feedback (eq. 42)"),
            desk.vr_policy(cal, gamma=per.gamma(), mu=mu, level="sf_noise",
                           name="Volterra-Riccati, state feedback and covariance correction (eq. 44)")]


def latency_marks(per, day, cal):
    """F5: each (tier, pair)'s latency-mark mean and s.d. from one probe stream on each of the 20 calibration days
    before `day` (desk.latency_mark_sums, cached per day), run like the adverse-selection probe (as_day): the
    multi-currency rule with each day's own calibration."""
    n = s1 = s2 = 0.0
    for d in per.prior(day):
        f = per.out / "cache" / f"marks_{d}.npz"
        if f.exists():
            z = np.load(f)
            dn, ds1, ds2 = z["n"], z["s1"], z["s2"]
        else:
            c = per.calibration(d)
            if c is None:                                          # too early for its own calibration (as as_day)
                continue
            base = desk.policies(c, gamma=per.gamma())[3]
            dn, ds1, ds2 = desk.latency_mark_sums(per.market(d), c, base, 6_000_000 + per.days.index(d), per.world)
            np.savez(f, n=dn, s1=ds1, s2=ds2)
        n, s1, s2 = n + dn, s1 + ds1, s2 + ds2
    return desk.latency_marks(cal, n, s1, s2)


def policies_f5(per, day, cal, mu):
    """Second family, F5: the fair protocol with each last-look request's quote and tolerance from arXiv:2603.07752's
    joint optimum and the tiers' reputation values, against the fair protocol at the fixed tolerance (C5's
    comparator), in C5's reputation world."""
    base = desk.policies(cal, gamma=per.gamma(), mu=mu)[4]
    return [fair(base, mu, desk.TOL, "fair last look, fixed tolerance"),
            desk.fair_hjb_policy(base, cal, mu, latency_marks(per, day, cal), WORLD_C5.rep_rho, WORLD_C5.rep_g)]


GAMMA_GRID_F6 = (0.0001, 0.0003, 0.001, 0.003, 0.01, 0.03, 0.1)


def gamma_f6(per, log=print):
    """docs/prereg.md's gamma rule (80% internalisation on one calibration stream on each of the GAMMA_DAYS days before
    the first evaluation day) applied to F6's impact-blind numerical rule, on a grid reaching below GAMMA_GRID: with
    the spread in its value function the numerical rule hedges far more at a given gamma than the closed form."""
    f = per.out / "gamma_f6.json"
    if f.exists():
        return json.loads(f.read_text())["gamma"]
    i = per.days.index(per.eval_days[0])
    days = per.days[i - GAMMA_DAYS:i]
    ints = {g: [] for g in GAMMA_GRID_F6}
    for d in days:
        cal = per.calibration(d)
        market = per.market(d)
        st = flow.stream(9_700_000 + per.days.index(d), market, desk.LAT, cal.pair_scale)
        for g in GAMMA_GRID_F6:
            pol = desk.numerical_impact_policies(cal, WORLD_C6, gamma=g, which=("blind",))[0]
            ints[g].append(desk.summarise(cal, st, desk.simulate(market, cal, st, pol, WORLD_C6))["internalisation"])
    mean = {g: float(np.mean(v)) for g, v in ints.items()}
    gamma = gamma_for_target(mean, GAMMA_GRID_F6)
    f.write_text(json.dumps({"gamma": gamma, "internalisation_by_gamma": {str(k): v for k, v in mean.items()},
                             "days": [d.isoformat() for d in days], "target": TARGET_INTERNALISATION}))
    log(f"F6 gamma {gamma:.4g} (by gamma: {mean})", flush=True)
    return gamma


def policies_f6(per, day, cal, mu):
    """Second family, F6: arXiv:2601.13421's HJB solved numerically per currency, aware of the transient impact and
    blind to it, at gamma_f6, in C6's world; the first family's impact-blind rule at its own gamma for context.
    Tables cached per day."""
    cache = per.out / "cache" / f"f6_tables_{day}.npz"
    return (desk.numerical_impact_policies(cal, WORLD_C6, gamma=gamma_f6(per), mu=mu, cache=cache)
            + [desk.impact_policies(cal, WORLD_C6, gamma=per.gamma(), mu=mu)[0]])


def policies_f9(per, day, cal, mu):
    """Second family, F9: C3's rule against C3's quotes hedged by arXiv:2401.05257's broker rule (desk.broker_policy),
    neutral world (as C9)."""
    base = desk.policies(cal, gamma=per.gamma(), mu=mu)[4]
    return [dataclasses.replace(base, name="tier adverse selection (C3)"),
            desk.broker_policy(cal, gamma=per.gamma(), mu=mu)]


def toxicity_fits(per, day):
    """F7: per currency, the inflow model (desk.fit_toxicity) on the 20 calibration days before `day`, from one probe
    stream on each (the multi-currency rule, the period's world and streams; inflows cached per day, fits per
    evaluation day)."""
    f = per.out / "cache" / f"fits_{day}.json"
    if f.exists():
        return json.loads(f.read_text())
    series = [[] for _ in range(9)]
    for d in per.prior(day):
        g = per.out / "cache" / f"inflow_{d}.npy"
        if g.exists():
            x = np.load(g)
        else:
            c = per.calibration(d)
            if c is None:
                continue
            base = desk.policies(c, gamma=per.gamma())[3]
            x = desk.inflow_minutes(per.market(d), c, base, 5_000_000 + per.days.index(d), per.world, per.stream_fn)
            np.save(g, x)
        for i in range(9):
            series[i].append(x[:, i])
    fits = [desk.fit_toxicity(s) for s in series]
    f.write_text(json.dumps(fits))
    return fits


ALPHA_GRID_F7 = (1e-8, 1e-7, 1e-6, 1e-5, 1e-4, 1e-3, 1e-2, 0.1, 1.0, 10.0)


def alpha_f7(per, log=print):
    """docs/prereg.md's gamma rule (80% internalisation on one calibration stream on each of the GAMMA_DAYS days
    before the first evaluation day) applied to F7's free risk parameter, the terminal penalty alpha of
    arXiv:2407.04510's cost functional over the receding horizon."""
    f = per.out / "alpha_f7.json"
    if f.exists():
        return json.loads(f.read_text())["alpha"]
    i = per.days.index(per.eval_days[0])
    days = per.days[i - GAMMA_DAYS:i]
    ints = {a: [] for a in ALPHA_GRID_F7}
    for d in days:
        cal = per.calibration(d)
        mu, _ = per.mu(d, cal)
        fits = toxicity_fits(per, d)
        market = per.market(d)
        st = per.stream_fn(9_700_000 + per.days.index(d), market, desk.LAT, cal.pair_scale)
        for a in ALPHA_GRID_F7:
            pol = desk.unwind_policy(cal, per.gamma(), mu, fits, a)
            ints[a].append(desk.summarise(cal, st, desk.simulate(market, cal, st, pol, per.world))["internalisation"])
    mean = {a: float(np.mean(v)) for a, v in ints.items()}
    alpha = gamma_for_target(mean, ALPHA_GRID_F7)
    f.write_text(json.dumps({"alpha": alpha, "internalisation_by_alpha": {str(k): v for k, v in mean.items()},
                             "days": [d.isoformat() for d in days], "target": TARGET_INTERNALISATION}))
    log(f"F7 alpha {alpha:.4g} (by alpha: {mean})", flush=True)
    return alpha


def policies_f7(per, day, cal, mu):
    """Second family, F7: C3's rule against C3's quotes hedged at arXiv:2407.04510's optimal unwind rate from the
    filtered toxicity of each currency's inflow, in C7's world (named clients, neutral market)."""
    base = desk.policies(cal, gamma=per.gamma(), mu=mu)[4]
    return [dataclasses.replace(base, name="tier adverse selection (C3)"),
            desk.unwind_policy(cal, per.gamma(), mu, toxicity_fits(per, day), alpha_f7(per))]


F11_SEGMENT_ROWS = int(2 * 3600 * 1000 / desk.STEP_MS)          # a training episode: 2 hours, about 1,050 requests


class PoliciesF11:
    """Second family, F11: PPO with the Hawkes-Structured Network (g10desk/hsn.py, arXiv:2610.16524) setting two
    residuals of C3's quote per request, trained walk-forward for each evaluation month on the 20 calibration days
    before its first day that have their own calibration and tier estimates (episodes: random windows of those days
    on fresh streams, F11_SEGMENT_ROWS long, the paper's 100 updates of about 1,024 decisions), then run greedy (the
    mean action) on the month's days against C3's rule."""

    def __init__(self, seed=11):
        self.seed = seed
        self.par = {}

    def trained(self, per, day, log=print):
        first = min(d for d in per.eval_days if (d.year, d.month) == (day.year, day.month))
        key = f"{first.year:04d}-{first.month:02d}"
        if key in self.par:
            return self.par[key]
        f = per.out / "cache" / f"f11_{key}.npz"
        if f.exists():
            self.par[key] = np.load(f)["par"]
            return self.par[key]
        from g10desk import hsn
        torch = hsn._torch()
        rng = np.random.default_rng(self.seed)
        net = hsn.Net(hsn.pack(hsn.init_params(self.seed)))
        opt = torch.optim.Adam(net.parameters(), lr=hsn.PPO["lr"])
        # the days before the month with their own walk-forward calibration and tier estimates (all 20 from May; in
        # April the first days of the lead-in have no 20-day history)
        days = [d for d in per.prior(first)
                if per.prior(d) is not None and any(per.as_day(x) is not None for x in per.prior(d))]
        history = []
        for update in range(hsn.PPO["updates"]):
            d = days[rng.integers(len(days))]
            cal = per.calibration(d)
            mu, _ = per.mu(d, cal)
            market = per.market(d)
            n_rows = len(market.t_ms)
            start = int(rng.integers(0, n_rows - F11_SEGMENT_ROWS))
            st = flow.stream(int(rng.integers(1 << 30)), market, desk.LAT, cal.pair_scale, start,
                             start + F11_SEGMENT_ROWS)
            base = desk.policies(cal, gamma=per.gamma(), mu=mu)[4]
            pol = dataclasses.replace(base, name="F11 rollout",
                                      rl=dict(par=net.flat(), greedy=False, log=True, seed=int(rng.integers(1 << 30))))
            res = desk.simulate(market, cal, st, pol, desk.NEUTRAL, start, start + F11_SEGMENT_ROWS)
            batch = self._batch(net, res, per.gamma(), hsn)
            hsn.ppo_update(net, opt, batch, rng)
            history.append(float(batch["reward_sum"]))
        par = net.flat()
        np.savez(f, par=par, rewards=np.array(history), days=np.array([d.isoformat() for d in days]))
        log(f"F11 {key}: trained, episode reward first 10 {np.mean(history[:10]):.0f}, last 10 "
            f"{np.mean(history[-10:]):.0f}", flush=True)
        self.par[key] = par
        return par

    @staticmethod
    def _batch(net, res, gamma, hsn):
        """Decisions of one rollout with their rewards (P&L between decisions less gamma / 2 times the integrated
        q' Sigma q), values, GAE advantages and returns."""
        torch = net.torch
        dec = res["rl_dec"]
        gaps, sc, act = res["rl_gaps"][dec], res["rl_sc"][dec], res["rl_act"][dec]
        cum = np.vstack([res["rl_cum"][dec], res["rl_end"][None]])
        raw = np.diff(cum[:, 0]) - gamma / 2 * np.diff(cum[:, 1])
        reward = raw * hsn.PPO["reward_scale"]
        with torch.no_grad():
            x = net.features(gaps, sc)
            mean, log_std = net.policy(x)
            value = net.value(x).numpy()
        mean = mean.numpy()
        ls = float(log_std)
        logp = (-0.5 * ((act - mean) / np.exp(ls)) ** 2 - ls - 0.5 * np.log(2 * np.pi)).sum(1)
        done = np.zeros(reward.size, bool)
        done[-1] = True
        adv, ret = hsn.advantages(reward, value, 0.0, done, hsn.PPO["discount"], hsn.PPO["gae"])
        return dict(gaps=gaps, scalars=sc, actions=act, logp_old=logp, adv=adv, ret=ret, reward_sum=raw.sum())

    def __call__(self, per, day, cal, mu):
        base = desk.policies(cal, gamma=per.gamma(), mu=mu)[4]
        par = self.trained(per, day)
        return [dataclasses.replace(base, name="tier adverse selection (C3)"),
                dataclasses.replace(base, name="PPO with the Hawkes-Structured Network (arXiv:2610.16524)",
                                    rl=dict(par=par, greedy=True, log=False, seed=0))]


class PoliciesF1:
    """Second family, F1 and F1s: the multi- and single-currency rules under the seasonal covariance forecast
    (g10desk/seasonal.py), at the gamma that gives the seasonal multi-currency rule 80% internalisation by the
    registered rule, and the first family's multi-currency rule at its own gamma, on the same streams."""

    def __init__(self):
        self.model = None
        self._gamma = None

    def setup(self, per):
        if self.model is None:
            days = trading_days(seasonal.HAR_FIRST, per.eval_days[-1])
            self.model = seasonal.Model(days, Path(per.stats_dir).parent.parent / "seasonal" / "cache")

    def gamma(self, per, log=print):
        """docs/prereg.md's rule for the seasonal multi-currency rule: Period.gamma's days, streams and grid."""
        self.setup(per)
        if self._gamma is None:
            f = per.out / "gamma_seasonal.json"
            if f.exists():
                self._gamma = json.loads(f.read_text())["gamma"]
            else:
                i = per.days.index(per.eval_days[0])
                days = per.days[i - GAMMA_DAYS:i]
                ints = {g: [] for g in GAMMA_GRID}
                for d in days:
                    cal = per.calibration(d)
                    market = per.market(d)
                    st = flow.stream(9_700_000 + per.days.index(d), market, desk.LAT, cal.pair_scale)
                    cov5 = self.model.forecast(d).cov5()
                    for g in GAMMA_GRID:
                        pol = desk.seasonal_policies(cal, cov5, g, which=("multi",))[0]
                        res = desk.simulate(market, cal, st, pol, desk.NEUTRAL)
                        ints[g].append(desk.summarise(cal, st, res)["internalisation"])
                mean = {g: float(np.mean(v)) for g, v in ints.items()}
                self._gamma = gamma_for_target(mean)
                f.write_text(json.dumps({"gamma": self._gamma, "internalisation_by_gamma":
                                         {str(k): v for k, v in mean.items()}, "days": [d.isoformat() for d in days],
                                         "target": TARGET_INTERNALISATION}))
                log(f"seasonal gamma {self._gamma:.4g} (by gamma: {mean})", flush=True)
        return self._gamma

    def __call__(self, per, day, cal, mu):
        self.setup(per)
        fc = self.model.forecast(day)
        return (desk.seasonal_policies(cal, fc.cov5(), self.gamma(per))
                + [desk.policies(cal, gamma=per.gamma())[3]])


class MicroStream:
    """Exploratory: the streams of flow.stream with each EURUSD request's micro-price shift (stream key "micro_bp", bp)
    from the micro-price study's estimate (scripts/microprice_study.py: G* fitted on the first half of its days), from
    Dukascopy's book at the desk's reference time; its held-out days are the study's test days."""

    def __init__(self, path):
        est = json.loads(Path(path).read_text())
        self.g = np.array(est["g_star_half_points"])
        self.edges = np.array(est["spread_edges_points"])
        self.test_days = {dt.date.fromisoformat(d) for d in est["test_days"]}
        self._day, self._ticks = None, None

    def __call__(self, seed, market, lat, pair_scale, *rest):
        from g10desk import microprice
        st = flow.stream(seed, market, lat, pair_scale, *rest)
        if market.day != self._day:
            self._day, self._ticks = market.day, microprice.window_ticks("EURUSD", market.day, H0, H1 + 1)
        st["micro_bp"] = microprice.request_shift_bp(st, market.t_ms, self._ticks, self.g, self.edges, lat)
        return st


def policies_micro(per, day, cal, mu):
    """Exploratory: C3's rule against the same rule quoting each EURUSD request around the micro-price."""
    base = desk.policies(cal, gamma=per.gamma(), mu=mu)[4]
    return [dataclasses.replace(base, name="tier adverse selection (C3)"),
            dataclasses.replace(base, name="C3 quoting around the micro-price (exploratory)", micro=True)]


F7_DIR = Path(__file__).resolve().parents[1] / "results" / "full" / "f7-unwind"


def policies_f7c(per, day, cal, mu):
    """F7 context, post hoc (docs/prereg.md, third family): C3, F7's unwind and the same unwind without its toxicity
    term (the filtered toxicity's gain set to zero), from F7's own inflow fits and terminal penalty."""
    fits = json.loads((F7_DIR / "cache" / f"fits_{day}.json").read_text())
    alpha = json.loads((F7_DIR / "alpha_f7.json").read_text())["alpha"]
    base = desk.policies(cal, gamma=per.gamma(), mu=mu)[4]
    f7 = desk.unwind_policy(cal, per.gamma(), mu, fits, alpha)
    cs, cq, c0, gain, decay, drift, w = f7.br
    return [dataclasses.replace(base, name="tier adverse selection (C3)"), f7,
            dataclasses.replace(f7, name="optimal unwind without the toxicity term (post hoc)",
                                br=(np.zeros_like(cs), cq, c0, gain, decay, drift, w))]


# Third family (docs/prereg.md): the integrated rule, in C6's impact world joined with C5's reputation feedback
WORLD_I = desk.World(kappa0=0.005, rho_t=1000 / 86_400, theta_p=0.0, rep_rho=0.01, rep_g=0.1)
I_NAMES = {"c3": "tier adverse selection (C3)",
           "lq": "impact-aware multi-currency hedging",
           "f5": "fair last look from the HJB, on C3",
           "int": "integrated: impact-aware hedging and the fair last look"}


def _i_policy(kind, per, day, cal, mu, gamma):
    """A third-family policy at risk aversion gamma: C3; the impact-aware multi-currency rule (desk.impact_lq_policy)
    with C3's symmetric last look; F5's fair last look (quote and tolerance from the HJB, reputation values) on C3's
    rule; and the integrated rule, F5's fair last look on the impact-aware rule."""
    world = per.world
    if kind == "c3":
        return dataclasses.replace(desk.policies(cal, gamma=gamma, mu=mu)[4], name=I_NAMES["c3"])
    if kind == "lq":
        return desk.impact_lq_policy(cal, world, gamma=gamma, mu=mu, name=I_NAMES["lq"])
    marks = latency_marks(per, day, cal)
    if kind == "f5":
        return desk.fair_hjb_policy(desk.policies(cal, gamma=gamma, mu=mu)[4], cal, mu, marks, world.rep_rho,
                                    world.rep_g, name=I_NAMES["f5"])
    base = desk.impact_lq_policy(cal, world, gamma=gamma, mu=mu)
    pol = desk.fair_hjb_policy(base, cal, mu, marks, world.rep_rho, world.rep_g, name=I_NAMES["int"])
    return dataclasses.replace(pol, lq=base.lq)


def gamma_i(per, kinds, log=print):
    """Third family: each policy's own gamma, by docs/prereg.md's rule (80% internalisation on one calibration stream
    on each of the GAMMA_DAYS days before the first evaluation day, interpolated in log gamma on GAMMA_GRID), the
    policy as run (its adverse selection, in the family's world); cached in the experiment's folder."""
    f = per.out / "gamma_i.json"
    have = json.loads(f.read_text()) if f.exists() else {"gamma": {}, "internalisation_by_gamma": {}}
    todo = [k for k in kinds if k not in have["gamma"]]
    if todo:
        i = per.days.index(per.eval_days[0])
        days = per.days[i - GAMMA_DAYS:i]
        for kind in todo:
            ints = {g: [] for g in GAMMA_GRID}
            for d in days:
                cal = per.calibration(d)
                mu, _ = per.mu(d, cal)
                market = per.market(d)
                st = per.stream_fn(9_700_000 + per.days.index(d), market, desk.LAT, cal.pair_scale)
                for g in GAMMA_GRID:
                    res = desk.simulate(market, cal, st, _i_policy(kind, per, d, cal, mu, g), per.world)
                    ints[g].append(desk.summarise(cal, st, res)["internalisation"])
            mean = {g: float(np.mean(v)) for g, v in ints.items()}
            have["gamma"][kind] = gamma_for_target(mean, GAMMA_GRID)
            have["internalisation_by_gamma"][kind] = {str(g): v for g, v in mean.items()}
            have["days"] = [d.isoformat() for d in days]
            have["target"] = TARGET_INTERNALISATION
            f.write_text(json.dumps(have, indent=1))
            log(f"third family: gamma {have['gamma'][kind]:.4g} for {kind} (by gamma: {mean})", flush=True)
    return have["gamma"]


def policies_i(per, day, cal, mu):
    """Third family, primary (Dec 2025-Mar 2026): C3, the impact-aware rule, F5's fair last look and the integrated
    rule, each at its own gamma."""
    kinds = ("c3", "lq", "f5", "int")
    g = gamma_i(per, kinds)
    return [_i_policy(k, per, day, cal, mu, g[k]) for k in kinds]


def policies_i2(per, day, cal, mu):
    """Third family, secondary (Jul-Oct 2026, whole-second stamps: no fair last look): C3 and the impact-aware rule,
    each at its own gamma."""
    kinds = ("c3", "lq")
    g = gamma_i(per, kinds)
    return [_i_policy(k, per, day, cal, mu, g[k]) for k in kinds]


R_NAMES = {"c3": "tier adverse selection (C3)", "layer": "C3 with the risk layer", "mkt": "C3, market scaling only",
           "dd": "C3, drawdown control only", "cap": "C3, position caps only"}


def risk_layer_policies(cal, mu, s_mkt, settings):
    """The risk layer's comparison (docs/prereg.md, its note; g10desk/overlay.py): C3 at its own gamma for the
    registered internalisation, and C3 with the whole layer and with each of its parts alone at the layer's, with the
    day's market scaling s_mkt and the month's estimated settings."""
    from g10desk import overlay
    g_c3, g_layer = settings["gamma_c3"], settings["gamma_layer"]
    c3 = dataclasses.replace(desk.policies(cal, gamma=g_c3, mu=mu)[4], name=R_NAMES["c3"])
    base = desk.policies(cal, gamma=g_layer, mu=mu)[4]
    layer = lambda parts, key: overlay.layer_policy(base, cal, g_layer, mu, s_mkt, settings, parts, name=R_NAMES[key])
    return [c3, layer(("mkt", "dd", "cap"), "layer"), layer(("mkt",), "mkt"), layer(("dd",), "dd"),
            layer(("cap",), "cap")]


def mu_or_none(per, day, cal):
    """per.mu on `day`, or no adverse selection (zeros) when no earlier day has its probe sums yet."""
    if not any(per.as_day(d) is not None for d in per.prior(day)):
        return np.zeros((len(flow.TIERS), cal.pair_vol.size))
    return per.mu(day, cal)[0]


def layer_forecast(days, cache_dir):
    """The market scaling's forecast, estimated on `days` (the calibration days): the FFF pattern (P by BIC, with the
    scheduled-event dummies) and the half-life of the deflated EWMA with the lowest QLIKE loss. dict(p, coefs,
    half_life, qlike (n_days, len(HL_GRID)))."""
    from g10desk import overlay
    r30s = [seasonal.returns30(seasonal.values30(d, cache_dir)) for d in days]
    rvs = np.array([seasonal.realised_vol(r) for r in r30s])
    p, coefs = seasonal.fff_fit(days, np.array([seasonal.returns5(r) for r in r30s]), rvs)
    losses = [overlay.qlike_losses(r, np.repeat(seasonal.pattern(d, p, coefs), 10, axis=0)) for d, r in zip(days, r30s)]
    return dict(p=p, coefs=coefs, half_life=overlay.best_half_life(losses), qlike=np.array(losses))


def layer_scaling(day, market, cal, fc):
    """s_mkt for every row of `day`'s market (overlay.market_scaling) with the forecast fc and the calibrated variance
    of a 30-second return."""
    from g10desk import overlay
    return overlay.market_scaling(market.value, np.diag(cal.sigma) * 30.0, seasonal.pattern(day, fc["p"], fc["coefs"]),
                                  fc["half_life"], int(round(30_000 / desk.STEP_MS)))


def layer_search(probes):
    """The month's settings on its calibration days (probes: per day (cal, mu, market, stream, s_mkt)), each candidate
    run at every gamma of GAMMA_GRID and ranked by its mean daily P&L at its own gamma for the registered internalisation
    (overlay.choose): first C3 alone (its gamma), then C3 with s_mkt and the drawdown control (off, or DD_LEVELS medians of
    C3's largest daily drawdowns at its gamma, times DD_MULTS), then with the caps given the chosen control (off, or
    CAP_LEVELS times each currency's largest position of C3 at its gamma). Returns the settings and the search's record."""
    from g10desk import overlay
    gammas = np.array(GAMMA_GRID)

    def run(settings, parts):
        shape = (len(gammas), len(probes))
        intern, pnl, dds, qmax = np.zeros(shape), np.zeros(shape), np.zeros(shape), np.zeros(shape + (9,))
        for j, (cal, mu, market, st, s_mkt) in enumerate(probes):
            for i, g in enumerate(gammas):
                base = desk.policies(cal, gamma=g, mu=mu)[4]
                pol = overlay.layer_policy(base, cal, g, mu, s_mkt, settings, parts) if parts else base
                res = desk.simulate(market, cal, st, pol)
                s = desk.summarise(cal, st, res)
                intern[i, j], pnl[i, j], dds[i, j] = s["internalisation"], s["total"], s["max_drawdown"]
                qmax[i, j] = np.abs(res["snap_q"]).max(axis=0)
        return intern, pnl, dds, qmax

    none = dict(dd=0.0, dmult=1.0, cap=None)
    c3 = run(none, ())
    g_c3, pnl_c3 = overlay.at_internalisation(c3[0], c3[1], gammas, overlay.TARGET)
    near = int(np.argmin(np.abs(np.log(gammas) - np.log(g_c3))))
    d_med, q_max = float(np.median(c3[2][near])), c3[3][near].max(axis=0)
    dd_grid = [none] + [dict(dd=lv * d_med, dmult=m, cap=None) for lv in overlay.DD_LEVELS for m in overlay.DD_MULTS]
    dd_runs = [run(s, ("mkt", "dd")) for s in dd_grid]
    i_dd, g_dd, p_dd, w_dd = overlay.choose(np.array([r[0] for r in dd_runs]), np.array([r[1] for r in dd_runs]),
                                            gammas, overlay.TARGET)
    cap_grid = [dict(dd_grid[i_dd], cap=lv * q_max) for lv in overlay.CAP_LEVELS]
    cap_runs = [dd_runs[i_dd]] + [run(s, ("mkt", "dd", "cap")) for s in cap_grid]
    i_cap, g_cap, p_cap, w_cap = overlay.choose(np.array([r[0] for r in cap_runs]), np.array([r[1] for r in cap_runs]),
                                                gammas, overlay.TARGET)
    chosen = dd_grid[i_dd] if i_cap == 0 else cap_grid[i_cap - 1]
    n_m = len(overlay.DD_MULTS)
    record = dict(gamma_grid=gammas.tolist(), target=overlay.TARGET, c3_gamma=g_c3, c3_pnl_at_target=pnl_c3,
                  c3_median_drawdown=d_med, c3_largest_positions=q_max.tolist(),
                  dd_grid=[dict(dd=s["dd"], dmult=s["dmult"]) for s in dd_grid], dd_gamma=g_dd, dd_pnl_at_target=p_dd,
                  dd_chosen=i_dd, dd_bootstrap_wins=w_dd, cap_levels=[None, *overlay.CAP_LEVELS], cap_gamma=g_cap,
                  cap_pnl_at_target=p_cap, cap_chosen=i_cap, cap_bootstrap_wins=w_cap,
                  dd_level_at_grid_edge=bool(i_dd > 0 and (i_dd - 1) // n_m in (0, len(overlay.DD_LEVELS) - 1)),
                  dd_mult_at_grid_edge=bool(i_dd > 0 and (i_dd - 1) % n_m in (0, n_m - 1)),
                  cap_at_grid_edge=bool(i_cap in (1, len(overlay.CAP_LEVELS))),
                  gamma_at_grid_edge=bool(min(g_c3, g_cap[i_cap]) <= gammas[0] or max(g_c3, g_cap[i_cap]) >= gammas[-1]))
    settings = dict(dd=chosen["dd"], dmult=chosen["dmult"], cap=None if chosen["cap"] is None else np.asarray(chosen["cap"]),
                    gamma_c3=g_c3, gamma_layer=g_cap[i_cap])
    return settings, record


def layer_settings(per, day):
    """The month's settings (layer_search on the calibration days of the month's first evaluation day that have their
    own calibration: one probe stream each, C3 with its walk-forward adverse selection, s_mkt from the day's own
    forecast); cached per month in the experiment's folder with the search's record."""
    first = min(d for d in per.eval_days if (d.year, d.month) == (day.year, day.month))
    f = per.out / f"layer_{first.year:04d}-{first.month:02d}.json"
    if f.exists():
        z = json.loads(f.read_text())
        return dict(dd=z["dd"], dmult=z["dmult"], cap=None if z["cap"] is None else np.array(z["cap"]),
                    gamma_c3=z["gamma_c3"], gamma_layer=z["gamma_layer"])
    probes, used = [], []
    for d in per.prior(first):
        cal = per.calibration(d)
        if cal is None or not per.prior(d):
            continue
        market = per.market(d)
        s_mkt = layer_scaling(d, market, cal, layer_forecast(per.prior(d), per.out / "cache"))
        st = per.stream_fn(4_000_000 + per.days.index(d), market, desk.LAT, cal.pair_scale)
        probes.append((cal, mu_or_none(per, d, cal), market, st, s_mkt))
        used.append(d.isoformat())
    settings, record = layer_search(probes)
    out = dict(settings, cap=None if settings["cap"] is None else settings["cap"].tolist(), month=f.stem[6:], days=used,
               record=record)
    f.write_text(json.dumps(out, indent=1))
    return settings


def policies_r(per, day, cal, mu):
    """The risk layer on a period's days, in the neutral world: the day's forecast and market scaling, the month's
    settings and gammas."""
    fc = layer_forecast(per.prior(day), per.out / "cache")
    s_mkt = layer_scaling(day, per.market(day), cal, fc)
    return risk_layer_policies(cal, mu, s_mkt, layer_settings(per, day))


def policies_frontier(per, day, cal, mu):
    """The third family's risk-return frontier, post hoc (docs/prereg.md, note of 2 Nov): C3 and the impact-aware rule
    at every gamma of GAMMA_GRID."""
    out = []
    for g in GAMMA_GRID:
        out.append(dataclasses.replace(_i_policy("c3", per, day, cal, mu, g), name=f"C3, gamma {g:g}"))
        out.append(dataclasses.replace(_i_policy("lq", per, day, cal, mu, g), name=f"impact-aware, gamma {g:g}"))
    return out


def run_experiment(lo, hi, out, world, policy_fn, stats_cache=None, log=print, stream_fn=None, variant=None, days=None):
    """Every evaluation day of the period in `world` (only those in `days`, when given), with the policies
    policy_fn(per, day, cal, mu) on common streams; adverse selection measured in the same world; market statistics
    shared through `stats_cache`."""
    t0 = time.time()
    stream_fn = flow.stream if stream_fn is None else stream_fn
    spread_factor, placebo = apply_variant(variant)
    world = world_variant(world, variant)
    own = bool(variant) and variant.split(":")[0] in OWN_GAMMA
    per = Period(lo, hi, out, world=world, stats_cache=None if own else stats_cache, stream_fn=stream_fn,
                 spread_factor=spread_factor)
    log(f"{len(per.days)} complete days, {len(per.eval_days)} evaluation days, world {world}", flush=True)
    for d in per.days:
        per.day_stats(d)
    for d in per.days:
        if per.prior(d) is not None and d < per.eval_days[-1]:
            per.as_day(d)
    rows = []
    for d in per.eval_days:
        if days is not None and d not in days:
            continue
        f = per.out / "cache" / f"runs_{d}.parquet"
        if f.exists():
            rows.append(pd.read_parquet(f))
            continue
        market = per.market(d)
        cal = per.calibration(d)
        mu, k_tier = per.mu(d, cal)
        pols = policy_fn(per, d, cal, mu[SHUFFLE] if placebo else mu)
        day_rows = []
        for seed in seeds_for(d):
            st = stream_fn(seed, market, desk.LAT, cal.pair_scale)
            for pol in pols:
                res = desk.simulate(market, cal, st, pol, world)
                s = desk.summarise(cal, st, res)
                row = {"day": d.isoformat(), "seed": seed, "policy": pol.name}
                row.update({k: v for k, v in s.items() if np.ndim(v) == 0})
                for k in ("fills", "rejects", "reject_pnl", "spread_by_tier", "volume_by_tier", "requests"):
                    for t, v in enumerate(s[k]):
                        row[f"{k}_{t}"] = float(v)
                row["absent"] = int((res["status"] == 3).sum())
                row["book_cost"] = float(res["book_cost"])
                day_rows.append(row)
        df = pd.DataFrame(day_rows)
        df["k_tier"] = json.dumps(np.round(k_tier, 6).tolist())
        df.to_parquet(f)
        rows.append(df)
        log(f"{d}: {len(day_rows)} runs, {time.time() - t0:.0f} s elapsed", flush=True)
    allrows = pd.concat(rows, ignore_index=True)
    allrows.to_parquet(per.out / "runs.parquet")
    log(f"done: {len(allrows)} runs over {len(per.eval_days)} days in {time.time() - t0:.0f} s", flush=True)
    return allrows


def main(argv=None):
    ap = argparse.ArgumentParser(prog="python -m g10desk.harness")
    sub = ap.add_subparsers(dest="cmd", required=True)
    for name in ("run", "c5", "c6", "c6x", "c7", "c8", "c9", "c10", "c11", "m9", "f8", "f8b", "f1", "f6", "f5", "f9",
                 "f11", "f7", "micro", "f7c", "i", "i2", "frontier", "r"):
        r = sub.add_parser(name)
        r.add_argument("lo")
        r.add_argument("hi")
        r.add_argument("out")
        r.add_argument("--stats-cache", default=None)
        r.add_argument("--variant", default=None, help="capacity:x, informed:x, hit:x, spread:x or placebo")
        r.add_argument("--grid-ms", type=int, default=100, help="simulation grid (robustness: 10)")
        r.add_argument("--lat-ms", type=int, default=100, help="the desk's price latency, ms")
    a = ap.parse_args(argv)
    lo, hi = dt.date.fromisoformat(a.lo), dt.date.fromisoformat(a.hi)
    if (a.grid_ms, a.lat_ms) != (100, 100):
        desk.set_grid(a.grid_ms, a.lat_ms, 100)                         # the last-look hold stays 100 ms
    if a.cmd == "run":
        run_period(lo, hi, a.out, stats_cache=a.stats_cache, variant=a.variant)
    elif a.cmd == "c5":
        run_experiment(lo, hi, a.out, WORLD_C5, policies_c5, a.stats_cache, variant=a.variant)
    elif a.cmd == "c7":
        run_experiment(lo, hi, a.out, desk.NEUTRAL, policies_c7, a.stats_cache, stream_fn=flow.stream_clients, variant=a.variant)
    elif a.cmd == "c8":
        run_experiment(lo, hi, a.out, desk.NEUTRAL, policies_c8, a.stats_cache, variant=a.variant)
    elif a.cmd == "c10":
        run_experiment(lo, hi, a.out, WORLD_C10, policies_c10, a.stats_cache, variant=a.variant)
    elif a.cmd == "c11":
        run_experiment(lo, hi, a.out, desk.NEUTRAL, policies_c11, a.stats_cache, variant=a.variant)
    elif a.cmd == "c6x":
        run_experiment(lo, hi, a.out, WORLD_C6, policies_c6x, a.stats_cache, variant=a.variant)
    elif a.cmd == "c9":
        run_experiment(lo, hi, a.out, desk.NEUTRAL, policies_c9, a.stats_cache, variant=a.variant)
    elif a.cmd == "m9":
        run_experiment(lo, hi, a.out, WORLD_M9, policies_m9, a.stats_cache, variant=a.variant)
    elif a.cmd == "f8":
        run_experiment(lo, hi, a.out, desk.NEUTRAL, policies_f8, a.stats_cache, variant=a.variant)
    elif a.cmd == "f8b":
        run_experiment(lo, hi, a.out, desk.NEUTRAL, policies_f8b, a.stats_cache, variant=a.variant)
    elif a.cmd == "f1":
        run_experiment(lo, hi, a.out, desk.NEUTRAL, PoliciesF1(), a.stats_cache, variant=a.variant)
    elif a.cmd == "f6":
        run_experiment(lo, hi, a.out, WORLD_C6, policies_f6, a.stats_cache, variant=a.variant)
    elif a.cmd == "f5":
        run_experiment(lo, hi, a.out, WORLD_C5, policies_f5, a.stats_cache, variant=a.variant)
    elif a.cmd == "f9":
        run_experiment(lo, hi, a.out, desk.NEUTRAL, policies_f9, a.stats_cache, variant=a.variant)
    elif a.cmd == "f11":
        run_experiment(lo, hi, a.out, desk.NEUTRAL, PoliciesF11(), a.stats_cache, variant=a.variant)
    elif a.cmd == "f7":
        run_experiment(lo, hi, a.out, desk.NEUTRAL, policies_f7, a.stats_cache, stream_fn=flow.stream_clients, variant=a.variant)
    elif a.cmd == "micro":
        ms = MicroStream(Path(__file__).resolve().parents[1] / "results" / "micro" / "microprice_EURUSD.json")
        run_experiment(lo, hi, a.out, desk.NEUTRAL, policies_micro, a.stats_cache, stream_fn=ms, days=ms.test_days, variant=a.variant)
    elif a.cmd == "f7c":
        run_experiment(lo, hi, a.out, desk.NEUTRAL, policies_f7c, a.stats_cache, stream_fn=flow.stream_clients, variant=a.variant)
    elif a.cmd == "i":
        run_experiment(lo, hi, a.out, WORLD_I, policies_i, a.stats_cache, variant=a.variant)
    elif a.cmd == "i2":
        run_experiment(lo, hi, a.out, WORLD_I, policies_i2, a.stats_cache, variant=a.variant)
    elif a.cmd == "frontier":
        run_experiment(lo, hi, a.out, WORLD_I, policies_frontier, a.stats_cache, variant=a.variant)
    elif a.cmd == "r":
        run_experiment(lo, hi, a.out, desk.NEUTRAL, policies_r, a.stats_cache, variant=a.variant)
    else:
        run_experiment(lo, hi, a.out, WORLD_C6, policies_c6, a.stats_cache, variant=a.variant)


if __name__ == "__main__":
    main()
