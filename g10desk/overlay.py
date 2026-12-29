"""A risk layer on the desk's static rule (docs/prereg.md, the risk layer's note; docs/method.md, "The risk layer"), every
setting derived from the rule's own theory or estimated walk-forward from data. The simulator applies it (sim2.run2's
ro_* arguments): at the start of every row A <- s A and B <- B + (s - 1) B_A, which is the stationary rule at risk
aversion s^2 gamma (A M A = (gamma / 2) Sigma gives A proportional to sqrt(gamma); M B = -(c1 + T[A]) with T linear in
A, B_A = -M^-1 T[A]), with s = s_mkt s_dd; and a cap on each currency's position.

- s_mkt, derived: the rule at a covariance c Sigma is the rule at c gamma, so the row's scale is sqrt(c), c the mean over
  currencies of the forecast variance over the calibrated one; no floor and no cap. The forecast (estimated): the
  seasonal pattern of the row's 5-minute interval (seasonal.fff_fit on the calibration days: Fourier terms and the
  scheduled-event dummies of 08:30 and 10:00 New York and 16:00 London) times an EWMA of squared 30-second returns (the
  calibrated covariance's own frequency) deflated by the pattern, whose half-life is the one of HL_GRID with the lowest
  QLIKE loss of 5-minute variance forecasts on the calibration days (qlike_losses). It depends on market prices only, so
  in the neutral world it is computed before the simulation, causally (row g uses the returns completed by row g;
  market_scaling), and passed as the per-row multiplier.
- s_dd and the caps, estimated: for each evaluation month, on its calibration days (one probe stream each), the
  drawdown limit L and the multiplier the risk aversion takes for the rest of a day once its P&L has fallen L below its
  running peak, then the cap on each currency's position, are those of the grids (each including "off") with the highest
  mean daily P&L at the desk's registered risk appetite, 80% internalisation: every setting at its own gamma for 80%
  on those days (at_internalisation, choose). C3 gets its gamma the same way, so the two meet at one risk appetite. Their
  uncertainty is the share of 200 bootstrap resamples of the days in which each grid point wins. (The rule's own
  objective cannot rank them: at the gamma for 80% internalisation its risk charge, (gamma / 2) times the integral of
  q' Sigma q dt, is ten to thirty times the day's P&L, the rule carrying about ten times the inventory its model
  predicts, so it rewards any cut in inventory whatever it costs: the first smoke test before the registration.)

The limits cannot come from the rule's model: its closed loop (closed_loop: the stationary position covariance S of
dq/dt = -M A q with the requests' jumps, the day's inventory P&L SD sqrt(T tr(Sigma S))) leaves out the hedge's dead
zone and the clustering of the flow, and on 1 Apr 2026 it put three stationary SDs of the positions at 1.8-7.4 USD m,
where the rule carried up to 80, and two daily SDs at 28 thousand USD, where the rule's daily P&L has an SD of about 89.
"""
import dataclasses

import numpy as np
import scipy.linalg as sla
from scipy.signal import lfilter

from g10desk import flow, theory

DAY_S = 14 * 3600.0             # the desk's day, 07:00-21:00 UTC
HL_GRID = (30.0, 60.0, 120.0, 300.0, 600.0, 1200.0, 2400.0, 3600.0)     # s, the half-lives the estimate chooses from
QLIKE_STEP, QLIKE_AHEAD, QLIKE_BURN = 30.0, 10, 60                       # 30-s returns, 5-minute forecasts, 30 min
DD_LEVELS = (0.25, 0.5, 0.75, 1.0, 1.5, 2.0, 3.0)   # drawdown limits searched, in medians of the largest drawdowns
DD_MULTS = (1.5, 2.0, 4.0, 8.0)      # risk-aversion scales searched after the limit (s_dd = sqrt of the gamma multiple)
CAP_LEVELS = (1.0, 1.5, 2.0)         # caps searched, in each currency's largest calibration-day position
TARGET = 0.80                        # the desk's registered risk appetite (docs/prereg.md; BIS spot internalisation)
BOOT = 200


def closed_loop(classes, sigma, eta, gamma):
    """(A, B, B_A, S, daily SD) of the multi-currency rule with the request classes `classes`."""
    a, b, m = theory.riccati(classes, sigma, eta, gamma, return_m=True)
    lam, z, v = classes["lam"], classes["z"], classes["v"]
    _, a1, a2 = theory.hamiltonian(classes["mu"], classes["alpha"], classes["beta"])
    vav = np.einsum("ki,ij,kj->k", v, a, v)
    b_a = -np.linalg.solve(m, np.einsum("k,ki->i", 2 * lam * a2 * vav / z, v))
    jumps = np.einsum("k,ki,kj->ij", lam * -a1, v, v)
    s = sla.solve_continuous_lyapunov(m @ a, jumps)
    s = (s + s.T) / 2
    return a, b, b_a, s, float(np.sqrt(DAY_S * np.trace(sigma @ s)))


def qlike_losses(r30, s30=None):
    """For one day's 30-second returns r30 (n, k), bp, and the seasonal pattern of each return's interval s30 (n, k)
    (ones when None): the mean QLIKE loss, over the currencies and every 5-minute boundary after the first 30 minutes,
    of forecasting the next 5 minutes' realised variance by the pattern times an EWMA of squared deflated returns
    (started at the first 5 minutes' mean), one loss per half-life of HL_GRID. QLIKE = RV / F - log(RV / F) - 1, over
    the boundaries where both are positive."""
    s2 = np.ones_like(r30) if s30 is None else s30 ** 2
    sq, dq = r30 ** 2, r30 ** 2 / s2
    n, k = sq.shape
    out = np.zeros(len(HL_GRID))
    for j, h in enumerate(HL_GRID):
        keep = 0.5 ** (QLIKE_STEP / h)
        v = dq[:QLIKE_AHEAD].mean(axis=0)
        losses = []
        for t in range(n):
            v = keep * v + (1.0 - keep) * dq[t]
            if t + 1 >= QLIKE_BURN and (t + 1) % QLIKE_AHEAD == 0 and t + 1 + QLIKE_AHEAD <= n:
                f = v * s2[t + 1:t + 1 + QLIKE_AHEAD].sum(axis=0)
                rv = sq[t + 1:t + 1 + QLIKE_AHEAD].sum(axis=0)
                ok = (f > 0) & (rv > 0)
                x = rv[ok] / f[ok]
                losses.extend(x - np.log(x) - 1.0)
        out[j] = float(np.mean(losses)) if losses else np.nan
    return out


def best_half_life(losses):
    """The half-life of HL_GRID with the lowest summed loss over days (losses: (n_days, len(HL_GRID)))."""
    return HL_GRID[int(np.nanargmin(np.nansum(np.asarray(losses), axis=0)))]


def market_scaling(values, var30, pattern5, half_life, rows30=300):
    """s_mkt for each row of a day: values (n, k) the currencies' USD values on the grid, var30 (k,) the calibrated
    variance of a 30-second return (bp^2: the covariance's own frequency; at 100 ms the variance is lower, the moves
    arriving in steps), pattern5 (168, k) the day's seasonal pattern by 5-minute interval. The EWMA of squared
    30-second returns (bp) deflated by the pattern starts at var30 and takes each return when it completes; row g's
    forecast is the pattern of its interval times the EWMA of the returns completed by row g; s_mkt = sqrt(mean over
    currencies of forecast / var30)."""
    n = values.shape[0]
    pts = values[::rows30]
    r30 = np.log(pts[1:] / pts[:-1]) * 1e4
    rows5 = 10 * rows30
    p30 = pattern5[np.minimum(np.arange(r30.shape[0]) // 10, pattern5.shape[0] - 1)]
    keep = 0.5 ** (QLIKE_STEP / half_life)
    v30, _ = lfilter([1.0 - keep], [1.0, -keep], r30 ** 2 / p30 ** 2, axis=0, zi=(keep * var30)[None, :])
    done = np.arange(n) // rows30 - 1                                # the last 30-second return completed by row g
    v_row = np.where(done[:, None] >= 0, v30[np.clip(done, 0, None)], var30[None, :])
    s2 = pattern5[np.minimum(np.arange(n) // rows5, pattern5.shape[0] - 1)] ** 2
    return np.sqrt((s2 * v_row / var30[None, :]).mean(axis=1))


def at_internalisation(intern, pnl, gammas, target):
    """A policy's gamma for internalisation `target` and its mean daily P&L there: intern and pnl (n_gamma, n_days) on the
    increasing grid `gammas`; both interpolated linearly in log gamma between the bracketing grid points of the mean
    internalisation (which falls with gamma), the grid's end when the target lies outside it."""
    mi, mp, lg = intern.mean(axis=1), pnl.mean(axis=1), np.log(np.asarray(gammas, dtype=float))
    if target >= mi[0]:
        return float(gammas[0]), float(mp[0])
    if target <= mi[-1]:
        return float(gammas[-1]), float(mp[-1])
    j = int(np.nonzero(mi <= target)[0][0])
    w = (mi[j - 1] - target) / (mi[j - 1] - mi[j])
    return float(np.exp(lg[j - 1] + w * (lg[j] - lg[j - 1]))), float(mp[j - 1] + w * (mp[j] - mp[j - 1]))


def choose(intern, pnl, gammas, target):
    """The setting with the highest mean daily P&L at internalisation `target` (intern and pnl (n_settings, n_gamma,
    n_days)), each setting's gamma there, and each setting's share of BOOT bootstrap resamples of the days in which it
    wins."""
    best = [at_internalisation(i, p, gammas, target) for i, p in zip(intern, pnl)]
    rng = np.random.default_rng(20261102)
    wins = np.zeros(len(best))
    for _ in range(BOOT):
        sel = rng.integers(0, intern.shape[2], intern.shape[2])
        wins[int(np.argmax([at_internalisation(i[:, sel], p[:, sel], gammas, target)[1]
                            for i, p in zip(intern, pnl)]))] += 1
    return int(np.argmax([b[1] for b in best])), [b[0] for b in best], [b[1] for b in best], (wins / BOOT).tolist()


def layer_policy(base, cal, gamma, mu, s_mkt, settings, parts=("mkt", "dd", "cap"), name=None):
    """`base` (the static rule at gamma with adverse selection mu, as desk.policies builds it) with the layer's `parts`:
    "mkt" the per-row s_mkt, "dd" the drawdown limit and multiplier of `settings`, "cap" its caps; the simulator's ro_*
    arguments in the policy's `ro` field (its own volatility EWMA off: s_mkt comes in as the per-row multiplier)."""
    classes = flow.classes(cal.pair_scale, cal.la_rate, mu)
    a, b, b_a, _, _ = closed_loop(classes, cal.sigma, cal.eta, gamma)
    assert np.allclose(a, base.a) and np.allclose(b, base.b)
    var_row = np.diag(cal.sigma) * 0.1
    ev = np.asarray(s_mkt, dtype=float) if "mkt" in parts else np.ones(len(s_mkt))
    dd = settings["dd"] if "dd" in parts and settings["dd"] else 0.0
    dmult = settings["dmult"] if "dd" in parts and settings["dd"] else 1.0
    cap = np.asarray(settings["cap"], dtype=float) if "cap" in parts and settings["cap"] is not None else np.zeros(9)
    return dataclasses.replace(base, name=name or base.name, ro=(1.0, var_row, 1.0, dd, dmult, ev, cap, b_a))
