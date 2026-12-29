"""M3 and M5 acceptance: the EURUSD example of Barzykin, Bergault and Gueant (arXiv:2112.02269) through this
repository's quadratic approximation and simulator.

Paper inputs (arXiv:2112.02269, pages 3-7): two tiers with logistic hit curves (alpha, beta) = (-0.3, 5/bp)
and (-1.9, 15/bp), sizes 1-50 M EUR with intensities 1800 a day times (0.4, 0.25, 0.19, 0.1, 0.05, 0.01) per side and
tier, sigma = 50 bp per sqrt(day), hedging cost eta v^2 + phi |v| with eta = 1e-5 bp day / M and phi = 0.1 bp,
permanent impact k = 0.005 bp / M, gamma = 2e-3 / (bp M). Printed results checked: inventory-neutral top-of-book spreads
0.26 bp (price-sensitive tier) and 0.55 bp (less sensitive tier); maximum turnover about 31 bn EUR a day; turnover with
the optimal strategy about 10 bn EUR a day. Reported beside the paper's external benchmarks (not its own results): the
internalisation level and the inventory's e-folding time (the paper compares with 80% and 1.39 minutes).

The paper solves the HJB on a grid; this script uses the quadratic approximation (theory.riccati) and simulates the
desk for SIM_DAYS days on a random-walk mid with Poisson requests. Units here: seconds (the paper's per-day inputs are
converted with a 24-hour day, as its own '0.05 days (72 minutes)' implies).
"""
import json
import sys
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from g10desk import theory                                              # noqa: E402
from g10desk.market import PAIR_BASE, PAIR_QUOTE                         # noqa: E402
from g10desk.sim2 import neutral_tail, run2                             # noqa: E402
from g10desk.universe import PAIRS                                      # noqa: E402

DAY = 86_400.0
TIERS = ((-0.3, 5.0), (-1.9, 15.0))                                     # (alpha, beta / bp): less, more price-sensitive
SIZES = np.array([1, 2, 5, 10, 20, 50], float)
RATIOS = np.array([0.4, 0.25, 0.19, 0.1, 0.05, 0.01])
LAM, SIGMA, ETA, PHI, K = 1800.0, 50.0, 1e-5, 0.1, 0.005
GAMMA = 2e-3
EURUSD = PAIRS.index("EURUSD")
STEP_S, SIM_DAYS = 0.1, 2.0


def classes():
    """Both sides of every tier and size, intensities per second; the desk's position change v in EUR (USD m)."""
    rows = []
    for alpha, beta in TIERS:
        for z, r in zip(SIZES, RATIOS):
            for side in (1, -1):                                       # +1 the client buys EUR: the desk sells
                rows.append((LAM * r / DAY, z, -side * z, alpha, beta))
    lam, z, v, a, b = (np.array(x, float) for x in zip(*rows))
    return {"lam": lam, "z": z, "v": v[:, None], "alpha": a, "beta": b, "mu": np.zeros(len(lam))}


def quotes_at_zero(a):
    """Top-of-book (1 M) bid plus ask offsets at zero inventory, per tier."""
    out = []
    for alpha, beta in TIERS:
        p = theory.inventory_cost(np.zeros(1), np.array([-1.0]), 1.0, a, np.zeros(1))
        out.append(2 * float(theory.optimal_markup(p, alpha, beta)))
    return out


def simulate(a, seed=0, gamma=GAMMA):
    rng = np.random.default_rng(seed)
    n_rows = int(SIM_DAYS * DAY / STEP_S)
    sig_step = SIGMA / np.sqrt(DAY / STEP_S) * 1e-4
    value = np.ones((n_rows, 9))
    value[:, 0] = 1.1 * np.exp(np.cumsum(rng.normal(0, sig_step, n_rows)))
    psi = np.full((n_rows, 9), PHI)
    cl = classes()
    horizon = n_rows * STEP_S
    counts = rng.poisson(cl["lam"] * horizon)
    k_idx = np.repeat(np.arange(len(counts)), counts)
    rows = np.sort(np.floor(rng.uniform(0, n_rows, k_idx.size))).astype(np.int64)
    k_idx = k_idx[np.argsort(rng.uniform(size=k_idx.size))]            # classes in random order along the rows
    tier = (k_idx // (2 * SIZES.size)).astype(np.int64)
    side = np.where(k_idx % 2 == 0, 1, -1).astype(np.int64)
    z = cl["z"][k_idx]
    n = rows.size
    alpha, beta = cl["alpha"][k_idx], cl["beta"][k_idx]
    eta_s = np.full(9, ETA * DAY)                                       # per-second units: eta v_s^2 with v_s in M/s
    kappa = np.zeros(9)
    kappa[0] = K
    keff = np.zeros(9)
    keff[0] = K                                                         # permanent impact in the hedge signal (beta = 0)
    a9 = np.zeros((9, 9))
    a9[0, 0] = a[0, 0]
    res = run2(value, psi, rows, np.full(n, EURUSD), side, z, rng.uniform(size=n), np.zeros(n), tier, alpha, beta,
               alpha, beta, np.zeros(n), np.zeros(n, bool), np.full(n, 1e9), PAIR_BASE, PAIR_QUOTE, a9, np.zeros(9),
               eta_s, True, 0, 1e9, 10, 0, 0, STEP_S, 10, kappa, 0.0, 1.0, 1, 0.0, 0.0, 2, np.zeros((1, 9)),
               np.zeros(9), keff, np.zeros(n, np.int64), np.zeros(1), 1.0, np.ones(len(PAIRS)), 600, np.sqrt(60.0),
               False, False, False, np.zeros(2), np.zeros(2), np.zeros(2), np.zeros(2), np.zeros((2, 9, 9)),
               np.zeros((2, 9)), np.array([0.0, 1.0]), *([np.zeros(2)] * 7), *neutral_tail(n, 2))
    status, q_path = res[0], res[4][:, 0]
    filled = status == 1
    client_volume = z[filled].sum() / SIM_DAYS
    internalisation = 1 - res[10] / z[filled].sum()
    x = q_path - q_path.mean()
    acf = np.correlate(x[:200_000], x[:200_000], "full")[x[:200_000].size - 1:]
    acf = acf / acf[0]
    efold_s = float(np.argmax(acf < np.exp(-1))) * STEP_S * 10           # snapshots every 10 rows (1 s)
    return dict(turnover_eur_bn_per_day=client_volume / 1e3, internalisation=float(internalisation),
                inventory_efold_minutes=efold_s / 60, fills=int(filled.sum()))


def main():
    sigma2 = np.array([[SIGMA ** 2 / DAY]])
    out = {"paper": "arXiv:2112.02269", "inputs": dict(sizes=SIZES.tolist(), ratios=RATIOS.tolist(), lam=LAM,
                                                      sigma=SIGMA, eta=ETA, phi=PHI, k=K, gamma=GAMMA)}
    out["max_turnover_eur_bn"] = float(2 * LAM * (RATIOS * SIZES).sum() * len(TIERS) / 1e3)
    by_gamma = {}
    for g in (GAMMA, 1e-2):
        a, _ = theory.riccati(classes(), sigma2, np.array([ETA * DAY]), g)
        spreads = quotes_at_zero(a)
        sims = [simulate(a, seed, g) for seed in range(3)]
        by_gamma[str(g)] = dict(A=float(a[0, 0]), tob_spread_less_sensitive=spreads[0],
                                tob_spread_price_sensitive=spreads[1],
                                **{k: float(np.mean([s[k] for s in sims])) for k in sims[0]})
    out["by_gamma"] = by_gamma
    path = ROOT / "results" / "reproductions" / "2112.02269.json"
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(out, indent=1))
    print(json.dumps(out, indent=1))


if __name__ == "__main__":
    main()
