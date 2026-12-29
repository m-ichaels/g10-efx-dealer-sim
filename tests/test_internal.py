"""M10: market making with an internal exchange (arXiv:2512.04603), g10desk/internal.py."""
import json
import re
from pathlib import Path

import numpy as np
import pytest

from g10desk import internal as il

PAPER = Path(__file__).resolve().parents[1] / "docs" / "papers" / "2512.04603.json"


def test_depths_are_the_maximisers():
    """(2.8) and the exponential term of (2.7): sup over delta of lam exp(-kappa delta) (z delta + dh) is attained at
    delta = 1 / kappa - dh / z with value z lam exp(kappa dh / z - 1) / kappa."""
    grid = np.linspace(-20, 20, 400001)
    for k, z in enumerate(il.Z):
        for dh in (-3.0, -0.4, 0.0, 0.7, 2.5):
            f = il.LAM[k] * np.exp(-il.KAPPA[k] * grid) * (z * grid + dh)
            best = grid[f.argmax()]
            assert best == pytest.approx(1 / il.KAPPA[k] - dh / z, abs=2e-4)
            assert f.max() == pytest.approx(z * il.LAM[k] * np.exp(il.KAPPA[k] * dh / z - 1) / il.KAPPA[k], rel=1e-8)


def _iterated(algo, rho, q_max, dt, horizon):
    """Reference solver: the same explicit step, with the obstacle h = max(continuation, M h) imposed by Jacobi
    fixed-point iteration (the obvious scheme for a QVI) instead of the exact sweep in q."""
    lbar, p, mu, nu = il.ALGOS[algo]
    nq, nl = 2 * q_max + 1, 2 * lbar
    q = np.arange(-q_max, q_max + 1)[:, None]
    l = np.arange(1 - lbar, lbar + 1)[None, :]
    h = np.repeat(-il.ALPHA * q.astype(float) ** 2, nl, axis=1)
    for _ in range(int(round(horizon / dt))):
        r = -il.PHI * q ** 2 - il.PSI * np.maximum(l, 0) + 0.0 * h
        for k, z in enumerate(il.Z):
            c = z * il.LAM[k] * np.exp(-1) / il.KAPPA[k]
            r[:nq - z] += c * np.exp(il.KAPPA[k] * (h[z:] - h[:nq - z]) / z)
            r[z:] += c * np.exp(il.KAPPA[k] * (h[:nq - z] - h[z:]) / z)
        on = (l > 0)[0]
        r[:, on] += nu * (h[:, np.nonzero(on)[0] - lbar] - h[:, on])
        r[:, ~on] += mu * (h[:, np.nonzero(~on)[0] + lbar] - h[:, ~on])
        cont = h + dt * r
        new = cont.copy()
        while True:
            m = np.full_like(new, -np.inf)
            m[:-1, lbar] = p * new[1:, nl - 1] + (1 - p) * new[1:, lbar - 1] - rho
            m[:-1, lbar + 1:] = new[1:, lbar:nl - 1] - rho
            nxt = np.maximum(cont, m)
            if np.array_equal(nxt, new):
                break
            new = nxt
        h = new
    return h, m > cont


@pytest.mark.parametrize("algo,rho", [("iceberg", 0.1), ("twap", -0.3), ("full amount", 0.0)])
def test_exact_sweep_equals_iterated_obstacle(algo, rho):
    sol = il.solve(algo, rho, q_max=12, dt=0.05, horizon=40.0)
    h, take = _iterated(algo, rho, 12, 0.05, 40.0)
    assert np.allclose(sol.h, h, rtol=0, atol=1e-9)
    assert np.array_equal(sol.take, take)


def test_execution_regions_stated_in_the_text():
    """p. 6-7, rho~ = 0, t = 0: iceberg q < -1, TWAP q < 0, full amount (10 units) q < 5."""
    assert il.solve("iceberg", 0.0).q_star() == -2
    assert il.solve("twap", 0.0).q_star() == -1
    assert il.solve("full amount", 0.0).q_star(10) == 4


def test_an_order_never_worth_taking_changes_nothing():
    """No penalty on the order, no cancellation or arrival, and an offset far beyond any edge: the order is never
    taken and the value at l = 1 is the value without an order."""
    sol = il.solve((1, 0.0, 0.0, 0.0), 50.0, q_max=20, dt=0.05, psi=0.0)
    assert sol.q_star() is None
    assert np.allclose(sol.h[:, sol.col(1)], sol.h[:, sol.col(0)], rtol=0, atol=1e-12)


def _printed_41(as_ask, l, price):
    """Eq. (4.1) transcribed term by term, sizes 1-based with z_0 = 0 (l = 1 only)."""
    z, d = [0, 1, 5, 10], [0.0] + list(as_ask)

    def m(r):
        return (z[r] * d[r] - z[r - 1] * d[r - 1]) / (z[r] - z[r - 1])
    i = min(k for k in (1, 2, 3) if price < d[k])
    out = list(as_ask)
    for j in range(i, 4):
        s = l * price + z[i - 1] * d[i - 1] + l * sum(m(r - 1) for r in range(i + 1, j + 1))
        s += sum((z[r] - z[r - 1] - l) * m(r) for r in range(i, j + 1))
        out[j - 1] = s / z[j]
    return np.array(out)


@pytest.mark.parametrize("price", [0.1, -0.3, 0.9, 1.5])
def test_naive_ladder_is_the_printed_formula_for_one_unit(price):
    as_ask = np.array([0.713, 1.231, 2.45])
    assert np.allclose(il.naive_ask(as_ask, 1, price), _printed_41(as_ask, 1, price), rtol=0, atol=1e-12)


def test_naive_ladder_full_amount_and_no_order():
    as_ask = np.array([0.713, 1.231, 2.45])
    assert np.allclose(il.naive_ask(as_ask, 10, 0.1), 0.1)                 # every size served by the client's units
    assert np.allclose(il.naive_ask(as_ask, 10, 0.9), [0.713, (0.713 + 4 * 0.9) / 5, (0.713 + 9 * 0.9) / 10])
    assert np.array_equal(il.naive_ask(as_ask, 0, 0.1), as_ask)
    assert np.array_equal(il.naive_ask(as_ask, 1, 3.0), as_ask)            # dearer than the whole ladder


def test_first_fills_of_table_2():
    """Table 2: the optimal strategy fills the full-amount order at once ('Always zero') and the TWAP order at once
    when it is aggressive (rho = -0.2); the iceberg at rho = -0.2 waits (21.1 s printed)."""
    for algo, rho, at_zero in (("full amount", 0.0, 1.0), ("twap", -0.2, 1.0), ("iceberg", -0.2, 0.0)):
        r = il.simulate(il.optimal_policy(il.solve(algo, rho)), algo, rho, n_paths=200, seed=5)
        assert np.mean(r["first"] == 0) == at_zero


@pytest.mark.skipif(not PAPER.exists(), reason="paper extraction missing")
def test_figure_3_boundaries():
    """M10 acceptance: q*(rho~) within one inventory unit of the digitised Fig. 3 at 95% or more of the 82 points.
    dt = 0.05 gives the same 82 boundaries as dt = 0.01 and 0.005 (results/reproductions/2512.04603.json)."""
    text = " ".join(json.loads(PAPER.read_text(encoding="utf-8"))["examples"][3]["figures_only"])
    rhos = np.round(np.arange(-1, 1.0001, 0.05), 2)
    close = n = 0
    for algo, name in (("iceberg", "Iceberg"), ("twap", "TWAP")):
        paper = np.array(json.loads(re.search(name + r" = (\[[^\]]*\])", text).group(1)))
        ours = np.array([il.solve(algo, r, dt=0.05).q_star() for r in rhos])
        close += int((np.abs(ours - paper) <= 1).sum())
        n += paper.size
    assert close / n >= 0.95
