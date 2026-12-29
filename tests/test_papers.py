"""Acceptance checks against numbers printed in the papers."""
import json
from pathlib import Path

import numpy as np
import pytest

from g10desk import theory

PAPERS = Path(__file__).resolve().parents[1] / "docs" / "papers"


def param(doc, example, name):
    ex = next(e for e in doc["examples"] if e["name"].startswith(example))
    return ex["parameters"][name]["value"]


@pytest.mark.skipif(not (PAPERS / "2112.02269.json").exists(), reason="paper extraction missing")
def test_tob_spreads_and_maximum_turnover_of_2112_02269():
    """arXiv:2112.02269 pp. 4-8: tiers (-0.3, 5/bp) and (-1.9, 15/bp), sizes 1-50 M EUR at 1800 a day times the size
    ratios, sigma 50 bp per sqrt(day), eta 1e-5 bp day / M, gamma 2e-3. Printed: inventory-neutral top-of-book spreads
    0.55 bp (less price-sensitive) and 0.26 bp (price-sensitive); maximum turnover about 31 bn EUR a day."""
    import importlib.util
    spec = importlib.util.spec_from_file_location("rep", PAPERS.parents[1] / "scripts" / "reproduce_2112_02269.py")
    rep = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(rep)
    a, _ = theory.riccati(rep.classes(), np.array([[rep.SIGMA ** 2 / rep.DAY]]), np.array([rep.ETA * rep.DAY]),
                          rep.GAMMA)
    less, more = rep.quotes_at_zero(a)
    assert round(less, 2) == 0.55 and round(more, 2) == 0.26
    assert 2 * rep.LAM * (rep.RATIOS * rep.SIZES).sum() * 2 / 1e3 == pytest.approx(31.32, abs=0.005)


@pytest.mark.skipif(not (PAPERS / "2601.13421.json").exists(), reason="paper extraction missing")
def test_one_currency_riccati_reduces_to_the_closed_form_of_2601_13421():
    """arXiv:2601.13421 Section 4 (p. 5): sizes, intensities, sigmoid (a, b), sigma = 100 bp a day, gamma = 1e-3.
    The paper prints a top-of-book spread of about 0.5 bp and omega = sigma sqrt(2 gamma xi) of about 560 a day;
    the one-currency, no-hedging case of theory.riccati must give A = sigma sqrt(gamma / (8 xi)) and M A = omega."""
    doc = json.loads((PAPERS / "2601.13421.json").read_text(encoding="utf-8"))
    ex = "Numerical example"
    sizes = np.array(param(doc, ex, "size_ladder_Delta_n"), float)
    lam0 = np.array(param(doc, ex, "lambda0_n"), float)                 # per day
    a_n, b_n = float(param(doc, ex, "a_n")), float(param(doc, ex, "b_n"))
    sigma, gamma = float(param(doc, ex, "sigma")), float(param(doc, ex, "gamma"))
    delta0 = theory.optimal_markup(0.0, a_n, b_n)
    assert 2 * delta0 == pytest.approx(0.448, abs=0.001)                  # printed "about 0.5 bp" (top of book)
    _, _, h2 = theory.hamiltonian(0.0, a_n, b_n)
    xi = float(np.sum(lam0 * h2 * sizes))
    omega = sigma * np.sqrt(2 * gamma * xi)
    assert omega == pytest.approx(560, rel=0.01)                          # printed "omega about 560 day^-1"
    # the same from the multi-currency machinery: both sides of every size, no hedging (eta -> infinity)
    v = np.concatenate([-sizes, sizes])[:, None]
    classes = {"lam": np.concatenate([lam0, lam0]), "z": np.concatenate([sizes, sizes]), "v": v,
               "alpha": np.full(2 * sizes.size, a_n), "beta": np.full(2 * sizes.size, b_n),
               "mu": np.zeros(2 * sizes.size)}
    a, b, m = theory.riccati(classes, np.array([[sigma ** 2]]), np.array([1e30]), gamma, return_m=True)
    assert a[0, 0] == pytest.approx(sigma * np.sqrt(gamma / (8 * xi)), rel=1e-12)
    assert (m @ a)[0, 0] == pytest.approx(omega, rel=1e-12)
    assert abs(b[0]) < 1e-12                                              # symmetric flow: no constant skew
