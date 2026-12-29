"""F5: the fair last-look protocol of arXiv:2603.07752 with quote and tolerance chosen together (g10desk/lastlook_hjb.py)."""
import numpy as np

from g10desk import lastlook_hjb as ll


def test_the_expected_increment_is_the_protocols_payoff():
    rng = np.random.default_rng(0)
    for delta, eps, p, j, z, m, nu in ((0.4, 0.2, 0.1, -0.05, 5.0, -0.05, 0.15), (0.2, 0.0, -0.1, -0.3, 1.0, 0.1, 0.3),
                                       (1.0, 0.5, 0.3, 0.0, 10.0, -0.4, 0.2)):
        y = m + nu * rng.standard_normal(2_000_000)
        pay = np.where(y < -eps, j, z * (delta - p + np.minimum(y, eps)))
        se = pay.std() / np.sqrt(pay.size)
        assert abs(pay.mean() - ll.increment(delta, eps, p, j, z, m, nu)) < 4 * se + 1e-12


def test_the_tolerance_and_the_quote_are_the_brute_force_optima():
    for alpha, beta, p, j, z, m, nu in ((-1.0, 4.0, 0.1, -0.05, 5.0, -0.05, 0.15), (0.5, 2.0, 0.0, -0.4, 2.0, -0.3, 0.2),
                                        (-0.5, 6.0, -0.2, 0.0, 1.0, 0.0, 0.1)):
        delta = p + 0.3
        e = ll.best_eps(delta, p, j, z, m, nu)
        grid = np.linspace(0.0, 3.0, 30001)
        vals = np.array([ll.increment(delta, x, p, j, z, m, nu) for x in grid])
        assert ll.increment(delta, e, p, j, z, m, nu) >= vals.max() - 1e-9
        d, e2, v = ll.best_quote(alpha, beta, p, j, z, m, nu)
        f = lambda dd: 1 / (1 + np.exp(alpha + beta * dd))
        dgrid = np.linspace(p - 3.0, p + 6.0, 1801)
        best = max(f(dd) * ll.increment(dd, ll.best_eps(dd, p, j, z, m, nu), p, j, z, m, nu) for dd in dgrid)
        assert v >= best - 1e-7 and abs(v - f(d) * ll.increment(d, e2, p, j, z, m, nu)) < 1e-12


def _tier(n=6, seed=1):
    rng = np.random.default_rng(seed)
    return dict(lam=rng.uniform(0.01, 0.05, n), alpha=rng.uniform(-1.0, 0.5, n), beta=rng.uniform(2.0, 6.0, n),
                pbar=rng.uniform(-0.05, 0.05, n), z=rng.choice([1.0, 2.0, 5.0], n), m=rng.uniform(-0.3, 0.0, n),
                nu=rng.uniform(0.1, 0.3, n))


def test_without_feedback_reputation_is_worth_nothing():
    t = _tier()
    w, avg, it = ll.reputation_value(**t, rho=0.01, rho_g=0.0)
    assert np.abs(w).max() < 1e-9 and avg > 0


def test_with_feedback_a_worse_score_is_worth_less_and_a_rejection_costs():
    t = _tier()
    w, avg, it = ll.reputation_value(**t, rho=0.01, rho_g=2.0)
    assert it < 50
    assert np.all(np.diff(w) < 0)                                         # W falls as the score worsens
    w0, avg0, _ = ll.reputation_value(**t, rho=0.01, rho_g=0.0)
    assert avg < avg0                                                     # feedback costs flow
