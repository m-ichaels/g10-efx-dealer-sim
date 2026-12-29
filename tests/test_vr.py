"""M8 in full: the Volterra-Riccati rule (g10desk/vr.py)."""
import numpy as np
import pytest

from g10desk import theory, vr
from test_theory import random_classes

N_TIERS = 3


def _setup(seed=0, d=4):
    rng = np.random.default_rng(seed)
    classes = random_classes(rng, d, n=60)
    tier_of = rng.integers(0, N_TIERS, classes["lam"].size)
    x = rng.normal(size=(d, d))
    sigma = x @ x.T / d * 0.02 + np.eye(d) * 0.005
    eta = rng.uniform(0.05, 0.5, d)
    return classes, tier_of, sigma, eta, 0.01


def _run(p, ratio, kappa, nodes):
    return vr.coeffs(np.asarray(ratio, float), np.asarray(kappa, float), nodes, p["m_t"], p["c1_t"], p["t_t"],
                     p["n_inv"], p["h"], p["a_u"], p["b_u"])


def test_at_the_mean_flow_the_rule_is_the_stationary_one():
    classes, tier_of, sigma, eta, gamma = _setup()
    p = vr.pieces(classes, tier_of, N_TIERS, eta, sigma, gamma)
    kappa = np.array([0.01, 0.003, 0.05])
    a, b = _run(p, [1.0, 1.0, 1.0], kappa, vr.grid(kappa, p["omega"]))
    assert np.allclose(a, p["a_u"], rtol=1e-10, atol=1e-14) and np.allclose(b, p["b_u"], rtol=1e-10, atol=1e-14)


def test_a_lasting_change_in_flow_reaches_the_stationary_rule_for_that_flow():
    """kappa = 0: the forecast keeps each tier at r_t times its rate; integrated far enough back, A(0) and B(0) are the
    stationary solution for the scaled intensities."""
    classes, tier_of, sigma, eta, gamma = _setup(1)
    p = vr.pieces(classes, tier_of, N_TIERS, eta, sigma, gamma)
    ratio = np.array([2.0, 0.5, 1.4])
    nodes = np.linspace(0.0, 40_000.0, 8001)
    a, b = _run(p, ratio, np.zeros(N_TIERS), nodes)
    scaled = dict(classes, lam=classes["lam"] * ratio[tier_of])
    a_s, b_s = theory.riccati(scaled, sigma, eta, gamma)
    assert np.allclose(a, a_s, rtol=1e-6) and np.allclose(b, b_s, rtol=1e-5, atol=1e-10)


def test_the_integration_has_converged_on_the_default_grid():
    classes, tier_of, sigma, eta, gamma = _setup(2)
    p = vr.pieces(classes, tier_of, N_TIERS, eta, sigma, gamma)
    kappa = np.array([0.0058, 0.0027, 0.0167])
    ratio = [3.0, 0.4, 1.8]
    a40, b40 = _run(p, ratio, kappa, vr.grid(kappa, p["omega"]))
    a400, b400 = _run(p, ratio, kappa, vr.grid(kappa, p["omega"], ratio_max=100.0, first=0.1))
    assert np.allclose(a40, a400, rtol=1e-6) and np.allclose(b40, b400, rtol=1e-5, atol=1e-10)
    assert not np.allclose(a40, p["a_u"], rtol=1e-3)               # a burst does move the rule


def _lr(p, kappa, ratio):
    w, v = vr.linear_response(p, kappa)
    eps = np.asarray(ratio, float) - 1.0
    return p["a_u"] + np.einsum("t,tij->ij", eps, w), p["b_u"] + np.einsum("t,ti->i", eps, v)


@pytest.mark.parametrize("seed", [4, 5])
def test_linear_response_is_the_riccati_flow_to_second_order(seed):
    """Against the full nonlinear flow (fine RK4): the error of the first-order rule, relative to the change it
    describes, shrinks in proportion to the deviation (so the dropped terms are second order)."""
    classes, tier_of, sigma, eta, gamma = _setup(seed)
    p = vr.pieces(classes, tier_of, N_TIERS, eta, sigma, gamma)
    kappa = np.array([0.0058, 0.0027, 0.0167])
    nodes = vr.grid(kappa, p["omega"], ratio_max=40.0, first=0.1)
    errs = []
    for scale in (0.2, 0.1):
        ratio = 1.0 + scale * np.array([1.0, -0.5, 0.7])
        a_ex, b_ex = _run(p, ratio, kappa, nodes)
        a_lr, b_lr = _lr(p, kappa, ratio)
        da, db = a_ex - p["a_u"], b_ex - p["b_u"]
        errs.append((np.abs(a_lr - a_ex).max() / np.abs(da).max(), np.abs(b_lr - b_ex).max() / np.abs(db).max()))
    assert errs[1][0] < 0.6 * errs[0][0] and errs[1][1] < 0.6 * errs[0][1]      # halves with the deviation
    assert errs[1][0] < 0.05 and errs[1][1] < 0.05


def test_the_quadratic_rule_leaves_a_third_order_error():
    """Against the full flow: with the second-order terms the error, relative to the change it describes, falls with the
    square of the deviation (so what is dropped is third order) and is far below the linear rule's."""
    classes, tier_of, sigma, eta, gamma = _setup(7)
    p = vr.pieces(classes, tier_of, N_TIERS, eta, sigma, gamma)
    kappa = np.array([0.0058, 0.0027, 0.0167])
    w, v = vr.linear_response(p, kappa)
    w2, v2 = vr.quadratic_response(p, kappa, w, v)
    nodes = vr.grid(kappa, p["omega"], ratio_max=40.0, first=0.1)
    quad, lin = [], []
    for scale in (0.4, 0.2):
        eps = scale * np.array([1.0, -0.5, 0.7])
        a_ex, b_ex = _run(p, 1 + eps, kappa, nodes)
        a_l, b_l = p["a_u"] + np.einsum("t,tij->ij", eps, w), p["b_u"] + np.einsum("t,ti->i", eps, v)
        a_q = a_l + np.einsum("t,s,tsij->ij", eps, eps, w2)
        b_q = b_l + np.einsum("t,s,tsi->i", eps, eps, v2)
        da, db = np.abs(a_ex - p["a_u"]).max(), np.abs(b_ex - p["b_u"]).max()
        quad.append((np.abs(a_q - a_ex).max() / da, np.abs(b_q - b_ex).max() / db))
        lin.append((np.abs(a_l - a_ex).max() / da, np.abs(b_l - b_ex).max() / db))
    assert quad[1][0] < 0.35 * quad[0][0] and quad[1][1] < 0.35 * quad[0][1]     # quarters as the deviation halves
    assert quad[1][0] < 0.1 * lin[1][0] and quad[1][1] < 0.1 * lin[1][1]


def _forecast_noise(rng, nodes, n_paths, s0, kappa, eps):
    """Gaussian deviations z of a tier's flow ratio from its forecast with the Hawkes covariance
    var(min(u, w)) exp(-kappa |u - w|), var(u) = s0 (1 - e^-2 kappa u) + 2 s0 eps (e^-kappa u - e^-2 kappa u),
    sampled exactly at the nodes (a Gauss-Markov process)."""
    var = s0 * (1 - np.exp(-2 * kappa * nodes)) + 2 * s0 * eps * (np.exp(-kappa * nodes) - np.exp(-2 * kappa * nodes))
    z = np.zeros((n_paths, nodes.size))
    for i in range(1, nodes.size):
        f = np.exp(-kappa * (nodes[i] - nodes[i - 1]))
        z[:, i] = f * z[:, i - 1] + np.sqrt(max(var[i] - f ** 2 * var[i - 1], 0.0)) * rng.standard_normal(n_paths)
    return z


@pytest.mark.parametrize("eps", [0.0, 2.0])
def test_the_covariance_correction_is_the_mean_second_order_response(eps):
    """eq. 38 against antithetic Monte Carlo of the full Riccati flow: forecast curves 1 + z with z drawn with the
    Hawkes covariance (stationary base, the variance of a tier whose intensity is eps above its mean);
    (A(z) + A(-z)) / 2 - A(1) is the second-order response plus fourth-order terms, and its mean over paths is the
    correction."""
    classes, tier_of, sigma, eta, gamma = _setup(8, d=3)
    p = vr.pieces(classes, tier_of, N_TIERS, eta, sigma, gamma)
    kappa = np.array([0.05, 0.0, 0.0])
    jump, lam_bar = np.array([0.1, 0.0, 0.0]), np.array([0.5, 0.0, 0.0])          # s0 = 0.05
    w, v = vr.linear_response(p, kappa)
    na0, na1, nb0, nb1 = vr.noise_correction(p, kappa, w, v, jump, lam_bar)
    na, nb = na0[0] + eps * na1[0], nb0[0] + eps * nb1[0]
    assert not na0[1:].any() and not nb1[1:].any()                                 # tiers without noise add nothing
    lam = np.linalg.eigvals(p["a_u"] @ (p["n_inv"] + p["m_t"].sum(0))).real
    nodes = np.linspace(0.0, 15.0 / (2 * lam.min()), 6001)
    assert nodes[1] * (2 * lam.max() + kappa[0]) < 0.05
    z = _forecast_noise(np.random.default_rng(9), nodes, 800, jump[0] ** 2 * lam_bar[0] / (2 * kappa[0]), kappa[0], eps)
    one = np.ones((N_TIERS, nodes.size))
    args = (p["m_t"], p["c1_t"], p["t_t"], p["n_inv"], p["h"], p["a_u"], p["b_u"])
    a1, b1 = vr.coeffs_path(nodes, one, *args)
    xa, xb = [], []
    for zi in z:
        up, dn = one.copy(), one.copy()
        up[0] += zi
        dn[0] -= zi
        (ap, bp), (am, bm) = vr.coeffs_path(nodes, up, *args), vr.coeffs_path(nodes, dn, *args)
        xa.append((ap + am) / 2 - a1)
        xb.append((bp + bm) / 2 - b1)
    xa, xb = np.array(xa), np.array(xb)
    for mc, formula in ((xa, na), (xb, nb)):
        mean, se = mc.mean(0), mc.std(0, ddof=1) / np.sqrt(len(mc))
        assert np.abs(formula).max() > 8 * se.max()                                # the check has power
        assert (np.abs(mean - formula) <= 4 * se + 0.02 * np.abs(formula).max()).all()


def test_more_expected_flow_lowers_the_inventory_curvature():
    """More expected flow means inventory is easier to work off, so A falls (in the positive-definite order)."""
    classes, tier_of, sigma, eta, gamma = _setup(3)
    p = vr.pieces(classes, tier_of, N_TIERS, eta, sigma, gamma)
    kappa = np.array([0.01, 0.01, 0.01])
    a_hi, _ = _run(p, [3.0, 3.0, 3.0], kappa, vr.grid(kappa, p["omega"]))
    assert np.linalg.eigvalsh(p["a_u"] - a_hi).min() > 0
