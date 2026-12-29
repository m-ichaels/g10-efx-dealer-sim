"""Optimal quoting and hedging for a multi-currency FX dealer in the quadratic approximation.

Units: positions q in USD millions of each non-USD currency (its USD value), prices and markups in basis points,
money in bp x USD m (USD 100), time in seconds.

Model. A request of class k (tier, pair, side, size z_k) arrives at rate lam_k. Quoted at markup delta (bp from mid)
it trades with probability f_k(delta) = 1 / (1 + exp(alpha_k + beta_k delta)) and moves the desk's currency vector by
v_k. Informed requests carry an expected adverse move mu_k (bp) on the traded amount. The desk is charged
(gamma/2) q'Sigma q per second, Sigma the covariance of the currencies' USD values (bp^2 per second), and hedges at
rate xi (USD m per second) per currency against USD at cost psi |xi| + eta xi^2 per second.

Stationary HJB for the value function theta:
    0 = -(gamma/2) q'Sigma q + sum_k lam_k z_k H_k(p_k(q) + mu_k) + sup_xi [xi . grad theta(q) - L(xi)] - const,
    p_k(q) = (theta(q) - theta(q + v_k)) / z_k,  H_k(p) = sup_delta f_k(delta) (delta - p).
For the logistic f the supremum is explicit with the Lambert function W:
    H_k(p) = W(e^-(1 + alpha + beta p)) / beta,  delta*(p) = p + (1 + W) / beta,  hit probability W / (1 + W).
With H_k replaced by its second-order expansion at mu_k (a1 = H'(mu_k), a2 = H''(mu_k)) and L by eta xi^2, the
quadratic theta(q) = -q'Aq - q'B - C solves the HJB exactly:
    A M A = (gamma/2) Sigma,  M = sum_k 2 a2_k lam_k v_k v_k' / z_k + N^-1,  N = diag(eta),
    M B = -sum_k 2 lam_k (a1_k + a2_k v_k'A v_k / z_k) v_k.
The policy applies the exact optimal controls given theta: delta*_k(p_k(q) + mu_k) for quotes, and for hedging
xi*_i = sign(g_i) (|g_i| - psi_i)_+ / (2 eta_i) with g = -(2Aq + B), so small positions are warehoused.

The derivation is this repository's; the quadratic approximation is the approach of Gueant (arXiv:1605.01862) and
Bergault, Evangelista, Gueant and Vieira (arXiv:1810.04383), applied to FX dealers by Barzykin, Bergault and Gueant
(arXiv:2106.06974, arXiv:2112.02269, arXiv:2207.04100).
"""
import numpy as np


def lambertw(x):
    """Principal branch of the Lambert W function for x >= 0 (Halley's method)."""
    x = np.asarray(x, dtype=float)
    w = np.log1p(x)
    for _ in range(100):
        ew = np.exp(w)
        f = w * ew - x
        step = f / (ew * (w + 1) - (w + 2) * f / (2 * w + 2))
        w = w - step
        if np.all(np.abs(step) <= 1e-15 * (1 + np.abs(w))):
            break
    return w


def logistic_from_quote(markup, hit):
    """(alpha, beta) of the logistic hit curve whose optimal markup at zero inventory cost is `markup` (bp), with hit
    probability `hit` there."""
    w = hit / (1 - hit)
    return -1 - np.log(w) - w, (1 + w) / markup


def hit_prob(delta, alpha, beta):
    return 1 / (1 + np.exp(alpha + beta * delta))


def _w(p, alpha, beta):
    return lambertw(np.exp(-(1 + alpha + beta * np.asarray(p, dtype=float))))


def optimal_markup(p, alpha, beta):
    """argmax_delta f(delta) (delta - p)."""
    return p + (1 + _w(p, alpha, beta)) / beta


def hamiltonian(p, alpha, beta):
    """H(p), H'(p), H''(p)."""
    w = _w(p, alpha, beta)
    return w / beta, -w / (1 + w), beta * w / (1 + w) ** 3


def _sym_sqrt(m):
    vals, vecs = np.linalg.eigh((m + m.T) / 2)
    return (vecs * np.sqrt(np.clip(vals, 0, None))) @ vecs.T


def riccati(classes, sigma, eta, gamma, return_m=False):
    """(A, B) of theta(q) = -q'Aq - q'B - C, and M when return_m (the mean inventory then relaxes as dq/dt = -M A q).

    classes: dict of arrays lam (n,), z (n,), v (n, d), alpha (n,), beta (n,), mu (n,).
    """
    lam, z, v = classes["lam"], classes["z"], classes["v"]
    _, a1, a2 = hamiltonian(classes["mu"], classes["alpha"], classes["beta"])
    m = np.einsum("k,ki,kj->ij", 2 * a2 * lam / z, v, v) + np.diag(1 / np.asarray(eta, dtype=float))
    r = _sym_sqrt(m)
    r_inv = np.linalg.inv(r)
    a = r_inv @ _sym_sqrt(r @ (gamma / 2 * sigma) @ r) @ r_inv
    a = (a + a.T) / 2
    vav = np.einsum("ki,ij,kj->k", v, a, v)
    b = -np.linalg.solve(m, np.einsum("k,ki->i", 2 * lam * (a1 + a2 * vav / z), v))
    return (a, b, m) if return_m else (a, b)


def impact_terms(a, m, kappa, beta, theta):
    """Per currency, the transient-impact terms of the stationary policy of arXiv:2601.13421 carried to several
    currencies: b0_i = beta / (beta + omega_i) with omega_i = (M A)_ii the relaxation rate of the mean inventory, and
    keff_i = (1 - theta) kappa_i (1 - b0_i) + theta kappa_i (the permanent share acts as the paper's beta = 0 case)."""
    omega = np.diag(m @ a)
    b0 = beta / (beta + omega) if beta > 0 else np.zeros_like(omega)
    keff = (1 - theta) * np.asarray(kappa) * (1 - b0) + theta * np.asarray(kappa)
    return b0, keff


def inventory_cost(q, v, z, a, b):
    """p_k(q) = (theta(q) - theta(q + v)) / z for the quadratic theta (exact finite difference)."""
    return (2 * v @ (a @ q) + np.einsum("...i,ij,...j->...", v, a, v) + v @ b) / z


def hedge_rate(q, a, b, psi, eta):
    g = -(2 * a @ q + b)
    return np.sign(g) * np.clip(np.abs(g) - psi, 0, None) / (2 * np.asarray(eta, dtype=float))


def hjb_residual(q, classes, sigma, eta, gamma, a, b):
    """The approximate HJB's right-hand side at q (quadratic H, quadratic hedging cost) for theta = -q'Aq - q'B:
    constant in q when (A, B) solve the Riccati system."""
    lam, z, v, mu = classes["lam"], classes["z"], classes["v"], classes["mu"]
    h0, a1, a2 = hamiltonian(mu, classes["alpha"], classes["beta"])
    p = inventory_cost(q, v, z, a, b)
    quotes = np.sum(lam * z * (h0 + a1 * p + 0.5 * a2 * p ** 2))
    g = -(2 * a @ q + b)
    return -0.5 * gamma * q @ sigma @ q + quotes + np.sum(g ** 2 / (4 * np.asarray(eta, dtype=float)))
