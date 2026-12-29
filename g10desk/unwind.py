"""F7 (C7 in full): unwinding toxic flow with partial information, arXiv:2407.04510 (Section 3), on one asset.

Model (Section 2). Client inflow dZ = theta dt + sigma dW^Z, toxicity dtheta = (a theta + b q) dt + d dW^theta (no
signal: A = 0), price P a martingale (dP = sigma_M dW^M), inventory X = x + Q + Z with Q the desk's cumulative trading
at rate q, fills at P + Y + eps q / 2 with transient impact dY = (-beta Y + lambda q) dt; the desk minimises
    C = E[ int (P + Y + eps q / 2) q dt - X_T P_T + alpha X_T^2 ]                                     (2.12)
observing Z, P, Y and its own trading, not theta.

Filter (Theorem 3.1). With X observed, the error covariance has only its theta entry, which solves (3.12),
dS/dt = 2 a S - S^2 / sigma^2 + d^2, S_0 = 0, and dthetahat = (a thetahat + b q) dt + (S / sigma^2)(dZ - thetahat dt).

Control. Without a signal the problem is linear-quadratic in s = (X, theta, Y, P), so by certainty equivalence the
optimal rate is the full-information feedback applied to the filtered state, q* = g^X X + g^theta thetahat + g^Y Y +
g^P P (the form of eq. 3.23), with g = -(N + 2 M G) / eps, N = (0, 0, 1, 1), G = (1, b, lambda, 0), and M solving
    -dM/dt = M F + F' M - (N + 2 M G)(N + 2 M G)' / (2 eps),  M(T) = [[alpha, 0, 0, -1/2], 0, 0, [-1/2, 0, 0, 0]],
F the drift matrix of s. This gives the paper's gains without the closed forms of its Appendix C; `tests/test_unwind.py`
checks it against the paper's Table 3 cost by Monte Carlo. An optional constant mean m of the toxicity (theta = m +
an Ornstein-Uhlenbeck deviation, for flow that leans one way) enters as a fifth, constant state.
"""
import math

import numpy as np
from numba import njit


@njit(cache=True)
def kalman_nll(y, starts, m, a, d, sig, dt):
    """Negative log-likelihood of increments y over intervals dt (days concatenated, each starting at `starts` from the
    stationary law) under dZ = (m + theta) dt + sigma dW, dtheta = a theta dt + d dW' (the increment's drift taken at
    the interval's start)."""
    phi = math.exp(a * dt)
    qv = d * d * (1 - phi * phi) / (-2 * a)
    p0 = d * d / (-2 * a)
    rv = sig * sig * dt
    total = 0.0
    th, p = 0.0, p0
    j = 0
    for i in range(y.size):
        if j < starts.size and i == starts[j]:
            th, p = 0.0, p0
            j += 1
        mean = (m + th) * dt
        var = p * dt * dt + rv
        total += 0.5 * (math.log(2 * math.pi * var) + (y[i] - mean) ** 2 / var)
        k = p * dt / var
        th = th + k * (y[i] - mean)
        p = p - k * p * dt
        th = phi * th
        p = phi * phi * p + qv
    return total


def riccati(T, n_steps, a, b, beta, lam, eps, alpha, m=0.0):
    """Gains g (n_steps + 1, 5) on a uniform grid of [0, T] for s = (X, theta_dev, Y, P, 1): theta = m + theta_dev, and
    the fifth (constant) state carries the mean m; with m = 0 the fifth gain is 0. Backward in tau = T - t,
    dM/dtau = M F + F' M - k k' / (2 eps), solved by RK4 in integrating-factor (Lawson) form: the linear part is carried
    exactly by its flow exp(F' s) M exp(F s), so a fast-reverting toxicity costs nothing (the inflow fit can reach the
    white-noise limit a -> -inf, where g^X and g^1 do not depend on a and g^theta -> 0). Each grid step runs in
    substeps sized to the quadratic part's stiffness (a large terminal penalty against a small temporary cost makes its
    rate 4 |M G| |G| / eps far exceed 1 / h near T); one substep where h is already stable."""
    G = np.array([1.0, b, lam, 0.0, 0.0])
    N = np.array([0.0, 0.0, 1.0, 1.0, 0.0])
    M = np.zeros((5, 5))
    M[0, 0] = alpha
    M[0, 3] = M[3, 0] = -0.5
    return _riccati_lawson(float(T), int(n_steps), float(a), float(beta), float(m), G, N, M, float(eps))


@njit(cache=True)
def _flow(a, beta, m, s, E):
    """E = exp(F s) for the drift matrix of s: X' = theta_dev + m, theta_dev' = a theta_dev, Y' = -beta Y, P and the
    constant fixed."""
    E[:] = 0.0
    E[0, 0] = 1.0
    E[3, 3] = 1.0
    E[4, 4] = 1.0
    E[0, 1] = s if a == 0.0 else math.expm1(a * s) / a
    E[0, 4] = m * s
    E[1, 1] = math.exp(a * s)
    E[2, 2] = math.exp(-beta * s)


@njit(cache=True)
def _carry(E, M, out):
    """out = E' M E: the linear part's exact flow over E's interval."""
    for i in range(5):
        for j in range(5):
            s = 0.0
            for p in range(5):
                if E[p, i] != 0.0:
                    for q in range(5):
                        s += E[p, i] * M[p, q] * E[q, j]
            out[i, j] = s


@njit(cache=True)
def _quad(M, G, N, eps, out):
    """The quadratic part of dM/dtau: -k k' / (2 eps), k = N + 2 M G."""
    k = np.empty(5)
    for i in range(5):
        s = N[i]
        for j in range(5):
            s += 2.0 * M[i, j] * G[j]
        k[i] = s
    for i in range(5):
        for j in range(5):
            out[i, j] = -k[i] * k[j] / (2.0 * eps)


@njit(cache=True)
def _riccati_lawson(T, n_steps, a, beta, m, G, N, M, eps):
    h = T / n_steps
    gains = np.zeros((n_steps + 1, 5))
    k1, k2, k3, k4 = np.empty((5, 5)), np.empty((5, 5)), np.empty((5, 5)), np.empty((5, 5))
    u, c1, c2 = np.empty((5, 5)), np.empty((5, 5)), np.empty((5, 5))
    e_half, e_full = np.empty((5, 5)), np.empty((5, 5))
    abs_g = np.abs(G).sum()
    hs_last = -1.0
    for i in range(n_steps, -1, -1):
        if i < n_steps:
            mg = 0.0                       # the scale of the self-feedback terms of k k' / 2 eps grows with M G
            for r in range(5):
                s = 0.0
                for c in range(5):
                    s += M[r, c] * G[c]
                mg += abs(s)
            n_sub = max(1, int(np.ceil(h * 4.0 * mg * abs_g / eps / 0.5)))
            hs = h / n_sub
            if hs != hs_last:
                _flow(a, beta, m, hs / 2, e_half)
                _flow(a, beta, m, hs, e_full)
                hs_last = hs
            for _ in range(n_sub):
                _quad(M, G, N, eps, k1)
                u[:] = M + hs / 2 * k1
                _carry(e_half, u, c1)
                _quad(c1, G, N, eps, k2)                                  # at Phi_{h/2}(M + h/2 k1)
                _carry(e_half, M, c1)
                u[:] = c1 + hs / 2 * k2
                _quad(u, G, N, eps, k3)                                   # at Phi_{h/2}(M) + h/2 k2
                _carry(e_full, M, c1)
                _carry(e_half, k3, c2)
                u[:] = c1 + hs * c2
                _quad(u, G, N, eps, k4)                                   # at Phi_h(M) + h Phi_{h/2}(k3)
                u[:] = M + hs / 6 * k1
                _carry(e_full, u, c1)
                u[:] = k2 + k3
                _carry(e_half, u, c2)
                M = c1 + hs / 3 * c2 + hs / 6 * k4
                M = (M + M.T) / 2
        for r in range(5):
            s = N[r]
            for c in range(5):
                s += 2.0 * M[r, c] * G[c]
            gains[i, r] = -s / eps
    return gains


def filter_variance(T, n_steps, a, d, sigma):
    """S(t) of (3.12) with S_0 = 0 on the same grid, RK4 forward."""
    f = lambda s: 2 * a * s - s * s / sigma ** 2 + d * d
    h = T / n_steps
    s = np.zeros(n_steps + 1)
    for i in range(n_steps):
        k1 = f(s[i])
        k2 = f(s[i] + h / 2 * k1)
        k3 = f(s[i] + h / 2 * k2)
        k4 = f(s[i] + h * k3)
        s[i + 1] = s[i] + h / 6 * (k1 + 2 * k2 + 2 * k3 + k4)
    return s


def stationary_filter(a, d, sigma):
    """The stationary error variance and gain: 0 = 2 a S - S^2 / sigma^2 + d^2, in the form free of cancellation at
    a fast-reverting toxicity (a -> -inf: S -> d^2 / (2 |a|))."""
    s = d * d / (np.sqrt(a * a + d * d / sigma ** 2) - a)
    return s, s / sigma ** 2


def simulate_cost(prm, n_paths, n_steps, seed, partial=True):
    """Monte Carlo of the cost functional (2.12) under the optimal feedback, Euler on n_steps of [0, T]."""
    T, a, b, d, sig = prm["T"], prm["a"], prm["b"], prm["d"], prm["sigma"]
    eps, beta, lam, alpha, sig_m = prm["eps"], prm["beta"], prm["lam"], prm["alpha"], prm["sigma_M"]
    g = riccati(T, n_steps, a, b, beta, lam, eps, alpha)
    s_var = filter_variance(T, n_steps, a, d, sig)
    rng = np.random.default_rng(seed)
    h = T / n_steps
    x = np.full(n_paths, prm["x"])
    th = np.full(n_paths, prm["theta0"])
    thh = np.full(n_paths, prm["theta0"])                          # the filter starts at the known theta_0 (S_0 = 0)
    y = np.zeros(n_paths)
    p = np.full(n_paths, prm["p0"])
    cost = np.zeros(n_paths)
    for i in range(n_steps):
        est = thh if partial else th
        q = g[i, 0] * x + g[i, 1] * est + g[i, 2] * y + g[i, 3] * p
        cost += (p + y + eps * q / 2) * q * h
        dwz, dwt, dwm = rng.standard_normal((3, n_paths)) * np.sqrt(h)
        dz = th * h + sig * dwz
        thh = thh + (a * thh + b * q) * h + s_var[i] / sig ** 2 * (dz - thh * h)
        th = th + (a * th + b * q) * h + d * dwt
        x = x + q * h + dz
        y = y + (-beta * y + lam * q) * h
        p = p + sig_m * dwm
    cost += -x * p + alpha * x * x
    return float(cost.mean()), float(cost.std() / np.sqrt(n_paths))
