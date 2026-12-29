"""F9 (C9 in full): the broker's equilibrium strategy of arXiv:2401.05257 (Bergault and Sanchez-Betancourt, "A mean
field game between informed traders and a broker", v1).

The broker trades in the lit market at rate (per client)
    nu^B = q^a nubar + (h^b - q^a g^b) Qbar + (h^c - q^a g^c) Qbar^B,   q^a = h^a / g^a        (eqs. 3.13-3.15)
where nubar is the informed clients' average trading speed, Qbar their average inventory and Qbar^B the broker's
inventory per client; the six coefficient functions solve the scalar ODEs of p. 14 backward from T with
    g^a_T = h^a_T = g^c_T = h^b_T = 0,  g^b_T = -abar / eta^I,  h^c_T = -(2 a^B - b) / (2 eta^B).
They need only T, k^alpha, b, eta^I, eta^B, abar, phibar, a^B, phi^B (no state), so they are tabulated once by RK4.
"""
import numpy as np
from numba import njit


def _rhs(x, k_alpha, b, eta_i, eta_b, phi_bar, phi_b):
    """F(x) with dx/dt = -F(x), x = (g^a, h^a, g^b, h^b, g^c, h^c) (the paper's '0 = dg + [F] dt')."""
    ga, ha, gb, hb, gc, hc = x
    return np.array([
        -k_alpha * ga + gb * ga + gc * (ha - ga) + (b * ha + 1.0) / (2.0 * eta_i),
        -k_alpha * ha + hb * ga + hc * (ha - ga) + (b * ga + 1.0) / (2.0 * eta_b),
        gb * gb + gc * (hb - gb) + (b * hb - 2.0 * phi_bar) / (2.0 * eta_i),
        hb * gb + hc * (hb - gb) + b * gb / (2.0 * eta_b),
        gb * gc + gc * (hc - gc) + b * hc / (2.0 * eta_i),
        hb * gc + hc * (hc - gc) + (b * gc - 2.0 * phi_b) / (2.0 * eta_b),
    ])


def coefficients(T, k_alpha, b, eta_i, eta_b, a_bar, phi_bar, a_b, phi_b, n_steps=200_000):
    """(t (n_steps + 1,), x (n_steps + 1, 6)): the six coefficient functions on a uniform grid of [0, T], by classical
    RK4 backward from the terminal values."""
    t = np.linspace(0.0, T, n_steps + 1)
    h = T / n_steps
    x = np.zeros((n_steps + 1, 6))
    x[-1] = [0.0, 0.0, -a_bar / eta_i, 0.0, 0.0, -(2.0 * a_b - b) / (2.0 * eta_b)]
    args = (k_alpha, b, eta_i, eta_b, phi_bar, phi_b)
    for i in range(n_steps, 0, -1):                       # dx/dt = -F: backward, x(t - h) = x(t) + h F + ...
        y = x[i]
        k1 = _rhs(y, *args)
        k2 = _rhs(y + h / 2 * k1, *args)
        k3 = _rhs(y + h / 2 * k2, *args)
        k4 = _rhs(y + h * k3, *args)
        x[i - 1] = y + h / 6 * (k1 + 2 * k2 + 2 * k3 + k4)
    return t, x


def rule(x):
    """The coefficients of eq. 3.14 on nubar, Qbar and Qbar^B from the six functions x (..., 6)."""
    ga, ha, gb, hb, gc, hc = np.moveaxis(np.asarray(x), -1, 0)
    qa = ha / ga
    return qa, hb - qa * gb, hc - qa * gc


@njit(cache=True)
def _rhs_batch(x, k_alpha, b, eta_i, eta_b, phi_bar, phi_b, out):
    for c in range(x.shape[0]):
        ga, ha, gb, hb, gc, hc = x[c, 0], x[c, 1], x[c, 2], x[c, 3], x[c, 4], x[c, 5]
        out[c, 0] = -k_alpha[c] * ga + gb * ga + gc * (ha - ga) + (b[c] * ha + 1.0) / (2.0 * eta_i[c])
        out[c, 1] = -k_alpha[c] * ha + hb * ga + hc * (ha - ga) + (b[c] * ga + 1.0) / (2.0 * eta_b[c])
        out[c, 2] = gb * gb + gc * (hb - gb) + (b[c] * hb - 2.0 * phi_bar[c]) / (2.0 * eta_i[c])
        out[c, 3] = hb * gb + hc * (hb - gb) + b[c] * gb / (2.0 * eta_b[c])
        out[c, 4] = gb * gc + gc * (hc - gc) + b[c] * hc / (2.0 * eta_i[c])
        out[c, 5] = hb * gc + hc * (hc - gc) + (b[c] * gc - 2.0 * phi_b[c]) / (2.0 * eta_b[c])


@njit(cache=True)
def coefficients_batch(T, n_steps, store_every, k_alpha, b, eta_i, eta_b, a_bar, phi_bar, a_b, phi_b):
    """`coefficients` for several independent parameter sets (arrays (c,)) at once, compiled, keeping every
    store_every-th node: (n_steps // store_every + 1, c, 6)."""
    c = k_alpha.size
    h = T / n_steps
    x = np.zeros((c, 6))
    for j in range(c):
        x[j, 2] = -a_bar[j] / eta_i[j]
        x[j, 5] = -(2.0 * a_b[j] - b[j]) / (2.0 * eta_b[j])
    out = np.zeros((n_steps // store_every + 1, c, 6))
    out[-1] = x
    k1, k2, k3, k4 = np.empty((c, 6)), np.empty((c, 6)), np.empty((c, 6)), np.empty((c, 6))
    for i in range(n_steps, 0, -1):
        _rhs_batch(x, k_alpha, b, eta_i, eta_b, phi_bar, phi_b, k1)
        _rhs_batch(x + h / 2 * k1, k_alpha, b, eta_i, eta_b, phi_bar, phi_b, k2)
        _rhs_batch(x + h / 2 * k2, k_alpha, b, eta_i, eta_b, phi_bar, phi_b, k3)
        _rhs_batch(x + h * k3, k_alpha, b, eta_i, eta_b, phi_bar, phi_b, k4)
        x = x + h / 6 * (k1 + 2 * k2 + 2 * k3 + k4)
        if (i - 1) % store_every == 0:
            out[(i - 1) // store_every] = x
    return out
