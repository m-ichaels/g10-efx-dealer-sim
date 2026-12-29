// g10/sim.hpp: the desk simulator's event loop in C++20, ported statement for statement from g10desk/sim.py (numba).
//
// Ported functions (numba name -> here): _w_exp -> w_exp, _mid -> mid, _hedge -> hedge, _fill -> fill, run -> run.
// Source of the port: g10desk/sim.py as of 1 Nov 2026, sha256 4dbc515d1a64bb0f0189d8635478465c1f4ad6257f5e6c4d7c9e8e30e6829ee4
// (the version whose _fill books the markup in the quote currency: q[qi] += s * z * price / m). If sim.py changes,
// change this file in the same way and rerun tests/test_core.py.
//
// Why the results can match the numba loop bit for bit rather than only closely: every arithmetic expression below
// keeps the order of operations of the Python line it comes from (C++ and Python associate and bind unary minus alike),
// every loop runs the same iterations in the same order with the same stopping rule, np.sign / max / abs are written
// out with numba's exact semantics, and there is no fused multiply-add on either side (numba's LLVM only fuses
// operations that carry the fast-math `contract` flag, which njit without fastmath=True does not set; MSVC without
// /arch:AVX2 and /fp:contract has no FMA instruction to use). The build must therefore keep /fp:precise, must not add
// /fp:fast, /arch:AVX2 or /fp:contract, and the reductions below (the aq, c, acc and inv sums) must stay sequential.
// exp, log and log1p are called through <cmath>, i.e. the same UCRT routines numba's compiled code resolves to.
// The one structural liberty: the row counters g % hedge_every, g % snap_every and g // snap_every are kept by counting.
//
// Errors: numba's default error model raises ZeroDivisionError for a float division whose divisor compares equal to
// 0.0 (so also -0.0; NaN does not). div() does the same at every division of the Python code, so on degenerate input
// (z = 0 with skew on, beta_d = 0, step_s = 0, a zero currency value) both loops fail alike instead of one carrying
// inf/NaN on. Where numba would index out of bounds or wrap a negative index, or divide by an integer zero
// (hedge_every, snap_every), validate() refuses the input instead.
//
// Plain loops over raw row-major arrays; no dependency beyond the standard library. The pybind11 binding is
// cpp/src/g10core.cpp.
#pragma once

#include <algorithm>
#include <cmath>
#include <cstddef>
#include <cstdint>
#include <stdexcept>
#include <string>
#include <vector>

namespace g10 {

using i64 = std::int64_t;

struct ZeroDivision : std::runtime_error {      // the binding maps this to Python's ZeroDivisionError
    ZeroDivision() : std::runtime_error("division by zero") {}
};

[[noreturn]] inline void zero_division() { throw ZeroDivision(); }

// a / b with numba's check (numba/cpython/numbers.py: if b == 0: raise ZeroDivisionError); the division is unchanged.
inline double div(double a, double b) {
    if (b == 0.0) zero_division();
    return a / b;
}

// Python's floor division (numba follows Python for ints).
inline i64 floordiv(i64 a, i64 b) {
    i64 q = a / b;
    if ((a % b != 0) && ((a < 0) != (b < 0))) --q;
    return q;
}

// Number of snapshot rows: (n_rows - 1) // snap_every + 1 (0 when n_rows == 0, as in Python).
inline i64 snapshot_count(i64 n_rows, i64 snap_every) { return floordiv(n_rows - 1, snap_every) + 1; }

// np.sign on a float as numba compiles it (numba/cpython/numbers.py real_sign_impl): +1, -1, else the input itself
// (so 0.0, -0.0 and NaN come back unchanged).
inline double np_sign(double x) {
    if (x > 0.0) return 1.0;
    if (x < 0.0) return -1.0;
    return x;
}

// _w_exp: W(exp(y)), the principal Lambert W of e^y, without overflow.
inline double w_exp(double y) {
    if (y > 30.0) {
        double w = y - std::log(y);
        for (int it = 0; it < 50; ++it) {
            const double step = div(w + std::log(w) - y, 1.0 + div(1.0, w));
            w -= step;
            if (std::fabs(step) <= 1e-15 * w) break;
        }
        return w;
    }
    const double x = std::exp(y);
    double w = std::log1p(x);
    for (int it = 0; it < 100; ++it) {
        const double ew = std::exp(w);
        const double f = w * ew - x;
        const double step = div(f, ew * (w + 1.0) - div((w + 2.0) * f, 2.0 * w + 2.0));
        w -= step;
        if (std::fabs(step) <= 1e-15 * (1.0 + std::fabs(w))) break;
    }
    return w;
}

// _mid: the pair's mid at grid row g from the currencies' USD values (index -1 is USD itself, worth 1).
inline double mid(const double* value, i64 d, i64 g, i64 bi, i64 qi) {
    const double vb = bi >= 0 ? value[g * d + bi] : 1.0;
    const double vq = qi >= 0 ? value[g * d + qi] : 1.0;
    return div(vb, vq);
}

// _hedge: trade v (USD m) in currency i against USD at the half-spread psi plus the temporary impact eta v^2 / dt_h.
// acc = {half-spread cost, impact cost, volume}.
inline void hedge(double* q, i64 i, double v, double psi_gi, double eta_i, double dt_h, double* acc) {
    q[i] += v;
    acc[0] += psi_gi * std::fabs(v);
    acc[1] += div(eta_i * v * v, dt_h);
    acc[2] += std::fabs(v);
}

// _fill: the client trades z (USD m of the base at mid) at `price`; returns the spread P&L in bp x USD m.
inline double fill(double* q, const double* value, i64 d, const double* psi, const double* eta, i64 g, i64 bi, i64 qi,
                   i64 s, double z, double price, i64 mode, double dt_h, double* acc) {
    const double sd = static_cast<double>(s);
    const double m = mid(value, d, g, bi, qi);
    if (bi >= 0) q[bi] -= sd * z;
    if (qi >= 0) q[qi] += div(sd * z * price, m);
    if (mode == 2) {
        if (bi >= 0) hedge(q, bi, sd * z, psi[g * d + bi], eta[bi], dt_h, acc);
        // numba: -s * z * price / m with s an int64, so the negation happens in integers before the product
        if (qi >= 0) hedge(q, qi, div(static_cast<double>(-s) * z * price, m), psi[g * d + qi], eta[qi], dt_h, acc);
    }
    return sd * (div(price, m) - 1.0) * 1e4 * z;
}

// Everything run() reads. Arrays are row-major and contiguous; value and psi are (n_rows, d), a is (d, d); the
// per-request arrays have n entries; pair_base and pair_quote have n_pairs entries (-1 marks USD).
struct Inputs {
    const double* value = nullptr;
    const double* psi = nullptr;
    i64 n_rows = 0, d = 0;
    i64 n = 0;
    const i64* row = nullptr;
    const i64* pair = nullptr;
    const i64* side = nullptr;
    const double* z = nullptr;
    const double* u = nullptr;
    const double* alpha_d = nullptr;
    const double* beta_d = nullptr;
    const double* alpha_t = nullptr;
    const double* beta_t = nullptr;
    const double* mu = nullptr;
    const bool* ll = nullptr;
    const double* tol = nullptr;
    const i64* pair_base = nullptr;
    const i64* pair_quote = nullptr;
    i64 n_pairs = 0;
    const double* a = nullptr;
    const double* b = nullptr;
    const double* eta = nullptr;
    bool skew = false;
    i64 mode = 0;
    double limit = 0.0;
    i64 hedge_every = 1, lat = 0, hold = 0;
    double step_s = 0.0;
    i64 snap_every = 1;
};

// Output buffers, allocated by the caller (status/delta/exec_row/pnl: n entries; snap_q: snapshot_count x d;
// snap_pnl: snapshot_count x 4; q: d) and filled completely by run().
struct Outputs {
    std::int8_t* status = nullptr;
    double* delta = nullptr;
    i64* exec_row = nullptr;
    double* pnl = nullptr;
    double* snap_q = nullptr;
    double* snap_pnl = nullptr;
    double* q = nullptr;
    double spread = 0.0, inventory = 0.0, hedge_spread = 0.0, hedge_impact = 0.0, hedge_volume = 0.0;
};

// The numba loop does no checking and would read out of bounds or divide by zero on these; refuse them instead.
inline void validate(const Inputs& in) {
    auto fail = [](const std::string& msg) { throw std::invalid_argument(msg); };
    if (in.n_rows < 0 || in.d < 0 || in.n < 0 || in.n_pairs < 0) fail("negative size");
    if (in.hedge_every < 1) fail("hedge_every must be at least 1");
    if (in.snap_every < 1) fail("snap_every must be at least 1");
    if (in.lat < 0) fail("lat must not be negative");
    for (i64 p = 0; p < in.n_pairs; ++p) {
        if (in.pair_base[p] < -1 || in.pair_base[p] >= in.d) fail("pair_base entries must lie in [-1, d)");
        if (in.pair_quote[p] < -1 || in.pair_quote[p] >= in.d) fail("pair_quote entries must lie in [-1, d)");
    }
    for (i64 k = 0; k < in.n; ++k)
        if (in.pair[k] < 0 || in.pair[k] >= in.n_pairs) fail("pair entries must lie in [0, len(pair_base))");
}

inline void run(const Inputs& in, Outputs& out) {
    validate(in);
    const i64 n_rows = in.n_rows, d = in.d, n = in.n;
    const double* value = in.value;
    const double* psi = in.psi;
    const double* a = in.a;
    const double* b = in.b;
    const double* eta = in.eta;
    const i64 mode = in.mode;
    const std::size_t un = static_cast<std::size_t>(n), ud = static_cast<std::size_t>(d);

    double* q = out.q;
    std::fill_n(q, d, 0.0);
    std::int8_t* status = out.status;                 // 0 not hit, 1 filled, 2 rejected at last look
    std::fill_n(status, n, std::int8_t{0});
    double* delta = out.delta;
    std::fill_n(delta, n, 0.0);
    std::vector<double> price(un, 0.0);
    std::vector<double> ref(un, 0.0);
    i64* exec_row = out.exec_row;
    std::fill_n(exec_row, n, i64{-1});
    double* pnl = out.pnl;                            // spread P&L of fills; for rejects, what the fill would have made
    std::fill_n(pnl, n, 0.0);
    std::vector<i64> pend(un, 0);
    i64 head = 0, tail = 0;
    double acc[3] = {0.0, 0.0, 0.0};                  // hedge half-spread cost, hedge impact cost, hedge volume
    double spread = 0.0, inv = 0.0;
    const i64 n_snap = snapshot_count(n_rows, in.snap_every);
    double* snap_q = out.snap_q;
    double* snap_pnl = out.snap_pnl;
    std::fill_n(snap_q, n_snap * d, 0.0);
    std::fill_n(snap_pnl, n_snap * 4, 0.0);
    const double dt_h = static_cast<double>(in.hedge_every) * in.step_s;
    std::vector<double> vh(ud, 0.0);
    i64 ev = 0;
    // numba: g % hedge_every, g % snap_every and g // snap_every. Integer-only bookkeeping, kept here by counting
    // instead of dividing (64-bit integer division costs MSVC ~10% of the run); the floating-point work is untouched.
    i64 hedge_phase = 0, snap_phase = 0, snap_index = 0;

    for (i64 g = 0; g < n_rows; ++g) {
        if (g > 0) {
            for (i64 i = 0; i < d; ++i) {
                const double ratio = div(value[g * d + i], value[(g - 1) * d + i]);
                inv += q[i] * (ratio - 1.0) * 1e4;
                q[i] *= ratio;
            }
        }
        while (head < tail && exec_row[pend[head]] <= g) {
            const i64 k = pend[head];
            ++head;
            const i64 bi = in.pair_base[in.pair[k]], qi = in.pair_quote[in.pair[k]];
            const double m = mid(value, d, g, bi, qi);
            if (std::fabs(div(m, ref[k]) - 1.0) * 1e4 > in.tol[k]) {
                status[k] = 2;
                pnl[k] = static_cast<double>(in.side[k]) * (div(price[k], m) - 1.0) * 1e4 * in.z[k];
            } else {
                status[k] = 1;
                pnl[k] = fill(q, value, d, psi, eta, g, bi, qi, in.side[k], in.z[k], price[k], mode, dt_h, acc);
                spread += pnl[k];
            }
        }
        while (ev < n && in.row[ev] == g) {
            const i64 k = ev;
            ++ev;
            const i64 bi = in.pair_base[in.pair[k]], qi = in.pair_quote[in.pair[k]];
            const i64 s = in.side[k];
            const double sd = static_cast<double>(s);
            const double zz = in.z[k];
            double p = 0.0;
            if (in.skew) {
                double vaq = 0.0, vav = 0.0, vb = 0.0;
                if (bi >= 0) {
                    double aq = 0.0;
                    for (i64 j = 0; j < d; ++j) aq += a[bi * d + j] * q[j];
                    vaq -= sd * zz * aq;
                    vb -= sd * zz * b[bi];
                    vav += zz * zz * a[bi * d + bi];
                }
                if (qi >= 0) {
                    double aq = 0.0;
                    for (i64 j = 0; j < d; ++j) aq += a[qi * d + j] * q[j];
                    vaq += sd * zz * aq;
                    vb += sd * zz * b[qi];
                    vav += zz * zz * a[qi * d + qi];
                }
                if (bi >= 0 && qi >= 0) vav -= 2.0 * zz * zz * a[bi * d + qi];
                p = div(2.0 * vaq + vav + vb, zz);
            }
            const double x = p + in.mu[k];
            const double dl = x + div(1.0 + w_exp(-(1.0 + in.alpha_d[k] + in.beta_d[k] * x)), in.beta_d[k]);
            // max(g - lat, 0) with numba's max: the second argument wins only if it is strictly greater
            const i64 g_lat = g - in.lat;
            const double r = mid(value, d, (0 > g_lat) ? 0 : g_lat, bi, qi);
            price[k] = r * (1.0 + sd * dl * 1e-4);
            ref[k] = r;
            delta[k] = dl;
            const double d_eff = sd * (div(price[k], mid(value, d, g, bi, qi)) - 1.0) * 1e4;
            if (in.u[k] < div(1.0, 1.0 + std::exp(in.alpha_t[k] + in.beta_t[k] * d_eff))) {
                if (in.ll[k]) {
                    exec_row[k] = g + in.hold;
                    pend[tail] = k;
                    ++tail;
                } else {
                    exec_row[k] = g;
                    status[k] = 1;
                    pnl[k] = fill(q, value, d, psi, eta, g, bi, qi, s, zz, price[k], mode, dt_h, acc);
                    spread += pnl[k];
                }
            }
        }
        if (hedge_phase == 0) {                           // g % hedge_every == 0
            if (mode == 0) {
                // the hedge v maximises theta(q + v) - sum psi |v| - sum eta v^2 / dt (coordinate descent, convex): the
                // discrete-time form of xi* that tends to xi* dt as dt -> 0 and cannot overshoot
                for (i64 i = 0; i < d; ++i) vh[i] = 0.0;
                for (int sweep = 0; sweep < 50; ++sweep) {
                    double change = 0.0;
                    for (i64 i = 0; i < d; ++i) {
                        double c = 0.5 * b[i] - a[i * d + i] * vh[i];
                        for (i64 j = 0; j < d; ++j) c += a[i * d + j] * (q[j] + vh[j]);
                        const double x = std::fabs(c) - 0.5 * psi[g * d + i];
                        const double nw = x > 0.0 ? div(-np_sign(c) * x, a[i * d + i] + div(eta[i], dt_h)) : 0.0;
                        const double moved = std::fabs(nw - vh[i]);
                        if (moved > change) change = moved;      // max(change, moved): the second wins only if greater
                        vh[i] = nw;
                    }
                    if (change < 1e-10) break;
                }
                for (i64 i = 0; i < d; ++i)
                    if (vh[i] != 0.0) hedge(q, i, vh[i], psi[g * d + i], eta[i], dt_h, acc);
            } else if (mode == 1) {
                for (i64 i = 0; i < d; ++i)
                    if (std::fabs(q[i]) > in.limit) hedge(q, i, -q[i], psi[g * d + i], eta[i], dt_h, acc);
            }
        }
        if (snap_phase == 0) {                            // g % snap_every == 0
            const i64 j = snap_index;                     // g // snap_every
            for (i64 i = 0; i < d; ++i) snap_q[j * d + i] = q[i];
            snap_pnl[j * 4 + 0] = spread;
            snap_pnl[j * 4 + 1] = inv;
            snap_pnl[j * 4 + 2] = -acc[0];
            snap_pnl[j * 4 + 3] = -acc[1];
        }
        if (++hedge_phase == in.hedge_every) hedge_phase = 0;
        if (++snap_phase == in.snap_every) {
            snap_phase = 0;
            ++snap_index;
        }
    }
    out.spread = spread;
    out.inventory = inv;
    out.hedge_spread = acc[0];
    out.hedge_impact = acc[1];
    out.hedge_volume = acc[2];
}

}  // namespace g10
