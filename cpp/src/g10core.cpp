// g10core: pybind11 binding for g10/sim.hpp and g10/sim2.hpp, the compiled twins of g10desk.sim.run and
// g10desk.sim2.run2 (numba).
//
// run() takes the same 27 arguments in the same order as the numba run() and returns the same 12 items:
//   status (int8), delta, exec_row (int64), pnl, snap_q, snap_pnl, spread, inventory, hedge_spread, hedge_impact,
//   hedge_volume, q_end.
// run2() takes the same 126 arguments in the same order and under the same names as the numba run2() and returns its 14
// items: those twelve, then disp_end (the final price displacement, (d,)) and book_cost (the book-walking cost).
// Array arguments are taken as C-contiguous arrays of the dtype below and converted (copied) if they are not already;
// `ll` is a bool array, `skew`, `learn`, `ext_gate`, `hk_on`, `sig_on`, `nv_on`, `ll_opt`, `br_on`, `rl_on`, `rl_log`,
// `ref_on`, `lq_on` and `ro_on` are bools, `vr_on` and `ab_rows` are integers (vr_on 0, 1 or 2). Six arguments are OUTPUTS
// that run2
// fills in place, as the numba loop fills the caller's arrays, and are therefore never converted: rl_gaps, rl_sc,
// rl_act, rl_cum, rl_dec (with rl_on and rl_log: n rows of (C, L), N_SCALAR, 2, 2 and one bool each) and rl_end (with
// rl_on: 2); each must be the caller's own writeable, C-contiguous ndarray of exactly that dtype and shape, otherwise
// ValueError. While rl_on is off they are not looked at. w_exp(y) is also exposed, so the Lambert-W helper can be
// compared with sim._w_exp directly, and so are the helpers of the last-look optimum and the table lookup (best_quote,
// best_eps, increment, interp_r, tab: lastlook_hjb's and sim2._tab's, same names without the underscore) and of the
// Hawkes-structured network (nb_mean: hsn.nb_mean returning its output; rl_act: sim2._rl_act returning gaps, sc and
// out), with the network's constants in the dict rl_constants.
// Errors: a float division by zero raises ZeroDivisionError as in the numba loop; inputs on which the numba loop would
// read out of bounds (shape mismatches, pair, tier or client indices out of range, lat < 0, a table of fewer than two
// inventory nodes, nv_nx beyond the tables, br_on without a table row, an rl_par of the wrong length, an output array
// that is not the caller's own float64/bool, C-contiguous, writeable ndarray of the right shape) or divide by an
// integer zero (hedge_every, snap_every < 1) raise ValueError,
// as does a vr_on outside 0, 1 and 2 (numba would take any nonzero value as on and only 2 as state feedback), a
// rep_rho outside [0, 1] under ll_opt with the fair protocol (the reputation score would leave the table), and a NaN
// inventory or impact state in a table lookup.
#include <pybind11/numpy.h>
#include <pybind11/pybind11.h>

#include <cstdint>
#include <exception>
#include <stdexcept>
#include <vector>

#include "g10/sim.hpp"
#include "g10/sim2.hpp"

namespace py = pybind11;
using i64 = std::int64_t;
template <class T>
using Arr = py::array_t<T, py::array::c_style | py::array::forcecast>;

namespace {

void need(bool ok, const char* msg) {
    if (!ok) throw std::invalid_argument(msg);
}

// An output array that run2 writes in place: the caller's own ndarray (not a converted copy), of dtype T, C-contiguous,
// writeable and of exactly the given shape. Returns its data pointer.
template <class T>
T* out_array(const py::object& obj, std::initializer_list<py::ssize_t> shape, const char* msg) {
    need(py::isinstance<py::array>(obj), msg);
    const py::array a = py::reinterpret_borrow<py::array>(obj);
    need(py::isinstance<py::array_t<T>>(a) && (a.flags() & py::array::c_style) != 0 && a.writeable() &&
             a.ndim() == static_cast<py::ssize_t>(shape.size()),
         msg);
    py::ssize_t dim = 0;
    for (const py::ssize_t extent : shape) need(a.shape(dim++) == extent, msg);
    return static_cast<T*>(const_cast<void*>(a.data()));
}

py::tuple run(const Arr<double>& value, const Arr<double>& psi, const Arr<i64>& row, const Arr<i64>& pair,
              const Arr<i64>& side, const Arr<double>& z, const Arr<double>& u, const Arr<double>& alpha_d,
              const Arr<double>& beta_d, const Arr<double>& alpha_t, const Arr<double>& beta_t, const Arr<double>& mu,
              const Arr<bool>& ll, const Arr<double>& tol, const Arr<i64>& pair_base, const Arr<i64>& pair_quote,
              const Arr<double>& a, const Arr<double>& b, const Arr<double>& eta, bool skew, i64 mode, double limit,
              i64 hedge_every, i64 lat, i64 hold, double step_s, i64 snap_every) {
    need(value.ndim() == 2, "value must be a 2-d array (rows, currencies)");
    const i64 n_rows = value.shape(0), d = value.shape(1);
    need(psi.ndim() == 2 && psi.shape(0) == n_rows && psi.shape(1) == d, "psi must have the shape of value");
    const i64 n = row.size();
    for (const i64 size : {pair.size(), side.size(), z.size(), u.size(), alpha_d.size(), beta_d.size(), alpha_t.size(),
                           beta_t.size(), mu.size(), ll.size(), tol.size()})
        need(size == n,
             "row, pair, side, z, u, alpha_d, beta_d, alpha_t, beta_t, mu, ll and tol must have one entry per request");
    need(row.ndim() == 1 && pair.ndim() == 1 && side.ndim() == 1 && z.ndim() == 1 && u.ndim() == 1 &&
             alpha_d.ndim() == 1 && beta_d.ndim() == 1 && alpha_t.ndim() == 1 && beta_t.ndim() == 1 && mu.ndim() == 1 &&
             ll.ndim() == 1 && tol.ndim() == 1,
         "the per-request arguments must be 1-d");
    need(pair_base.ndim() == 1 && pair_quote.ndim() == 1 && pair_base.size() == pair_quote.size(),
         "pair_base and pair_quote must be 1-d arrays of one length");
    need(a.ndim() == 2 && a.shape(0) == d && a.shape(1) == d, "a must be (d, d)");
    need(b.ndim() == 1 && b.size() == d, "b must have d entries");
    need(eta.ndim() == 1 && eta.size() == d, "eta must have d entries");

    g10::Inputs in{.value = value.data(),
                   .psi = psi.data(),
                   .n_rows = n_rows,
                   .d = d,
                   .n = n,
                   .row = row.data(),
                   .pair = pair.data(),
                   .side = side.data(),
                   .z = z.data(),
                   .u = u.data(),
                   .alpha_d = alpha_d.data(),
                   .beta_d = beta_d.data(),
                   .alpha_t = alpha_t.data(),
                   .beta_t = beta_t.data(),
                   .mu = mu.data(),
                   .ll = ll.data(),
                   .tol = tol.data(),
                   .pair_base = pair_base.data(),
                   .pair_quote = pair_quote.data(),
                   .n_pairs = pair_base.size(),
                   .a = a.data(),
                   .b = b.data(),
                   .eta = eta.data(),
                   .skew = skew,
                   .mode = mode,
                   .limit = limit,
                   .hedge_every = hedge_every,
                   .lat = lat,
                   .hold = hold,
                   .step_s = step_s,
                   .snap_every = snap_every};
    need(hedge_every >= 1 && snap_every >= 1, "hedge_every and snap_every must be at least 1");   // before sizing snap_*
    const i64 n_snap = g10::snapshot_count(n_rows, snap_every);

    py::array_t<std::int8_t> status(n);
    py::array_t<double> delta(n);
    py::array_t<i64> exec_row(n);
    py::array_t<double> pnl(n);
    py::array_t<double> snap_q(std::vector<py::ssize_t>{n_snap, d});
    py::array_t<double> snap_pnl(std::vector<py::ssize_t>{n_snap, 4});
    py::array_t<double> q_end(d);
    g10::Outputs out{.status = status.mutable_data(),
                     .delta = delta.mutable_data(),
                     .exec_row = exec_row.mutable_data(),
                     .pnl = pnl.mutable_data(),
                     .snap_q = snap_q.mutable_data(),
                     .snap_pnl = snap_pnl.mutable_data(),
                     .q = q_end.mutable_data()};
    {
        py::gil_scoped_release no_gil;       // pure C++ on raw pointers from here to the closing brace
        g10::run(in, out);
    }
    return py::make_tuple(status, delta, exec_row, pnl, snap_q, snap_pnl, out.spread, out.inventory, out.hedge_spread,
                          out.hedge_impact, out.hedge_volume, q_end);
}

// run2: g10desk.sim2.run2, 126 arguments in the numba order: sim.run's, with u_rep and tier after u; then the impact,
// last-look, reputation, schedule and transient-impact arguments; the client-learning ones; the Hawkes-memory ones;
// the win-ratio and hit-ratio ones; the own-flow signal ones (M9b); the reader and flat-ladder ones (M9); the
// Volterra-Riccati ones (M8 in full): vr_on and the responses vr_w, vr_v, vr_w2, vr_v2; the schedule of A and B through
// the day (F1): ab_rows, ab_a, ab_b; the per-currency value and speed tables (F6): nv_on, nv_v, nv_u, nv_q0, nv_dq, nv_x0,
// nv_dx, nv_nx; the last-look joint optimum (F5): ll_opt, ll_w, ll_m, ll_nu; the filtered-flow hedging (F9, F7): br_on,
// br_cs, br_cq, br_c0, br_gain, br_decay, br_drift, br_w; the Hawkes-structured network (F11): rl_on, rl_par, rl_eps,
// rl_sigma, rl_pscale, rl_log and the six arrays it fills, rl_gaps, rl_sc, rl_act, rl_cum, rl_dec, rl_end; the
// micro-price: ref_on, ref_shift; the multi-currency impact-aware rule: lq_on, lq_qx, lq_h, lq_cq, lq_cx, lq_c0; the risk
// layer: ro_on, ro_keep, ro_var, ro_vcap, ro_dd, ro_dmult, ro_ev, ro_cap, ro_ba.
py::tuple run2(const Arr<double>& value, const Arr<double>& psi, const Arr<i64>& row, const Arr<i64>& pair,
               const Arr<i64>& side, const Arr<double>& z, const Arr<double>& u, const Arr<double>& u_rep,
               const Arr<i64>& tier, const Arr<double>& alpha_d, const Arr<double>& beta_d, const Arr<double>& alpha_t,
               const Arr<double>& beta_t, const Arr<double>& mu, const Arr<bool>& ll, const Arr<double>& tol,
               const Arr<i64>& pair_base, const Arr<i64>& pair_quote, const Arr<double>& a, const Arr<double>& b,
               const Arr<double>& eta, bool skew, i64 mode, double limit, i64 hedge_every, i64 lat, i64 hold,
               double step_s, i64 snap_every, const Arr<double>& kappa, double rho_t, double theta_p, i64 ll_mode,
               double rep_rho, double rep_g, i64 n_tiers, const Arr<double>& sched, const Arr<double>& b0,
               const Arr<double>& keff, const Arr<i64>& client, const Arr<double>& k_prior, double w0,
               const Arr<double>& pair_vol, i64 as_rows, double as_sqrt, bool learn, bool ext_gate, bool hk_on,
               const Arr<double>& hk_decay, const Arr<double>& hk_branch, const Arr<double>& hk_mu0,
               const Arr<double>& hk_weight, const Arr<double>& a_grid, const Arr<double>& b_grid,
               const Arr<double>& x_grid, const Arr<double>& wr_alpha, const Arr<double>& wr_gmin,
               const Arr<double>& wr_ups, const Arr<double>& wr_r0, const Arr<double>& wr_init,
               const Arr<double>& hr_kappa, const Arr<double>& hr_target, bool sig_on, double sig_h,
               const Arr<double>& sig_k, const Arr<double>& u_flip, const Arr<double>& rd_rho, double rd_sref,
               const Arr<bool>& flat, i64 vr_on, const Arr<double>& vr_w, const Arr<double>& vr_v,
               const Arr<double>& vr_w2, const Arr<double>& vr_v2, i64 ab_rows, const Arr<double>& ab_a,
               const Arr<double>& ab_b, bool nv_on, const Arr<double>& nv_v, const Arr<double>& nv_u, double nv_q0,
               double nv_dq, const Arr<double>& nv_x0, const Arr<double>& nv_dx, const Arr<i64>& nv_nx, bool ll_opt,
               const Arr<double>& ll_w, const Arr<double>& ll_m, const Arr<double>& ll_nu, bool br_on,
               const Arr<double>& br_cs, const Arr<double>& br_cq, const Arr<double>& br_c0,
               const Arr<double>& br_gain, const Arr<double>& br_decay, const Arr<double>& br_drift,
               const Arr<double>& br_w, bool rl_on, const Arr<double>& rl_par, const Arr<double>& rl_eps,
               const Arr<double>& rl_sigma, const Arr<double>& rl_pscale, bool rl_log, const py::object& rl_gaps,
               const py::object& rl_sc, const py::object& rl_act, const py::object& rl_cum, const py::object& rl_dec,
               const py::object& rl_end, bool ref_on, const Arr<double>& ref_shift, bool lq_on,
               const Arr<double>& lq_qx, const Arr<double>& lq_h, const Arr<double>& lq_cq, const Arr<double>& lq_cx,
               const Arr<double>& lq_c0, bool ro_on, double ro_keep, const Arr<double>& ro_var, double ro_vcap,
               double ro_dd, double ro_dmult, const Arr<double>& ro_ev, const Arr<double>& ro_cap,
               const Arr<double>& ro_ba) {
    need(value.ndim() == 2, "value must be a 2-d array (rows, currencies)");
    const i64 n_rows = value.shape(0), d = value.shape(1);
    need(psi.ndim() == 2 && psi.shape(0) == n_rows && psi.shape(1) == d, "psi must have the shape of value");
    const i64 n = row.size();
    for (const i64 size : {pair.size(), side.size(), z.size(), u.size(), u_rep.size(), tier.size(), alpha_d.size(),
                           beta_d.size(), alpha_t.size(), beta_t.size(), mu.size(), ll.size(), tol.size(), client.size()})
        need(size == n,
             "row, pair, side, z, u, u_rep, tier, alpha_d, beta_d, alpha_t, beta_t, mu, ll, tol and client must have one "
             "entry per request");
    need(row.ndim() == 1 && pair.ndim() == 1 && side.ndim() == 1 && z.ndim() == 1 && u.ndim() == 1 &&
             u_rep.ndim() == 1 && tier.ndim() == 1 && alpha_d.ndim() == 1 && beta_d.ndim() == 1 && alpha_t.ndim() == 1 &&
             beta_t.ndim() == 1 && mu.ndim() == 1 && ll.ndim() == 1 && tol.ndim() == 1 && client.ndim() == 1,
         "the per-request arguments must be 1-d");
    need(pair_base.ndim() == 1 && pair_quote.ndim() == 1 && pair_base.size() == pair_quote.size(),
         "pair_base and pair_quote must be 1-d arrays of one length");
    need(a.ndim() == 2 && a.shape(0) == d && a.shape(1) == d, "a must be (d, d)");
    need(b.ndim() == 1 && b.size() == d, "b must have d entries");
    need(eta.ndim() == 1 && eta.size() == d, "eta must have d entries");
    need(kappa.ndim() == 1 && kappa.size() == d, "kappa must have d entries");
    need(b0.ndim() == 1 && b0.size() == d, "b0 must have d entries");
    need(keff.ndim() == 1 && keff.size() == d, "keff must have d entries");
    need(sched.ndim() == 2, "sched must be a 2-d array (hedge times, currencies)");
    need(k_prior.ndim() == 1 && pair_vol.ndim() == 1, "k_prior and pair_vol must be 1-d");
    need(n_tiers >= 0, "n_tiers must not be negative");
    for (const Arr<double>* per_tier : {&wr_alpha, &wr_gmin, &wr_ups, &wr_r0, &wr_init, &hr_kappa, &hr_target})
        need(per_tier->ndim() == 1 && per_tier->size() == n_tiers,
             "wr_alpha, wr_gmin, wr_ups, wr_r0, wr_init, hr_kappa and hr_target must have n_tiers entries");
    if (sig_on)                                           // sig_k is only read with sig_on
        need(sig_k.ndim() == 2 && sig_k.shape(0) == d && sig_k.shape(1) == d, "sig_k must be (d, d)");
    need(rd_rho.ndim() == 1 && rd_rho.size() == n_tiers && flat.ndim() == 1 && flat.size() == n_tiers,
         "rd_rho and flat must have n_tiers entries");
    bool any_reader = false;
    for (i64 t = 0; t < n_tiers; ++t)
        if (rd_rho.data()[t] > 0.0) any_reader = true;
    if (any_reader)                                       // u_flip is only read when a tier reads
        need(u_flip.ndim() == 1 && u_flip.size() == n, "u_flip must have one entry per request");
    if (hk_on) {                                          // the Hawkes-memory arguments are only read with hk_on
        for (const Arr<double>* per_tier : {&hk_decay, &hk_branch, &hk_mu0, &hk_weight})
            need(per_tier->ndim() == 1 && per_tier->size() == n_tiers,
                 "hk_decay, hk_branch, hk_mu0 and hk_weight must have n_tiers entries");
        need(x_grid.ndim() == 1, "x_grid must be 1-d");
        need(a_grid.ndim() == 3 && a_grid.shape(0) == x_grid.size() && a_grid.shape(1) == d && a_grid.shape(2) == d,
             "a_grid must be (len(x_grid), d, d)");
        need(b_grid.ndim() == 2 && b_grid.shape(0) == x_grid.size() && b_grid.shape(1) == d,
             "b_grid must be (len(x_grid), d)");
    }
    need(vr_on >= 0 && vr_on <= 2, "vr_on must be 0 (off), 1 (forecast before the request) or 2 (state feedback)");
    if (vr_on != 0) {                                     // the Volterra-Riccati responses are only read with vr_on
        need(vr_w.ndim() == 3 && vr_w.shape(0) == n_tiers && vr_w.shape(1) == d && vr_w.shape(2) == d,
             "vr_w must be (n_tiers, d, d)");
        need(vr_v.ndim() == 2 && vr_v.shape(0) == n_tiers && vr_v.shape(1) == d, "vr_v must be (n_tiers, d)");
        need(vr_w2.ndim() == 4 && vr_w2.shape(0) == n_tiers && vr_w2.shape(1) == n_tiers && vr_w2.shape(2) == d &&
                 vr_w2.shape(3) == d,
             "vr_w2 must be (n_tiers, n_tiers, d, d)");
        need(vr_v2.ndim() == 3 && vr_v2.shape(0) == n_tiers && vr_v2.shape(1) == n_tiers && vr_v2.shape(2) == d,
             "vr_v2 must be (n_tiers, n_tiers, d)");
    }
    if (ab_rows > 0) {                                    // the schedule of A and B is only read with ab_rows > 0
        need(ab_a.ndim() == 3 && ab_a.shape(0) >= 1 && ab_a.shape(1) == d && ab_a.shape(2) == d,
             "ab_a must be (n_slots, d, d) with at least one slot");
        need(ab_b.ndim() == 2 && ab_b.shape(0) == ab_a.shape(0) && ab_b.shape(1) == d, "ab_b must be (n_slots, d)");
    }
    if (nv_on) {                                          // the value tables are only read with nv_on
        need(nv_x0.ndim() == 1 && nv_x0.size() == d && nv_dx.ndim() == 1 && nv_dx.size() == d && nv_nx.ndim() == 1 &&
                 nv_nx.size() == d,
             "nv_x0, nv_dx and nv_nx must have d entries");
        need(nv_v.ndim() == 3 && nv_v.shape(0) == d && nv_u.ndim() == 3 && nv_u.shape(0) == d,
             "nv_v and nv_u must be (d, nq, nx)");
        // at least two inventory nodes, and nx at least max(nv_nx): checked in g10::validate2
    }
    if (ll_opt) {                                         // the reputation values and latency marks are only read with ll_opt
        need(ll_w.ndim() == 2 && ll_w.shape(0) == n_tiers, "ll_w must be (n_tiers, n_r)");
        need(ll_m.ndim() == 1 && ll_m.size() == n && ll_nu.ndim() == 1 && ll_nu.size() == n,
             "ll_m and ll_nu must have one entry per request");
    }
    if (br_on) {                                          // the hedge tables and the filter are only read with br_on
        need(br_cs.ndim() == 2 && br_cs.shape(0) >= 1 && br_cs.shape(1) == d && br_cq.ndim() == 2 &&
                 br_cq.shape(0) == br_cs.shape(0) && br_cq.shape(1) == d && br_c0.ndim() == 2 &&
                 br_c0.shape(0) == br_cs.shape(0) && br_c0.shape(1) == d,
             "br_cs, br_cq and br_c0 must be (n_hedges, d) of one length, with at least one row");
        need(br_gain.ndim() == 1 && br_gain.size() == d && br_decay.ndim() == 1 && br_decay.size() == d &&
                 br_drift.ndim() == 1 && br_drift.size() == d,
             "br_gain, br_decay and br_drift must have d entries");
        need(br_w.ndim() == 1 && br_w.size() == n_tiers, "br_w must have n_tiers entries");
    }
    double* rl_gaps_p = nullptr;                          // the network's outputs, written in place into the caller's arrays
    double* rl_sc_p = nullptr;
    double* rl_act_p = nullptr;
    double* rl_cum_p = nullptr;
    bool* rl_dec_p = nullptr;
    double* rl_end_p = nullptr;
    if (rl_on) {                                          // the network's arguments are only read with rl_on
        need(rl_par.ndim() == 1 && rl_par.size() == g10::RL_N_PARAMS, "rl_par must have hsn.n_params() entries");
        need(rl_eps.ndim() == 2 && rl_eps.shape(0) == n && rl_eps.shape(1) == 2, "rl_eps must be (n, 2)");
        need(rl_sigma.ndim() == 2 && rl_sigma.shape(0) == d && rl_sigma.shape(1) == d, "rl_sigma must be (d, d)");
        need(rl_pscale.ndim() == 1 && rl_pscale.size() == n, "rl_pscale must have one entry per request");
        rl_end_p = out_array<double>(rl_end, {2}, "rl_end must be the caller's float64 ndarray of 2 entries, writeable");
        if (rl_log) {
            const char* why = "the rl_ log arrays must be the caller's own writeable, C-contiguous ndarrays: rl_gaps float64 "
                              "(n, C, L), rl_sc float64 (n, N_SCALAR), rl_act and rl_cum float64 (n, 2), rl_dec bool (n,)";
            rl_gaps_p = out_array<double>(rl_gaps, {n, g10::RL_C, g10::RL_L}, why);
            rl_sc_p = out_array<double>(rl_sc, {n, g10::RL_N_SCALAR}, why);
            rl_act_p = out_array<double>(rl_act, {n, 2}, why);
            rl_cum_p = out_array<double>(rl_cum, {n, 2}, why);
            rl_dec_p = out_array<bool>(rl_dec, {n}, why);
        }
    }
    if (ref_on) need(ref_shift.ndim() == 1 && ref_shift.size() == n, "ref_shift must have one entry per request");
    if (lq_on) {                                          // the impact-aware rule's coefficients are only read with lq_on
        for (const Arr<double>* square : {&lq_qx, &lq_h, &lq_cq, &lq_cx})
            need(square->ndim() == 2 && square->shape(0) == d && square->shape(1) == d,
                 "lq_qx, lq_h, lq_cq and lq_cx must be (d, d)");
        need(lq_c0.ndim() == 1 && lq_c0.size() == d, "lq_c0 must have d entries");
    }
    if (ro_on) {                                          // the risk layer's arrays are only read with ro_on
        need(ro_var.ndim() == 1 && ro_var.size() == d && ro_cap.ndim() == 1 && ro_cap.size() == d && ro_ba.ndim() == 1 &&
                 ro_ba.size() == d,
             "ro_var, ro_cap and ro_ba must have d entries");
        need(ro_ev.ndim() == 1 && ro_ev.size() == n_rows, "ro_ev must have one entry per row");
    }

    g10::Inputs2 in{.value = value.data(),
                    .psi = psi.data(),
                    .n_rows = n_rows,
                    .d = d,
                    .n = n,
                    .row = row.data(),
                    .pair = pair.data(),
                    .side = side.data(),
                    .z = z.data(),
                    .u = u.data(),
                    .u_rep = u_rep.data(),
                    .tier = tier.data(),
                    .alpha_d = alpha_d.data(),
                    .beta_d = beta_d.data(),
                    .alpha_t = alpha_t.data(),
                    .beta_t = beta_t.data(),
                    .mu = mu.data(),
                    .ll = ll.data(),
                    .tol = tol.data(),
                    .pair_base = pair_base.data(),
                    .pair_quote = pair_quote.data(),
                    .n_pairs = pair_base.size(),
                    .a = a.data(),
                    .b = b.data(),
                    .eta = eta.data(),
                    .skew = skew,
                    .mode = mode,
                    .limit = limit,
                    .hedge_every = hedge_every,
                    .lat = lat,
                    .hold = hold,
                    .step_s = step_s,
                    .snap_every = snap_every,
                    .kappa = kappa.data(),
                    .rho_t = rho_t,
                    .theta_p = theta_p,
                    .ll_mode = ll_mode,
                    .rep_rho = rep_rho,
                    .rep_g = rep_g,
                    .n_tiers = n_tiers,
                    .sched = sched.data(),
                    .sched_rows = sched.shape(0),
                    .sched_cols = sched.shape(1),
                    .b0 = b0.data(),
                    .keff = keff.data(),
                    .client = client.data(),
                    .k_prior = k_prior.data(),
                    .n_clients = k_prior.size(),
                    .w0 = w0,
                    .pair_vol = pair_vol.data(),
                    .n_pair_vol = pair_vol.size(),
                    .as_rows = as_rows,
                    .as_sqrt = as_sqrt,
                    .learn = learn,
                    .ext_gate = ext_gate,
                    .hk_on = hk_on,
                    .hk_decay = hk_decay.data(),
                    .hk_branch = hk_branch.data(),
                    .hk_mu0 = hk_mu0.data(),
                    .hk_weight = hk_weight.data(),
                    .a_grid = a_grid.data(),
                    .b_grid = b_grid.data(),
                    .x_grid = x_grid.data(),
                    .n_grid = x_grid.size(),
                    .wr_alpha = wr_alpha.data(),
                    .wr_gmin = wr_gmin.data(),
                    .wr_ups = wr_ups.data(),
                    .wr_r0 = wr_r0.data(),
                    .wr_init = wr_init.data(),
                    .hr_kappa = hr_kappa.data(),
                    .hr_target = hr_target.data(),
                    .sig_on = sig_on,
                    .sig_h = sig_h,
                    .sig_k = sig_k.data(),
                    .u_flip = u_flip.data(),
                    .rd_rho = rd_rho.data(),
                    .rd_sref = rd_sref,
                    .flat = flat.data(),
                    .vr_on = vr_on,
                    .vr_w = vr_w.data(),
                    .vr_v = vr_v.data(),
                    .vr_w2 = vr_w2.data(),
                    .vr_v2 = vr_v2.data(),
                    .ab_rows = ab_rows,
                    .ab_a = ab_a.data(),
                    .ab_b = ab_b.data(),
                    .n_slots = ab_rows > 0 ? ab_a.shape(0) : 0,     // (a feature that is off may have placeholders of any shape)
                    .nv_on = nv_on,
                    .nv_v = nv_v.data(),
                    .nv_u = nv_u.data(),
                    .nv_v_nq = nv_on ? nv_v.shape(1) : 0,
                    .nv_v_nx = nv_on ? nv_v.shape(2) : 0,
                    .nv_u_nq = nv_on ? nv_u.shape(1) : 0,
                    .nv_u_nx = nv_on ? nv_u.shape(2) : 0,
                    .nv_q0 = nv_q0,
                    .nv_dq = nv_dq,
                    .nv_x0 = nv_x0.data(),
                    .nv_dx = nv_dx.data(),
                    .nv_nx = nv_nx.data(),
                    .ll_opt = ll_opt,
                    .ll_w = ll_w.data(),
                    .ll_n_r = ll_opt ? ll_w.shape(1) : 0,
                    .ll_m = ll_m.data(),
                    .ll_nu = ll_nu.data(),
                    .br_on = br_on,
                    .br_cs = br_cs.data(),
                    .br_cq = br_cq.data(),
                    .br_c0 = br_c0.data(),
                    .br_n = br_on ? br_cs.shape(0) : 0,
                    .br_gain = br_gain.data(),
                    .br_decay = br_decay.data(),
                    .br_drift = br_drift.data(),
                    .br_w = br_w.data(),
                    .rl_on = rl_on,
                    .rl_par = rl_par.data(),
                    .rl_eps = rl_eps.data(),
                    .rl_sigma = rl_sigma.data(),
                    .rl_pscale = rl_pscale.data(),
                    .rl_log = rl_log,
                    .rl_gaps = rl_gaps_p,
                    .rl_sc = rl_sc_p,
                    .rl_act = rl_act_p,
                    .rl_cum = rl_cum_p,
                    .rl_dec = rl_dec_p,
                    .rl_end = rl_end_p,
                    .ref_on = ref_on,
                    .ref_shift = ref_shift.data(),
                    .lq_on = lq_on,
                    .lq_qx = lq_qx.data(),
                    .lq_h = lq_h.data(),
                    .lq_cq = lq_cq.data(),
                    .lq_cx = lq_cx.data(),
                    .lq_c0 = lq_c0.data(),
                    .ro_on = ro_on,
                    .ro_keep = ro_keep,
                    .ro_var = ro_var.data(),
                    .ro_vcap = ro_vcap,
                    .ro_dd = ro_dd,
                    .ro_dmult = ro_dmult,
                    .ro_ev = ro_ev.data(),
                    .ro_cap = ro_cap.data(),
                    .ro_ba = ro_ba.data()};
    need(hedge_every >= 1 && snap_every >= 1, "hedge_every and snap_every must be at least 1");   // before sizing snap_*
    const i64 n_snap = g10::snapshot_count(n_rows, snap_every);

    py::array_t<std::int8_t> status(n);
    py::array_t<double> delta(n);
    py::array_t<i64> exec_row(n);
    py::array_t<double> pnl(n);
    py::array_t<double> snap_q(std::vector<py::ssize_t>{n_snap, d});
    py::array_t<double> snap_pnl(std::vector<py::ssize_t>{n_snap, 4});
    py::array_t<double> q_end(d);
    py::array_t<double> disp_end(d);
    g10::Outputs2 out{.status = status.mutable_data(),
                      .delta = delta.mutable_data(),
                      .exec_row = exec_row.mutable_data(),
                      .pnl = pnl.mutable_data(),
                      .snap_q = snap_q.mutable_data(),
                      .snap_pnl = snap_pnl.mutable_data(),
                      .q = q_end.mutable_data(),
                      .disp_end = disp_end.mutable_data()};
    {
        py::gil_scoped_release no_gil;       // pure C++ on raw pointers from here to the closing brace
        g10::run2(in, out);
    }
    return py::make_tuple(status, delta, exec_row, pnl, snap_q, snap_pnl, out.spread, out.inventory, out.hedge_spread,
                          out.hedge_impact, out.hedge_volume, q_end, disp_end, out.book_cost);
}

// The helpers of g10desk/lastlook_hjb.py and sim2._tab, exposed (as w_exp is) so that a test can compare them with the
// numba originals on many arguments, apart from the event loop. Same names (without the underscore), arguments and results.
py::tuple py_best_quote(double alpha, double beta, double p, double j, double z, double m, double nu) {
    double eps, val;
    const double d = g10::ll_best_quote(alpha, beta, p, j, z, m, nu, eps, val);
    return py::make_tuple(d, eps, val);
}

double py_best_eps(double delta, double p, double j, double z, double m, double nu) {
    return g10::ll_best_eps(delta, p, j, z, m, nu);
}

double py_increment(double delta, double eps, double p, double j, double z, double m, double nu) {
    return g10::ll_increment(delta, eps, p, j, z, m, nu);
}

double py_interp_r(const Arr<double>& w, double r) {
    need(w.ndim() == 1 && w.size() >= 2, "w must be a 1-d array of at least two values");
    need(r >= 0.0, "r must be a number of at least 0");           // numba would index below the array for a negative one
    return g10::ll_interp_r(w.data(), w.size(), r);
}

double py_tab(const Arr<double>& t, i64 i, double q, double x, double q0, double dq, double x0, double dx, i64 nx,
              bool extrap) {
    need(t.ndim() == 3 && t.shape(1) >= 2 && i >= 0 && i < t.shape(0) && nx >= 1 && nx <= t.shape(2),
         "t must be (d, nq, nx') with nq >= 2, 0 <= i < d and 1 <= nx <= nx'");
    return g10::tab(t.data(), t.shape(1), t.shape(2), i, q, x, q0, dq, x0, dx, nx, extrap);
}

// hsn.nb_mean, returning its output (2,) instead of filling an argument.
py::array_t<double> py_nb_mean(const Arr<double>& par, const Arr<double>& gaps, const Arr<double>& scalars) {
    need(par.ndim() == 1 && par.size() >= g10::RL_LOG_STD_IDX, "par must be the flat parameters of hsn.layout()");
    need(gaps.ndim() == 2 && gaps.shape(0) == g10::RL_C && gaps.shape(1) == g10::RL_L, "gaps must be (C, L)");
    need(scalars.ndim() == 1 && scalars.size() == g10::RL_N_SCALAR, "scalars must have N_SCALAR entries");
    py::array_t<double> out(2);
    g10::hsn_nb_mean(par.data(), gaps.data(), scalars.data(), out.mutable_data());
    return out;
}

// sim2._rl_act, returning (gaps (C, L), sc (N_SCALAR,), out (2,)) instead of filling arguments. q (d,), sigma (d, d),
// times (C, L) the arrival times of each channel's last L requests (-inf where absent), eps the two draws.
py::tuple py_rl_act(i64 g, i64 n_rows, double step_s, i64 s, double zz, i64 t_k, double p, double mu_k, double pscale,
                    const Arr<double>& q, const Arr<double>& sigma, const Arr<double>& par, double stdv,
                    const Arr<double>& eps, const Arr<double>& times) {
    need(n_rows >= 1 && t_k >= 0, "n_rows must be at least 1 and t_k at least 0");
    need(q.ndim() == 1 && sigma.ndim() == 2 && sigma.shape(0) == q.size() && sigma.shape(1) == q.size(),
         "q must be (d,) and sigma (d, d)");
    need(par.ndim() == 1 && par.size() >= g10::RL_LOG_STD_IDX, "par must be the flat parameters of hsn.layout()");
    need(eps.ndim() == 1 && eps.size() == 2, "eps must have 2 entries");
    need(times.ndim() == 2 && times.shape(0) == g10::RL_C && times.shape(1) == g10::RL_L, "times must be (C, L)");
    py::array_t<double> gaps(std::vector<py::ssize_t>{g10::RL_C, g10::RL_L});
    py::array_t<double> sc(g10::RL_N_SCALAR);
    py::array_t<double> out(2);
    g10::rl_act(g, n_rows, step_s, s, zz, t_k, p, mu_k, pscale, q.data(), q.size(), sigma.data(), par.data(), stdv,
                eps.data(), times.data(), gaps.mutable_data(), sc.mutable_data(), out.mutable_data());
    return py::make_tuple(gaps, sc, out);
}

}  // namespace

PYBIND11_MODULE(g10core, m) {
    m.doc() = "C++ port of the g10desk event loops (g10desk/sim.py, g10desk/sim2.py): same arguments and results as "
              "sim.run (12 items) and sim2.run2 (14 items); w_exp, best_quote, best_eps, increment, interp_r and tab are "
              "helpers of those loops, exposed for tests";
    // a float division by zero is a ZeroDivisionError in the numba loop (its default error model); same here
    py::register_exception_translator([](std::exception_ptr p) {
        try {
            if (p) std::rethrow_exception(p);
        } catch (const g10::ZeroDivision& e) {
            PyErr_SetString(PyExc_ZeroDivisionError, e.what());
        }
    });
    m.def("run", &run, py::arg("value"), py::arg("psi"), py::arg("row"), py::arg("pair"), py::arg("side"), py::arg("z"),
          py::arg("u"), py::arg("alpha_d"), py::arg("beta_d"), py::arg("alpha_t"), py::arg("beta_t"), py::arg("mu"),
          py::arg("ll"), py::arg("tol"), py::arg("pair_base"), py::arg("pair_quote"), py::arg("a"), py::arg("b"),
          py::arg("eta"), py::arg("skew"), py::arg("mode"), py::arg("limit"), py::arg("hedge_every"), py::arg("lat"),
          py::arg("hold"), py::arg("step_s"), py::arg("snap_every"),
          "Run the event loop; returns (status, delta, exec_row, pnl, snap_q, snap_pnl, spread, inventory, "
          "hedge_spread, hedge_impact, hedge_volume, q_end), as g10desk.sim.run does.");
    m.def("run2", &run2, py::arg("value"), py::arg("psi"), py::arg("row"), py::arg("pair"), py::arg("side"), py::arg("z"),
          py::arg("u"), py::arg("u_rep"), py::arg("tier"), py::arg("alpha_d"), py::arg("beta_d"), py::arg("alpha_t"),
          py::arg("beta_t"), py::arg("mu"), py::arg("ll"), py::arg("tol"), py::arg("pair_base"), py::arg("pair_quote"),
          py::arg("a"), py::arg("b"), py::arg("eta"), py::arg("skew"), py::arg("mode"), py::arg("limit"),
          py::arg("hedge_every"), py::arg("lat"), py::arg("hold"), py::arg("step_s"), py::arg("snap_every"),
          py::arg("kappa"), py::arg("rho_t"), py::arg("theta_p"), py::arg("ll_mode"), py::arg("rep_rho"),
          py::arg("rep_g"), py::arg("n_tiers"), py::arg("sched"), py::arg("b0"), py::arg("keff"), py::arg("client"),
          py::arg("k_prior"), py::arg("w0"), py::arg("pair_vol"), py::arg("as_rows"), py::arg("as_sqrt"),
          py::arg("learn"), py::arg("ext_gate"), py::arg("hk_on"), py::arg("hk_decay"), py::arg("hk_branch"),
          py::arg("hk_mu0"), py::arg("hk_weight"), py::arg("a_grid"), py::arg("b_grid"), py::arg("x_grid"),
          py::arg("wr_alpha"), py::arg("wr_gmin"), py::arg("wr_ups"), py::arg("wr_r0"), py::arg("wr_init"),
          py::arg("hr_kappa"), py::arg("hr_target"), py::arg("sig_on"), py::arg("sig_h"), py::arg("sig_k"),
          py::arg("u_flip"), py::arg("rd_rho"), py::arg("rd_sref"), py::arg("flat"), py::arg("vr_on"), py::arg("vr_w"),
          py::arg("vr_v"), py::arg("vr_w2"), py::arg("vr_v2"), py::arg("ab_rows"), py::arg("ab_a"), py::arg("ab_b"),
          py::arg("nv_on"), py::arg("nv_v"), py::arg("nv_u"), py::arg("nv_q0"), py::arg("nv_dq"), py::arg("nv_x0"),
          py::arg("nv_dx"), py::arg("nv_nx"), py::arg("ll_opt"), py::arg("ll_w"), py::arg("ll_m"), py::arg("ll_nu"),
          py::arg("br_on"), py::arg("br_cs"), py::arg("br_cq"), py::arg("br_c0"), py::arg("br_gain"),
          py::arg("br_decay"), py::arg("br_drift"), py::arg("br_w"), py::arg("rl_on"), py::arg("rl_par"),
          py::arg("rl_eps"), py::arg("rl_sigma"), py::arg("rl_pscale"), py::arg("rl_log"), py::arg("rl_gaps"),
          py::arg("rl_sc"), py::arg("rl_act"), py::arg("rl_cum"), py::arg("rl_dec"), py::arg("rl_end"),
          py::arg("ref_on"), py::arg("ref_shift"), py::arg("lq_on"), py::arg("lq_qx"), py::arg("lq_h"), py::arg("lq_cq"),
          py::arg("lq_cx"), py::arg("lq_c0"), py::arg("ro_on"), py::arg("ro_keep"), py::arg("ro_var"), py::arg("ro_vcap"),
          py::arg("ro_dd"), py::arg("ro_dmult"), py::arg("ro_ev"), py::arg("ro_cap"), py::arg("ro_ba"),
          "Run the extended event loop; returns (status, delta, exec_row, pnl, snap_q, snap_pnl, spread, inventory, "
          "hedge_spread, hedge_impact, hedge_volume, q_end, disp_end, book_cost), as g10desk.sim2.run2 does.");
    m.def("w_exp", &g10::w_exp, py::arg("y"), "W(exp(y)), the principal Lambert W of e^y (sim._w_exp)");
    m.def("best_quote", &py_best_quote, py::arg("alpha"), py::arg("beta"), py::arg("p"), py::arg("j"), py::arg("z"),
          py::arg("m"), py::arg("nu"), "(delta*, eps*, f(delta*) G*) of lastlook_hjb.best_quote");
    m.def("best_eps", &py_best_eps, py::arg("delta"), py::arg("p"), py::arg("j"), py::arg("z"), py::arg("m"),
          py::arg("nu"), "lastlook_hjb.best_eps");
    m.def("increment", &py_increment, py::arg("delta"), py::arg("eps"), py::arg("p"), py::arg("j"), py::arg("z"),
          py::arg("m"), py::arg("nu"), "lastlook_hjb.increment");
    m.def("interp_r", &py_interp_r, py::arg("w"), py::arg("r"), "lastlook_hjb._interp_r");
    m.def("tab", &py_tab, py::arg("t"), py::arg("i"), py::arg("q"), py::arg("x"), py::arg("q0"), py::arg("dq"),
          py::arg("x0"), py::arg("dx"), py::arg("nx"), py::arg("extrap"), "sim2._tab");
    m.def("nb_mean", &py_nb_mean, py::arg("par"), py::arg("gaps"), py::arg("scalars"),
          "hsn.nb_mean, returning the mean action (2,)");
    m.def("rl_act", &py_rl_act, py::arg("g"), py::arg("n_rows"), py::arg("step_s"), py::arg("s"), py::arg("zz"),
          py::arg("t_k"), py::arg("p"), py::arg("mu_k"), py::arg("pscale"), py::arg("q"), py::arg("sigma"),
          py::arg("par"), py::arg("stdv"), py::arg("eps"), py::arg("times"),
          "sim2._rl_act, returning (gaps (C, L), sc (N_SCALAR,), out (2,))");
    py::dict rl;                                         // g10desk/hsn.py's constants as the port has them
    rl["C"] = g10::RL_C;
    rl["P"] = g10::RL_P;
    rl["L"] = g10::RL_L;
    rl["N_SCALAR"] = g10::RL_N_SCALAR;
    rl["N_IN"] = g10::RL_N_IN;
    rl["HID"] = g10::RL_HID;
    rl["N_ACT"] = g10::RL_N_ACT;
    rl["OFFSET_MAX"] = g10::RL_OFFSET_MAX;
    rl["LOG_SKEW_MAX"] = g10::RL_LOG_SKEW_MAX;
    rl["LOG_STD_IDX"] = g10::RL_LOG_STD_IDX;
    rl["RISK_SCALE"] = g10::RL_RISK_SCALE;
    rl["N_PARAMS"] = g10::RL_N_PARAMS;
    m.attr("rl_constants") = rl;
}
