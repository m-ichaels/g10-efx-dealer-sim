"""The C++ extended event loop (g10desk.g10core.run2, built from cpp/) against the numba loop it was ported from
(g10desk.sim2.run2): the Obizhaeva-Wang displacement of the desk's own hedging, last-look modes 1 and 2, the reputation
gate, scheduled hedging (mode 3), the transient-impact policy terms, client toxicity learning and the externalisation
gate, Hawkes-memory quoting, the win-ratio gate and hit-ratio targeting, skew readers and flat ladders, the
Volterra-Riccati rule (the coefficients recomputed from the tracked memory, before a request or after it), the schedule
of A and B through the day (F1), the per-currency value and speed tables (F6), the last-look joint optimum of quote and
tolerance (F5, whose helpers best_quote, best_eps, increment, interp_r and tab are also compared with numba's directly),
filtered-flow hedging (F9, F7), the Hawkes-structured network (F11; nb_mean and _rl_act are compared directly too, and
its six log and end arrays, which run2 fills in place, are compared after each call) and the micro-price shift.

Agreement is asserted exactly, as in tests/test_core.py and for the same reasons (see the comment at the top of
cpp/include/g10/sim.hpp and cpp/README.md): the 14 results must agree in type, dtype, shape and every bit (a last-bit
difference can flip a hit or a last-look decision, which is a different simulation, not a rounding error). The failure
message lists the largest absolute and relative difference per output. The one allowance is the sign and payload of a
NaN (same_bits): in a run that has diverged to NaN the NaNs must sit in the same places, but IEEE 754 does not define
which NaN comes out of NaN + NaN, so numba's and MSVC's can differ in the sign bit; every other value is compared bit for
bit. Nothing else is loosened.

Three groups:
  (a) every case of tests/test_sim2.py, its inputs reproduced (its helpers market, args, requests, extra and insert are
      imported), run on both sides, and the original test's own assertions replayed on the result to show the case is
      live (the impact, the TWAP schedule, fair last look, reputation, client learning and the gate, memory-aware
      quoting, the win-ratio gate and hit-ratio targeting, the Volterra-Riccati rule, the schedule, the value tables and
      the last-look optimum);
  (b) random scenarios in which every feature is on together (all four hedging modes, both last-look protocols), each
      feature alone, switching each feature off in turn (to show that it matters), other universe sizes, cadences,
      latencies and degenerate sizes, an ill-conditioned hedge, division by zero, refused inputs. The schedule and the
      tables are not among the features that are on together: the Hawkes memory overwrites the coefficients a schedule
      sets at the start of every row, and the tables replace the coefficients in the quotes and the optimal hedge, so
      each has its own scenarios (the schedule without the memory, the tables beside everything else);
  (c) the real window (28 Oct 2026, 12:00-15:59 UTC, Dukascopy), on arguments built by g10desk.desk.simulate itself
      (its call to run2 is intercepted, so the argument list cannot drift from the production one) for the
      back-to-back, multi-currency, adverse-selection, memory-aware, impact-aware, hit-ratio, Volterra-Riccati,
      seasonal-schedule, value-table and last-look-optimum policies, and more.

Skipped if the extension is not built (run cpp/build.ps1) or the built one has no run2; group (c) is skipped if the
Dukascopy files are not on disk.
"""
import contextlib
import importlib.util
import inspect
import pathlib
import sys
import types
from unittest import mock

import numpy as np
import pytest

sys.path.insert(0, str(pathlib.Path(__file__).resolve().parent))      # tests/ itself, so that test_sim2 imports in any mode
from g10desk import desk, flow, hsn, sim, sim2                         # noqa: E402
from g10desk.market import PAIR_BASE, PAIR_QUOTE                        # noqa: E402
from g10desk.universe import PAIRS                                      # noqa: E402
from test_sim2 import (D, EUR, EURUSD, EXTRA_NAMES, USDCHF, _filter, _rl, _rl_par, _set, args, extra,   # noqa: E402
                       insert, market, requests)

g10core = pytest.importorskip("g10desk.g10core", reason="C++ extension not built: run cpp/build.ps1")
if not hasattr(g10core, "run2"):
    pytest.skip("the built g10core has no run2: rebuild it with cpp/build.ps1", allow_module_level=True)

KEYS = ("status", "delta", "exec_row", "pnl", "snap_q", "snap_pnl", "spread", "inventory", "hedge_spread",
        "hedge_impact", "hedge_volume", "q_end", "disp_end", "book_cost")
STATUS = KEYS.index("status")
NAMES = list(inspect.signature(sim2.run2.py_func).parameters)       # the 126 argument names, in order
FEATURES = ("impact", "last_look", "reputation", "transient", "learn", "gate", "memory", "win_ratio", "hit_ratio", "skew",
            "signal", "readers", "flat", "vr", "ll_opt", "rl", "ref")
NEEDS = {"gate": ("learn",), "vr": ("memory", "skew"), "ll_opt": ("last_look",), "rl": ("skew",),
         "ref": ()}                                                 # acts only through others (see only())
RULES = ("schedule", "tables", "br", "lq", "ro")   # alternative rules: each overrides or replaces what the features set, so each is
#                                             named in rough2's `use` and has its own tests (see rough2)
OUTPUTS = ("rl_gaps", "rl_sc", "rl_act", "rl_cum", "rl_dec", "rl_end")      # arrays run2 fills in place (F11)
OUT_AT = [NAMES.index(name) for name in OUTPUTS]
SENTINEL = -12345.0                                                 # what the output arrays hold before the call


# ---- the comparison --------------------------------------------------------------------------------------------------

def same_bits(x, y):
    """x and y (same dtype and shape) are equal bit for bit, with one exception: a NaN equals any NaN, but the NaNs must
    sit in the same places. IEEE 754 leaves the sign and payload of a NaN that comes out of arithmetic undefined, and
    which operand's survives a commutative operation (NaN + NaN) depends on the order the compiler gave the operands, so
    numba's code and MSVC's can differ there (numba's x86 default NaN is 0xFFF8..., the C++ one can come out 0x7FF8...).
    That arises only in a run that has diverged to NaN; every value that is not a NaN is compared exactly."""
    if x.tobytes() == y.tobytes():
        return True
    if x.dtype.kind != "f":
        return False
    nan = np.isnan(x)
    return bool(np.array_equal(nan, np.isnan(y)) and x[~nan].tobytes() == y[~nan].tobytes())


def differences(x, y):
    """Largest absolute difference of two float arrays, and that difference relative to the larger array's largest value."""
    with np.errstate(invalid="ignore"):
        diff = float(np.nanmax(np.abs(x - y))) if x.size else 0.0
        scale = float(np.nanmax(np.maximum(np.abs(x), np.abs(y)))) if x.size else 0.0
    return diff, (diff / scale if scale > 0 else 0.0)


def describe(key, x, y):
    """Why two outputs differ: dtype, shape, the NaN positions, or the entries and the largest absolute and relative difference."""
    x, y = np.asarray(x), np.asarray(y)
    if x.dtype != y.dtype or x.shape != y.shape:
        return f"{key}: numba {x.dtype}{x.shape} vs C++ {y.dtype}{y.shape}"
    if x.dtype.kind in "iu":
        return f"{key}: {int(np.count_nonzero(x != y))} of {x.size} entries differ"
    nan_x, nan_y = np.isnan(x), np.isnan(y)
    rest = ~(nan_x | nan_y)
    n_bits = int(np.count_nonzero(x[rest].view(np.int64) != y[rest].view(np.int64))) if x.size else 0
    diff, rel = differences(x[rest], y[rest])
    return (f"{key}: {int(np.count_nonzero(nan_x != nan_y))} NaN positions differ, {n_bits} of {int(rest.sum())} other "
            f"entries differ, max abs diff {diff:.3e}, max rel diff {rel:.3e}")


def assert_agree(ref, new, label="", keys=KEYS):
    """ref: numba's results, new: C++'s; equal in type, dtype, shape and every bit (NaNs aside: see same_bits)."""
    assert len(ref) == len(new) == len(keys), f"{label} {len(ref)} and {len(new)} results, expected {len(keys)}"
    bad = []
    for key, x, y in zip(keys, ref, new):
        if np.ndim(x) == 0 and not (isinstance(x, float) and isinstance(y, float)):
            bad.append(f"{key}: types {type(x).__name__} vs {type(y).__name__}")
            continue
        xa, ya = np.asarray(x), np.asarray(y)
        if xa.dtype != ya.dtype or xa.shape != ya.shape or not same_bits(xa, ya):
            bad.append(describe(key, x, y))
    assert not bad, f"{label} C++ and numba disagree: " + "; ".join(bad)


def assert_outputs_agree(num, cpp, label=""):
    """The six arrays run2 fills in place (OUTPUTS), as numba and C++ left them (each side was given its own copy of the
    caller's arrays): equal in dtype, shape and every bit, the entries that were not written (still the sentinel) included."""
    bad = []
    for name, x, y in zip(OUTPUTS, num, cpp):
        if x.dtype != y.dtype or x.shape != y.shape or not same_bits(x, y):
            bad.append(describe(name, x, y))
    assert not bad, f"{label} C++ and numba fill the output arrays differently: " + "; ".join(bad)


def both(*a, label=""):
    """Run numba's run2 and the C++ run2 on the same positional arguments, assert that neither touched an input, that the
    14 results agree exactly and that the six output arrays (OUTPUTS) come out the same; returns the results. Each side
    fills its own copy of the output arrays; afterwards the caller's arrays hold numba's, as after a numba call."""
    assert len(a) == len(NAMES)
    before = [x.copy() if isinstance(x, np.ndarray) else x for x in a]
    a_num, a_cpp = list(a), list(a)
    for i in OUT_AT:
        a_num[i], a_cpp[i] = a[i].copy(), a[i].copy()
    ref = sim2.run2(*a_num)
    new = g10core.run2(*a_cpp)
    for name, x, y in zip(NAMES, a_cpp, before):
        if isinstance(x, np.ndarray) and name not in OUTPUTS:
            assert x.dtype == y.dtype and x.tobytes() == y.tobytes(), f"{label} an input was modified: {name}"
    assert_agree(ref, new, label)
    assert_outputs_agree([a_num[i] for i in OUT_AT], [a_cpp[i] for i in OUT_AT], label)
    for i in OUT_AT:
        np.copyto(a[i], a_num[i])
    return ref


def both_kw(kw, label=""):
    """The same with the C++ side called by keyword (so the argument names are checked), numba positionally."""
    assert set(kw) == set(NAMES)
    kw_num, kw_cpp = dict(kw), dict(kw)
    for name in OUTPUTS:
        kw_num[name], kw_cpp[name] = kw[name].copy(), kw[name].copy()
    ref = sim2.run2(*[kw_num[name] for name in NAMES])
    new = g10core.run2(**kw_cpp)
    assert_agree(ref, new, label)
    assert_outputs_agree([kw_num[name] for name in OUTPUTS], [kw_cpp[name] for name in OUTPUTS], label)
    for name in OUTPUTS:
        np.copyto(kw[name], kw_num[name])
    return ref


def counts(res):
    """Number of requests by status: not hit, filled, rejected at last look, absent."""
    return np.bincount(res[STATUS], minlength=4)


# ---- group (a): the cases of tests/test_sim2.py ----------------------------------------------------------------------

@pytest.mark.parametrize("mode", [0, 1, 2])
@pytest.mark.parametrize("ll", [False, True])
def test_neutral_settings_reproduce_run_exactly(mode, ll):
    """Also against the C++ run and numba's run: with the neutral settings run2's first twelve items are run's."""
    value, psi = market(vol=0.5, seed=1)
    req = requests(300, 2)
    a = np.eye(D) * 2e-3
    a[0, 5] = a[5, 0] = 1e-3
    base = args(value, psi, req, a, np.full(D, 0.01), mode, ll, 0.4, 0.0, 2.0, 0.1, limit=20.0)
    r2 = both(*insert(base, extra(req["row"].size)))
    assert_agree(sim.run(*base), r2[:12], keys=KEYS[:12])
    assert_agree(g10core.run(*base), g10core.run2(*insert(base, extra(req["row"].size)))[:12], keys=KEYS[:12])
    c = counts(r2)
    assert c[1] > 20 and (c[2] > 20) == ll and r2[10] > 0               # fills, last-look rejects iff on, the hedge traded


def test_impact_of_one_hedge_cost_displacement_and_decay():
    n_rows = 1_000
    value, psi = market(n=n_rows)
    psi[:] = 0.0
    req = dict(row=np.array([0]), pair=np.array([EURUSD]), side=np.array([-1]), z=np.array([100.0]), u=np.array([0.0]))
    kappa, rho_t, theta = 0.02, 0.05, 0.25
    base = args(value, psi, req, np.zeros((D, D)), np.zeros(D), 1, False, 1e9, -5.0, 1.0, 0.0, limit=50.0, lat=0)
    r = both(*insert(base, extra(1, kappa=kappa, rho_t=rho_t, theta=theta)))
    assert r[0][0] == 1
    assert r[13] == pytest.approx(0.5 * kappa * 100.0 ** 2)
    expect = kappa * -100.0 * (theta + (1 - theta) * np.exp(-rho_t * 0.1) ** (n_rows - 1))
    assert r[12][EUR] == pytest.approx(expect, rel=1e-12)
    assert r[7] == pytest.approx(0.0, abs=1e-9)


def test_twap_cost_matches_the_obizhaeva_wang_closed_form():
    n_rows, every = 4_000, 10
    value, psi = market(n=n_rows)
    psi[:] = 0.0
    kappa, rho_t, theta = 0.01, 0.2, 0.3
    x, n_clips = 120.0, 12
    sched = np.zeros((n_rows // every + 1, D))
    sched[1:n_clips + 1, EUR] = -x / n_clips
    req = dict(row=np.array([0]), pair=np.array([EURUSD]), side=np.array([-1]), z=np.array([x]), u=np.array([0.0]))
    base = args(value, psi, req, np.zeros((D, D)), np.zeros(D), 3, False, 1e9, -8.0, 1.0, 0.0, lat=0)
    r = both(*insert(base, extra(1, kappa=kappa, rho_t=rho_t, theta=theta, sched=sched)))
    v, dt, cost = -x / n_clips, every * 0.1, 0.0
    for k in range(n_clips):
        d_minus = sum(kappa * v * (theta + (1 - theta) * np.exp(-rho_t * dt * (k - j))) for j in range(k))
        cost += 0.5 * kappa * v * v + v * d_minus
    total = r[6] + r[7] - r[8] - r[9]
    assert total - r[6] == pytest.approx(-cost, rel=1e-4)
    assert abs(r[11][EUR]) < 1e-2


def test_fair_last_look_rejects_adverse_moves_and_passes_on_favourable_ones():
    value, psi = market()
    value[200:, EUR] *= 1 + 3e-4
    req = dict(row=np.array([199, 199]), pair=np.array([EURUSD, EURUSD]), side=np.array([1, -1]),
               z=np.array([1.0, 1.0]), u=np.array([0.0, 0.0]))
    base = args(value, psi, req, np.zeros((D, D)), np.zeros(D), 1, True, 1.0, 0.0, 5.0, 0.0, lat=0, hold=1)
    r = both(*insert(base, extra(2, ll_mode=2)), label="fair")
    assert r[0][0] == 2 and r[0][1] == 1
    assert r[3][1] == pytest.approx(1.0 + r[1][1], abs=2e-3)
    r = both(*insert(base, extra(2, ll_mode=1)), label="symmetric")
    assert list(r[0]) == [2, 2]


def test_reputation_thins_flow_after_rejections_with_common_draws():
    value, psi = market()
    for k in range(10):
        value[100 + 50 * k:, EUR] *= 1 + 3e-4
    rows = np.repeat(np.arange(99, 600, 50), 2)
    n = rows.size
    req = dict(row=rows, pair=np.full(n, EURUSD), side=np.tile([1, 1], n // 2), z=np.ones(n), u=np.zeros(n))
    base = args(value, psi, req, np.zeros((D, D)), np.zeros(D), 1, True, 1.0, 0.0, 5.0, 0.0, lat=0, hold=1)
    more = list(extra(n, ll_mode=1, rep_rho=0.5, rep_g=5.0))
    more[0] = np.full(n, 0.5)
    r = both(*insert(base, tuple(more)))
    assert (r[0] == 3).sum() > 0 and r[0][0] == 2
    first_absent = int(np.argmax(r[0] == 3))
    assert np.all(r[0][:first_absent] == 2)


def client_learning_case():
    """tests/test_sim2.py's client-learning market, flow and arguments: returns (base arguments, extra as a list)."""
    n_rows = 6_000
    value, psi = market(n=n_rows)
    psi[:] = 0.01
    rows, sides, clients = [], [], []
    for k in range(40):
        r = 50 + 120 * k
        rows += [r, r + 1]
        sides += [1, 1 if k % 2 else -1]
        clients += [1, 0]
    for k in range(40):
        value[50 + 120 * k + 600:, EUR] *= 1 + 2e-4
    rows = np.array(rows, np.int64)
    n = rows.size
    req = dict(row=rows, pair=np.full(n, EURUSD), side=np.array(sides, np.int64), z=np.ones(n), u=np.zeros(n))
    base = args(value, psi, req, np.zeros((D, D)), np.zeros(D), 1, False, 1e9, 0.0, 5.0, 0.0, lat=0)
    more = list(extra(n))
    more[12] = np.array(clients, np.int64)
    more[13] = np.zeros(2)
    more[14] = 2.0
    more[15] = np.full(len(PAIRS), 0.05)
    more[16], more[17] = 600, np.sqrt(60.0)
    more[18] = True
    return base, more, clients


def test_client_learning_moves_the_toxic_clients_price_and_the_gate_hedges_its_fills():
    base, more, clients = client_learning_case()
    r = both(*insert(base, tuple(more)), label="learning")
    toxic = np.array(clients) == 1
    assert r[1][toxic][-1] > r[1][toxic][0] + 0.5
    assert abs(r[1][~toxic][-1] - r[1][~toxic][0]) < 0.3
    more[19] = True
    r2 = both(*insert(base, tuple(more)), label="learning and gate")
    assert r2[10] > 0 and r[10] == 0


def test_memory_aware_quoting_follows_the_hawkes_state():
    value, psi = market(n=400)
    a_big = np.eye(D) * 5e-3
    rows = [10, 20] + [100] * 50 + [101]
    n = len(rows)
    req = dict(row=np.array(rows, np.int64), pair=np.full(n, EURUSD),
               side=np.array([-1, 1] + [1] * 50 + [1], np.int64),
               z=np.r_[50.0, 1.0, np.full(50, 1e-6), 1.0], u=np.r_[0.0, 1.0, np.ones(50), 1.0])
    base = args(value, psi, req, a_big, np.zeros(D), 1, False, 1e9, 0.0, 2.0, 0.1, lat=0)
    fixed = both(*insert(base, extra(n)), label="fixed A")
    more = list(extra(n))
    more[20] = True
    more[21] = np.array([1.0, 0, 0, 0, 0, 0])
    more[22] = np.array([0.5, 0, 0, 0, 0, 0])
    more[23] = np.array([0.1, 0, 0, 0, 0, 0])
    more[24] = np.array([1.0, 0, 0, 0, 0, 0])
    more[25] = np.stack([a_big, np.zeros((D, D))])
    more[26] = np.zeros((2, D))
    more[27] = np.array([0.0, 10.0])
    mem = both(*insert(base, tuple(more)), label="memory-aware")
    assert fixed[0][0] == 1 and mem[0][0] == 1
    assert mem[1][1] == pytest.approx(fixed[1][1], abs=0.15)
    from g10desk.theory import optimal_markup
    unskewed = float(optimal_markup(0.1, 0.0, 2.0))
    assert mem[1][-1] == pytest.approx(unskewed, abs=1e-3)
    assert fixed[1][-1] < unskewed - 0.3


def test_win_ratio_gate_thins_rfq_flow_and_hit_ratio_targeting_tightens_quotes():
    value, psi = market(n=3_000)
    n = 400
    rows = np.arange(n, dtype=np.int64) * 7
    rng = np.random.default_rng(5)
    req = dict(row=rows, pair=np.full(n, EURUSD), side=rng.choice([-1, 1], n).astype(np.int64), z=np.ones(n),
               u=rng.uniform(size=n))
    base = args(value, psi, req, np.zeros((D, D)), np.zeros(D), 1, False, 1e9, 1.0, 3.0, 0.0, lat=0)
    more = list(extra(n))
    more[0] = rng.uniform(size=n)
    for i, v in ((28, 0.05), (29, 0.1), (30, 60.0), (31, 0.5), (32, 0.6)):
        arr = np.zeros(6)
        arr[0] = v
        more[i] = arr
    gated = both(*insert(base, tuple(more)), label="win-ratio gate")
    assert (gated[0] == 3).sum() > n // 3
    more[33] = np.r_[4.0, np.zeros(5)]
    more[34] = np.r_[0.55, np.zeros(5)]
    target = both(*insert(base, tuple(more)), label="hit-ratio targeting")
    present = target[0] != 3
    assert target[1][present][-1] < gated[1][0] - 0.3
    assert (target[0] == 3).sum() < (gated[0] == 3).sum()


def test_volterra_riccati_mode_with_no_response_is_the_static_rule():
    """vr_on with zero responses quotes and hedges with a_grid[0], b_grid[0] at every row: the static rule, bit for bit
    (tests/test_sim2.py's case, with state feedback as well)."""
    value, psi = market(vol=0.5, seed=6)
    req = requests(300, 7)
    a = np.eye(D) * 2e-3
    b = np.full(D, 0.01)
    base = args(value, psi, req, a, b, 0, True, 0.4, 0.0, 2.0, 0.1, limit=20.0)
    static = both(*insert(base, extra(req["row"].size)), label="static rule")
    for vr_on in (1, 2):
        more = _set(extra(req["row"].size), hk_on=True, hk_decay=np.full(6, 0.02), hk_branch=np.full(6, 0.4),
                    hk_mu0=np.full(6, 0.01), hk_weight=np.ones(6), a_grid=np.stack([a, a]), b_grid=np.stack([b, b]),
                    vr_on=vr_on)                           # zero responses
        vr = both(*insert(base, more), label=f"vr_on {vr_on}, no response")
        for x, y in zip(static, vr):
            assert np.array_equal(np.asarray(x), np.asarray(y))


def test_state_feedback_quotes_a_request_from_the_memory_that_includes_it():
    """vr_on 2 quotes the first request with A from the memory that request has raised (arXiv:2608.02002, eq. 42),
    vr_on 1 from the memory before it (eq. 32); each equals the static rule with that A, second-order term included."""
    value, psi = market(vol=0.5, seed=6)
    req = requests(300, 7)
    a0, w, w2 = np.eye(D) * 2e-3, np.eye(D) * 1e-3, np.eye(D) * 5e-4
    b = np.zeros(D)
    decay, branch, mu0 = 0.02, 0.4, 0.01
    lam_bar = mu0 / (1 - branch)
    vr_w, vr_w2 = np.zeros((6, D, D)), np.zeros((6, 6, D, D))
    vr_w[0], vr_w2[0, 0] = w, w2
    first = {}
    for vr_on in (1, 2):
        more = _set(extra(req["row"].size), hk_on=True, hk_decay=np.full(6, decay), hk_branch=np.full(6, branch),
                    hk_mu0=np.full(6, mu0), hk_weight=np.ones(6), a_grid=np.stack([a0, a0]), b_grid=np.stack([b, b]),
                    vr_on=vr_on, vr_w=vr_w, vr_w2=vr_w2)   # every request is tier 0's
        res = both(*insert(args(value, psi, req, a0, b, 0, False, 0.4, 0.0, 2.0, 0.1), more),
                   label=f"state feedback, vr_on {vr_on}")
        first[vr_on] = res[1][0]
    for vr_on, exc in ((1, 0.0), (2, 1.0)):
        eps = (mu0 + branch * decay * exc) / lam_bar - 1.0
        static = both(*insert(args(value, psi, req, a0 + eps * w + eps * eps * w2, b, 0, False, 0.4, 0.0, 2.0, 0.1),
                              extra(req["row"].size)), label=f"static rule with the A of vr_on {vr_on}")
        assert first[vr_on] == pytest.approx(static[1][0], rel=1e-12, abs=0.0)
    assert abs(first[1] - first[2]) > 1e-6 * abs(first[1])


def test_a_constant_schedule_is_the_static_rule_and_a_request_is_quoted_with_its_slots_coefficients():
    value, psi = market(vol=0.5, seed=8)
    req = requests(300, 9)
    n = req["row"].size
    a1, a2 = np.eye(D) * 2e-3, np.eye(D) * 5e-3
    b = np.full(D, 0.01)
    base = args(value, psi, req, a1, b, 0, False, 0.4, 0.0, 2.0, 0.1, limit=20.0)
    static = both(*insert(base, extra(n)), label="static rule")
    n_rows = value.shape[0]
    const = both(*insert(base, _set(extra(n), ab_rows=100, ab_a=np.repeat(a1[None], n_rows // 100 + 1, 0),
                                    ab_b=np.repeat(b[None], n_rows // 100 + 1, 0))), label="constant schedule")
    for x, y in zip(static, const):
        assert np.array_equal(np.asarray(x), np.asarray(y))
    r0 = int(req["row"][0])                                              # the first request: q = 0
    sched_a = np.repeat(a1[None], n_rows, 0)
    sched_a[r0:] = a2
    switched = both(*insert(base, _set(extra(n), ab_rows=1, ab_a=sched_a, ab_b=np.repeat(b[None], n_rows, 0))),
                    label="schedule that switches to A2")
    with_a2 = both(*insert(args(value, psi, req, a2, b, 0, False, 0.4, 0.0, 2.0, 0.1, limit=20.0), extra(n)),
                   label="static rule with A2")
    assert switched[1][0] == with_a2[1][0] != static[1][0]


def test_linear_value_tables_quote_as_the_rule_they_encode_and_hedges_trade_the_tabulated_speed():
    value, psi = market(vol=0.0, seed=10)
    req = requests(300, 11)
    n = req["row"].size
    b = np.linspace(-0.02, 0.03, D)
    q0, dq, nq = -200.0, 1.0, 401
    grid = q0 + dq * np.arange(nq)
    v = -(b[:, None] * grid[None, :])[:, :, None]                       # V_i(q) = -b_i q, one impact node
    zero = np.zeros_like(v)
    one_node = dict(nv_q0=q0, nv_dq=dq, nv_x0=np.zeros(D), nv_dx=np.ones(D), nv_nx=np.ones(D, np.int64))
    base = args(value, psi, req, np.zeros((D, D)), b, 0, False, 0.4, 0.0, 2.0, 0.1)
    static = both(*insert(base, extra(n)), label="static rule")
    tables = both(*insert(base, _set(extra(n), nv_on=True, nv_v=v, nv_u=zero, **one_node)), label="linear tables")
    assert np.allclose(tables[1], static[1], rtol=1e-12, atol=1e-12)      # the same quotes
    assert np.array_equal(tables[0], static[0])
    quiet = requests(5, 12)
    quiet["u"][:] = 1.0                                                  # never hit
    speed = np.zeros_like(v)
    speed[0] = 0.5                                                       # buy 0.5 M of EUR a second
    res = both(*insert(args(value, psi, quiet, np.zeros((D, D)), np.zeros(D), 0, False, 0.4, 0.0, 2.0, 0.1),
                       _set(extra(5), nv_on=True, nv_v=zero, nv_u=speed, **one_node)), label="tabulated speed")
    n_hedges = (value.shape[0] - 1) // 10 + 1
    assert res[11][0] == pytest.approx(0.5 * n_hedges, rel=1e-12) and np.allclose(res[11][1:], 0.0)
    assert res[10] == pytest.approx(0.5 * n_hedges, rel=1e-12)


def test_under_the_fair_protocol_a_request_is_quoted_and_given_its_tolerance_by_the_joint_optimum():
    from g10desk.lastlook_hjb import N_R, best_quote
    value, psi = market(vol=0.5, seed=12)
    req = requests(300, 13)
    n = req["row"].size
    w = np.zeros((6, N_R))
    w[0] = -0.5 * np.linspace(0.0, 1.0, N_R)                             # tier 0's reputation value
    m, nu = np.full(n, -0.05), np.full(n, 0.12)
    base = args(value, psi, req, np.zeros((D, D)), np.zeros(D), 0, True, 0.4, 0.0, 2.0, 0.1)
    more = _set(extra(n, ll_mode=2, rep_rho=0.01, rep_g=0.1), ll_opt=True, ll_w=w, ll_m=m, ll_nu=nu)
    res = both(*insert(base, more), label="joint optimum")
    j = -0.5 * 0.01                                                      # W(R_rej) - W(R) at R = 0
    d, e, v = best_quote(0.0, 2.0, 0.1, j, req["z"][0], -0.05, 0.12)     # shadow price 0 plus mu = 0.1
    assert res[1][0] == pytest.approx(d, rel=1e-12)
    assert g10core.best_quote(0.0, 2.0, 0.1, j, req["z"][0], -0.05, 0.12) == (d, e, v)
    plain = both(*insert(base, extra(n, ll_mode=2, rep_rho=0.01, rep_g=0.1)), label="Lambert W quote")
    assert res[1][0] != plain[1][0]


def test_the_neutral_tail_is_every_feature_off():
    from g10desk.sim2 import neutral_tail
    value, psi = market(vol=0.5, seed=22)
    req = requests(200, 23)
    n = req["row"].size
    base = args(value, psi, req, np.eye(D) * 2e-3, np.full(D, 0.01), 0, True, 0.4, 0.0, 2.0, 0.1, limit=20.0)
    more = extra(n)
    tail = neutral_tail(n, 6)
    assert len(more) - EXTRA_NAMES.index("sig_on") == len(tail)
    full = both(*insert(base, more), label="extra()")
    cut = both(*insert(base, more[:EXTRA_NAMES.index("sig_on")] + tail), label="neutral_tail()")
    for x, y in zip(full, cut):
        assert np.array_equal(np.asarray(x), np.asarray(y))


def test_filtered_flow_hedging_trades_the_filters_impulse_response_to_one_fill():
    """F9, F7: a tier-0 client buys 5 M EUR at row 15; EUR's signal jumps by gain x 5, decays at br_decay a second, and
    each hedge (every 10 rows, 1 s) buys br_cs x signal x 1 s."""
    value, psi = market()
    req = dict(row=np.array([15], np.int64), pair=np.array([EURUSD]), side=np.array([1], np.int64),
               z=np.array([5.0]), u=np.array([0.0]))
    base = args(value, psi, req, np.zeros((D, D)), np.zeros(D), 0, False, 0.4, 0.0, 2.0, 0.1)
    gain, decay = 0.3, 0.05
    res = both(*insert(base, _set(extra(1), **_filter(gain=gain, decay=decay, cs=1.0))), label="impulse response")
    assert res[0][0] == 1
    rows = np.arange(0, value.shape[0], 10)
    rows = rows[rows >= 15]
    expected = (gain * 5.0 * np.exp(-decay * 0.1) ** (rows - 15)).sum()
    assert res[10] == pytest.approx(expected, rel=1e-10)
    assert res[11][EUR] == pytest.approx(-5.0 + expected, rel=1e-10)


def test_the_filters_drift_and_the_inventory_and_constant_terms():
    """With no fills the signal follows its drift towards gain x drift / decay; with only the inventory and constant
    terms each hedge moves q by c0 + cq q, so q tends to -c0 / cq."""
    value, psi = market()
    quiet = dict(row=np.array([5], np.int64), pair=np.array([EURUSD]), side=np.array([1], np.int64),
                 z=np.array([1.0]), u=np.array([1.0]))                  # never hit
    base = args(value, psi, quiet, np.zeros((D, D)), np.zeros(D), 0, False, 0.4, 0.0, 2.0, 0.1)
    gain, decay, drift = 0.5, 0.02, 0.8
    res = both(*insert(base, _set(extra(1), **_filter(gain=gain, decay=decay, drift=drift, cs=1.0))), label="drift")
    rows = np.arange(0, value.shape[0], 10)
    expected = (gain * drift / decay * (1.0 - np.exp(-decay * 0.1) ** rows)).sum()
    assert res[10] == pytest.approx(expected, rel=1e-10)
    res = both(*insert(base, _set(extra(1), **_filter(cq=-0.1, c0=1.0))), label="inventory and constant terms")
    assert res[11][EUR] == pytest.approx(10.0 * (1.0 - 0.9 ** rows.size), rel=1e-12)
    assert np.allclose(res[11][1:], 0.0)


def test_a_network_with_zero_actions_is_the_base_rule_and_its_actions_move_the_quote_as_c11s_residuals():
    """F11: zero actions quote as the base rule, bit for bit; actions (0.3, 0.4) quote the first request as the base
    rule with A and B scaled by exp(0.4) and the markup raised by 0.3 times the pair's spread scale (2 here)."""
    value, psi = market(vol=0.5, seed=14)
    req = requests(300, 15)
    n = req["row"].size
    a, b = np.eye(D) * 2e-3, np.full(D, 0.01)
    base = args(value, psi, req, a, b, 0, True, 0.4, 0.0, 2.0, 0.1, limit=20.0)
    plain = both(*insert(base, extra(n)), label="no network")
    kw, _ = _rl(n, _rl_par())
    zero = both(*insert(base, _set(extra(n), **kw)), label="zero actions")
    for x, y in zip(plain, zero):
        assert np.array_equal(np.asarray(x), np.asarray(y))
    kw, _ = _rl(n, _rl_par(0.3, 0.4), pscale=np.full(n, 2.0))
    moved = both(*insert(base, _set(extra(n), **kw)), label="actions (0.3, 0.4)")
    scaled = list(args(value, psi, req, a * np.exp(0.4), b * np.exp(0.4), 0, True, 0.4, 0.0, 2.0, 0.1, limit=20.0))
    scaled[11] = np.full(n, 0.1 + 0.3 * 2.0)                            # mu plus the offset times the spread scale
    ref = both(*insert(tuple(scaled), extra(n)), label="the rule it should equal")
    assert moved[1][0] == pytest.approx(ref[1][0], rel=1e-12)
    assert moved[1][0] != plain[1][0]


def test_the_network_logs_its_states_draws_and_reward_parts():
    value, psi = market(vol=0.5, seed=16)
    req = requests(200, 17)
    n = req["row"].size
    base = args(value, psi, req, np.eye(D) * 2e-3, np.full(D, 0.01), 0, False, 0.4, 0.0, 2.0, 0.1, limit=20.0)
    eps = np.random.default_rng(18).standard_normal((n, 2))
    kw, logs = _rl(n, _rl_par(0.2, -0.3), eps=eps, log=True, sigma=np.eye(D) * 0.01)
    res = both(*insert(base, _set(extra(n), **kw)), label="logging")
    std = np.exp(hsn.log_std_of(_rl_par()))
    assert logs["rl_dec"].all()
    assert np.allclose(logs["rl_act"], np.array([0.2, -0.3]) + std * eps, rtol=0.0, atol=1e-12)   # unclipped draws
    assert np.array_equal(logs["rl_cum"][0], [0.0, 0.0])                # nothing traded and no risk before the first
    assert np.all(np.diff(logs["rl_cum"][:, 1]) >= 0.0)
    assert logs["rl_end"][0] == res[6] + res[7] - res[8] - res[9]       # the run's total P&L
    assert logs["rl_end"][1] >= logs["rl_cum"][-1, 1] > 0.0
    t = req["row"] * 0.1
    ch = np.where(req["side"] > 0, 0, 1)                                # every request is tier 0's
    for k in (n // 2, n - 1):
        same = np.nonzero(ch[:k] == ch[k])[0][-hsn.L:]                 # the channel's last L arrivals before k
        gaps = logs["rl_gaps"][k, ch[k]]
        assert np.allclose(np.sort(gaps[np.isfinite(gaps)]), np.sort(t[k] - t[same]), rtol=0.0, atol=1e-9)
        assert np.isinf(logs["rl_gaps"][k, 2:]).all()                  # no other tier's channel has arrivals
        sc = logs["rl_sc"][k]
        assert sc[0] == req["side"][k] and sc[1] == pytest.approx(np.log(req["z"][k]))
        assert sc[3] == pytest.approx(0.1) and sc[5] == pytest.approx(req["row"][k] / value.shape[0])
        assert sc[6] == 1.0 and sc[7:].sum() == 0.0


def test_the_risk_integral_of_a_held_position():
    """One fill leaves the desk short 5 M EUR, never hedged (mode 1, no limit), on a still market: the integral of
    q' Sigma q dt is 25 Sigma_EUR,EUR times the time it is held."""
    value, psi = market()
    req = dict(row=np.array([100], np.int64), pair=np.array([EURUSD]), side=np.array([1], np.int64),
               z=np.array([5.0]), u=np.array([0.0]))
    base = args(value, psi, req, np.zeros((D, D)), np.zeros(D), 1, False, 0.4, 0.0, 2.0, 0.1)
    kw, logs = _rl(1, _rl_par(), sigma=np.eye(D) * 0.02)
    res = both(*insert(base, _set(extra(1), **kw)), label="risk integral")
    assert res[11][EUR] == -5.0
    assert logs["rl_end"][1] == pytest.approx(25.0 * 0.02 * 0.1 * (value.shape[0] - 100), rel=1e-12)


def test_a_micro_price_shift_moves_the_quote_but_not_the_last_look_reference():
    """Each request is quoted around its mid moved by 0.7 bp; a symmetric last look with zero tolerance on a still
    market accepts every fill, so it measures the move from the unmoved mid."""
    value, psi = market()
    req = requests(100, 19)
    req["u"][:] = 0.0                                                   # every quote is hit
    n = req["row"].size
    base = args(value, psi, req, np.zeros((D, D)), np.zeros(D), 1, True, 0.0, 0.0, 2.0, 0.1)
    res = both(*insert(base, _set(extra(n), ref_on=True, ref_shift=np.full(n, 0.7))), label="micro-price shift")
    assert (res[0] == 1).all()
    s, dl = req["side"], res[1]
    assert np.allclose(res[3] / req["z"], s * ((1 + 0.7e-4) * (1 + s * dl * 1e-4) - 1) * 1e4, rtol=1e-9, atol=1e-9)
    plain = both(*insert(base, extra(n)), label="no shift")
    assert np.array_equal(plain[1], dl) and not np.allclose(plain[3], res[3])


def test_a_coefficient_schedule_keeps_its_b_path_under_the_own_flow_signal():
    """With the own-flow signal on and no adverse moves to signal, a schedule whose B changes through the day quotes
    and hedges as the schedule alone: the signal adjusts the scheduled B, not the first slot's."""
    value, psi = market(vol=0.5, seed=20)
    req = requests(300, 21)
    n, n_rows = req["row"].size, value.shape[0]
    a = np.eye(D) * 2e-3
    base = list(args(value, psi, req, a, np.zeros(D), 0, False, 0.4, 0.0, 2.0, 0.1, limit=20.0))
    base[11] = np.zeros(n)                                              # no expected adverse moves
    slots = n_rows // 100 + 1
    sched = dict(ab_rows=100, ab_a=np.repeat(a[None], slots, 0), ab_b=np.linspace(-0.05, 0.05, slots)[:, None] * np.ones(D))
    alone = both(*insert(tuple(base), _set(extra(n), **sched)), label="schedule alone")
    sig = _set(extra(n), sig_on=True, sig_h=60.0, sig_k=np.eye(D) * 50.0, **sched)
    with_signal = both(*insert(tuple(base), sig), label="schedule and signal")
    for x, y in zip(alone, with_signal):
        assert np.array_equal(np.asarray(x), np.asarray(y))


# ---- group (b): random scenarios --------------------------------------------------------------------------------------

def rough2(seed, mode=0, ll_mode=2, d=D, n_rows=5_000, n_req=700, n_tiers=6, n_clients=12, hold=3, lat=2, hedge_every=10,
           snap_every=100, limit=20.0, sched_rows=None, ill=False, off=(), vr_on=None, vr_asym=False, use=(),
           ab_rows=None, n_slots=None, nv_nx=None, br_rows=None, rl_log=True, rl_greedy=False):
    """The keyword arguments of one random run2 with every feature on, unless named in `off`: a random market and flow
    with every per-request input different (so any index mix-up shows), some requests past the last row (never
    processed), alpha_d low enough to use the large-argument branch of the Lambert W, a dense positive-definite risk
    matrix, half-spreads that vary by row and currency, Obizhaeva-Wang impact in every currency, last look on 70% of the
    requests with tolerances that reject often, reputation and win-ratio gates that thin the flow of several tiers
    together, the transient-impact policy terms, client learning with the externalisation gate (fills mature within the
    run), Hawkes-memory quoting on a grid that the flow multiplier leaves on both sides, hit-ratio targeting and, in
    mode 3, a random sparse schedule. All the random draws are made whatever `off` says, so switching a feature off
    changes that feature only. ill: an ill-conditioned risk matrix and a tiny impact coefficient, so that the hedge
    coordinate descent mostly runs into its 50-sweep cap (use it with off=("impact",): kappa / 2 tames the curvature).
    The Volterra-Riccati rule ("vr") reads the memory, so it acts only with "memory" on (as the gate needs learning):
    its mode vr_on is drawn from {1, 2} unless given (0: off, the memory quotes from its grid), and its responses
    (first and second order, for A and for B) are random, scaled so that A stays positive definite whatever the flow
    does: at most 40% of the smallest eigenvalue of the base A = a_grid[0] from the first-order terms and 40% from the
    second-order ones, at the largest deviation of each tier's intensity ratio that its requests can produce. They are
    symmetric in the two currency indices unless vr_asym (then a swapped index shows); the second-order ones are never
    symmetric in the two tiers. Switched off they are zeros, as desk.simulate passes them.
    The last-look optimum ("ll_opt", F5) is a feature like the others: each tier's reputation value on a grid of 2 to 81
    nodes (falling with the score, with noise), and each request's latency-mark mean and s.d.; it acts in the requests
    with last look under ll_mode 2. Two more rules are left out unless named in `use`, because each overrides or
    replaces what the features above set: "schedule" (F1) sets A and B from a schedule at the start of every row,
    which the memory's grid and the Volterra-Riccati rule then overwrite whole (so use it with off=("memory",)):
    ab_rows rows a slot (drawn from 20 to 89 unless given), n_slots slots (enough for 60% of the run unless given, so
    that the schedule ends and its last slot is held), each a random multiple of the base A (with an asymmetric
    ripple) and a shift of B; "tables" (F6) replaces A and B in the quotes and in the mode-0 hedge by per-currency
    value and speed tables on one inventory grid that the run's positions overrun on one side or both, with impact
    grids of 1 to 11 nodes (nv_nx forces them), values linear or curved in the inventory, some with noise, some
    without, speeds of both signs and zero, and NaN beyond each currency's own impact nodes (which must not be read).
    The groups of inputs of the F-features come from generators of their own, so that they do not depend on the other
    arguments.
    The network ("rl", F11) and the micro-price shift ("ref") are features like the others: the network's parameters are
    the initial ones plus noise, its log standard deviation drawn so that the actions are clipped now and then, its draws
    standard normal (rl_greedy: zeros, the mean action), and with rl_log (default) the five log arrays are n requests
    long; all six output arrays start at SENTINEL (the log ones as float64, rl_dec False), and a third rule is left out
    unless named in `use`: "br" (F9, F7: filtered-flow hedging, which replaces mode 0's optimal hedge and the tables'
    speeds): tables of br_rows rows (drawn so that the run's hedges sometimes outrun them), a negative inventory term,
    a filter whose decay is zero in some currencies and whose drift is zero in others, and tier weights of both signs."""
    rng = np.random.default_rng(seed)
    assert set(use) <= set(RULES)
    on = lambda feature: feature not in off
    value = np.exp(np.cumsum(rng.normal(0, 0.6e-4, (n_rows, d)), axis=0)) * np.linspace(0.5, 1.5, d)
    psi = rng.uniform(0.01, 0.2, (n_rows, d))
    if d == D:
        pair_base, pair_quote = PAIR_BASE, PAIR_QUOTE
    else:                                               # a small universe: each currency against USD both ways, three crosses
        pair_base = np.array([*range(d), *[-1] * d, 0, 1, 0], np.int64)
        pair_quote = np.array([*[-1] * d, *range(d), 1, 2, d - 1], np.int64)
    n_pairs = pair_base.size
    row = np.sort(rng.integers(0, n_rows + 20, n_req)).astype(np.int64)
    pair = rng.integers(0, n_pairs, n_req).astype(np.int64)
    side = rng.choice([-1, 1], n_req).astype(np.int64)
    z = rng.choice([1.0, 5.0, 20.0, 50.0], n_req)
    u = rng.uniform(size=n_req)
    u_rep = rng.uniform(size=n_req)
    tier = rng.integers(0, n_tiers, n_req).astype(np.int64)
    alpha_d, beta_d = rng.uniform(-45, 3, n_req), rng.uniform(0.3, 3, n_req)
    alpha_t, beta_t = rng.uniform(-8, 0, n_req), rng.uniform(0.02, 0.5, n_req)
    mu = rng.uniform(0, 0.3, n_req)
    ll = rng.uniform(size=n_req) < 0.7
    tol = rng.uniform(0.05, 3, n_req)
    m = rng.normal(size=(d, d))
    a = (m @ m.T) * 2e-3 + np.eye(d) * 5e-3
    b = rng.normal(0, 0.05, d)
    eta = rng.uniform(0.01, 0.2, d)
    if ill:
        a, eta = (m @ m.T) * 1e-2 + np.eye(d) * 1e-7, np.full(d, 1e-7)
    kappa = rng.uniform(0.002, 0.012, d)
    rho_t, theta_p = rng.uniform(0.01, 0.5), rng.uniform(0.0, 0.6)
    rep_rho, rep_g = rng.uniform(0.05, 0.3), rng.uniform(1.0, 4.0)
    n_sched = n_rows // hedge_every + 1 if sched_rows is None else sched_rows
    sched = np.where(rng.uniform(size=(n_sched, d)) < 0.15, rng.normal(0, 15, (n_sched, d)), 0.0)
    b0, keff = rng.uniform(0.0, 0.5, d), rng.uniform(0.0, 0.01, d)
    client = rng.integers(0, n_clients, n_req).astype(np.int64)
    k_prior, w0 = rng.uniform(0.0, 0.5, n_clients), 20.0
    pair_vol = rng.uniform(0.02, 0.2, n_pairs)
    as_rows, as_sqrt = 30, np.sqrt(60.0)
    hk_decay = rng.uniform(0.02, 0.6, n_tiers) * (rng.uniform(size=n_tiers) < 0.8)
    hk_branch = rng.uniform(0.1, 0.7, n_tiers)
    hk_mu0 = rng.uniform(0.01, 0.2, n_tiers)
    hk_weight = rng.uniform(0.2, 1.5, n_tiers) * (rng.uniform(size=n_tiers) < 0.8)
    x_grid = np.array([-0.3, 0.0, 0.4, 1.0, 2.0])
    a_grid = np.stack([a * (1.0 + 0.4 * x) + 1e-3 * np.diag(rng.uniform(size=d)) for x in x_grid])
    b_grid = np.stack([b * (1.0 - 0.2 * x) + rng.normal(0, 0.01, d) for x in x_grid])
    wr_alpha = rng.uniform(0.02, 0.2, n_tiers) * (rng.uniform(size=n_tiers) < 0.7)
    wr_gmin, wr_ups = rng.uniform(0.2, 0.6, n_tiers), rng.uniform(5.0, 30.0, n_tiers)
    wr_r0, wr_init = rng.uniform(0.3, 0.7, n_tiers), rng.uniform(0.3, 0.9, n_tiers)
    hr_kappa = rng.uniform(0.5, 4.0, n_tiers) * (rng.uniform(size=n_tiers) < 0.7)
    hr_target = rng.uniform(0.2, 0.7, n_tiers)
    ms = rng.normal(size=(d, d))                        # drawn last, so the earlier draws match the 62-argument version
    sig_h, sig_k = rng.uniform(5.0, 120.0), ms @ ms.T * rng.uniform(20.0, 80.0)
    u_flip = rng.uniform(size=n_req)                    # and these after them, for the 65-argument version
    rd_rho = rng.uniform(1.0, 4.0, n_tiers) * (rng.uniform(size=n_tiers) < 0.5)
    rd_sref, flat = rng.uniform(0.01, 0.2), rng.uniform(size=n_tiers) < 0.3
    vr_pick = int(rng.integers(1, 3))                   # and these after those, for the 69-argument version
    vr_x, vr_y = rng.normal(size=(n_tiers, d, d)), rng.normal(size=(n_tiers, n_tiers, d, d))
    vr_xv, vr_yv = rng.normal(0, 0.05, (n_tiers, d)), rng.normal(0, 0.05, (n_tiers, n_tiers, d))
    # The largest deviation eps_t = lambda_t / lambar_t - 1 that tier t's requests can produce (all of them present, an
    # upper bound; the deviation is never below -1), so that the responses can be scaled to keep A positive definite.
    fade, lam_bar = np.exp(-hk_decay * 0.1), hk_mu0 / np.maximum(1.0 - hk_branch, 1e-12)
    cap = np.ones(n_tiers)
    for t in range(n_tiers):
        exc, last = 0.0, 0
        for r in row[(tier == t) & (row < n_rows)]:
            exc, last = exc * fade[t] ** (r - last) + 1.0, r
            cap[t] = max(cap[t], (hk_mu0[t] + hk_branch[t] * hk_decay[t] * exc) / lam_bar[t] - 1.0)
    lam_min = float(np.linalg.eigvalsh(a_grid[0]).min())

    def spectral(x, size):                              # each matrix of x (last two axes) at the spectral norm `size`
        return x * (size / np.linalg.norm(x, 2, axis=(-2, -1)))[..., None, None]

    vr_w = spectral(vr_x if vr_asym else (vr_x + vr_x.swapaxes(-1, -2)) / 2, 0.4 * lam_min / (n_tiers * cap))
    vr_w2 = spectral(vr_y if vr_asym else (vr_y + vr_y.swapaxes(-1, -2)) / 2,
                     0.4 * lam_min / (n_tiers ** 2 * np.outer(cap, cap)))
    vr_v, vr_v2 = vr_xv / (n_tiers * cap)[:, None], vr_yv / (n_tiers ** 2 * np.outer(cap, cap))[..., None]
    vr_mode = vr_pick if vr_on is None else vr_on
    if not (on("vr") and on("memory")) or vr_mode == 0:     # off, or without the memory it reads: zeros, as desk.simulate
        vr_mode, vr_w, vr_v, vr_w2, vr_v2 = 0, np.zeros_like(vr_w), np.zeros_like(vr_v), np.zeros_like(vr_w2), \
            np.zeros_like(vr_v2)
    # F1: the schedule of A and B (placeholders as desk._schedule_args gives them when off)
    rs = np.random.default_rng([seed, 11])
    rows_per = int(rs.integers(20, 90)) if ab_rows is None else ab_rows
    slots = max(1, (3 * n_rows) // (5 * rows_per)) if n_slots is None else n_slots
    sched_a = a_grid[0] * rs.uniform(0.5, 1.6, slots)[:, None, None] + 2e-4 * rs.normal(size=(slots, d, d))
    sched_b = b + rs.normal(0.0, 0.03, (slots, d))
    if "schedule" not in use:
        rows_per, sched_a, sched_b = 0, np.zeros((1, d, d)), np.zeros((1, d))
    # F6: the value and speed tables, one inventory grid for all, an impact grid for each currency (placeholders as
    # desk._table_args gives them when off)
    rt = np.random.default_rng([seed, 12])
    nq = int(rt.integers(12, 70))
    q_lo = -float(rt.uniform(20.0, 70.0))
    q_step = -q_lo * float(rt.uniform(1.2, 2.2)) / (nq - 1)
    nx_each = (rt.choice([1, 1, 2, 5, 11], d).astype(np.int64) if nv_nx is None
               else np.array(np.broadcast_to(np.asarray(nv_nx, np.int64), (d,))))
    nxm = int(nx_each.max())
    x_lo, x_step = -rt.uniform(0.2, 1.5, d), rt.uniform(0.1, 0.8, d)
    qg, xi = q_lo + q_step * np.arange(nq), np.arange(nxm)
    xg = x_lo[:, None] + x_step[:, None] * xi[None, :]
    slope, cross = rt.normal(0.0, 0.05, d), rt.normal(0.0, 0.01, d)
    curve = rt.uniform(1e-3, 4e-3, d) * (rt.uniform(size=d) < 0.6)
    noise = 0.1 * (rt.uniform(size=d) < 0.7)
    speed = rt.uniform(0.01, 0.08, d) * (rt.uniform(size=d) < 0.8)
    tab_v = (-(slope[:, None, None] * qg[None, :, None] + 0.5 * curve[:, None, None] * qg[None, :, None] ** 2
               + cross[:, None, None] * xg[:, None, :] * qg[None, :, None])
             + noise[:, None, None] * rt.normal(size=(d, nq, nxm)))
    tab_u = (-speed[:, None, None] * qg[None, :, None] * (1.0 + 0.3 * xi[None, None, :])
             + 0.1 * noise[:, None, None] * rt.normal(size=(d, nq, nxm)))
    for i in range(d):
        tab_v[i, :, nx_each[i]:] = np.nan                    # beyond a currency's own impact nodes: never read
        tab_u[i, :, nx_each[i]:] = np.nan
    if "tables" not in use:
        tab_v, tab_u, q_lo, q_step = np.zeros((d, 2, 1)), np.zeros((d, 2, 1)), 0.0, 1.0
        x_lo, x_step, nx_each = np.zeros(d), np.ones(d), np.ones(d, np.int64)
    # F5: each tier's reputation value, each request's latency mark (placeholders as desk._lastlook_args gives them)
    rl = np.random.default_rng([seed, 13])
    n_r = int(rl.integers(2, 82))
    rep_power = rl.uniform(0.7, 2.0, (n_tiers, 1))
    ll_w = (-rl.uniform(0.0, 3.0, (n_tiers, 1)) * np.linspace(0.0, 1.0, n_r)[None, :] ** rep_power
            + rl.normal(0.0, 0.02, (n_tiers, n_r)))
    ll_m, ll_nu = rl.normal(-0.04, 0.12, n_req), rl.uniform(0.03, 0.4, n_req)
    if not on("ll_opt"):
        ll_w, ll_m, ll_nu = np.zeros((n_tiers, 2)), np.zeros(n_req), np.ones(n_req)
    # F9, F7: filtered-flow hedging (placeholders as desk._broker_args gives them when off)
    rb = np.random.default_rng([seed, 14])
    n_hedges = n_rows // hedge_every + 1
    br_n = int(rb.integers(2, n_hedges + 60)) if br_rows is None else br_rows
    br_cs, br_cq, br_c0 = rb.normal(0.0, 0.3, (br_n, d)), -rb.uniform(0.01, 0.1, (br_n, d)), rb.normal(0.0, 0.02, (br_n, d))
    br_gain, br_decay = rb.uniform(0.01, 0.3, d), rb.uniform(0.0, 0.2, d) * (rb.uniform(size=d) < 0.7)   # some decay 0
    br_drift, br_w = rb.normal(0.0, 0.05, d) * (rb.uniform(size=d) < 0.6), rb.normal(0.0, 1.0, n_tiers)
    br_w = br_w * (rb.uniform(size=n_tiers) < 0.8)
    if "br" not in use:
        br_cs, br_cq, br_c0 = np.zeros((1, d)), np.zeros((1, d)), np.zeros((1, d))
        br_gain, br_decay, br_drift, br_w = np.zeros(d), np.zeros(d), np.zeros(d), np.zeros(n_tiers)
    # F11: the network's parameters (perturbed from the initial ones so that the actions vary, the log standard deviation
    # from 0.37 to 2 so that the clip to the action ranges bites), draws, risk matrix and spread scales, and the six
    # arrays run2 fills in place, at a sentinel (placeholders as desk._rl_args gives them when off)
    rn = np.random.default_rng([seed, 15])
    rl_par = hsn.pack(hsn.init_params(int(rn.integers(0, 1000)))) + rn.normal(0.0, rn.choice([0.05, 0.3]), hsn.n_params())
    rl_par[hsn.LOG_STD_IDX] = rn.uniform(-1.0, 0.7)
    rl_eps = np.zeros((n_req, 2)) if rl_greedy else rn.standard_normal((n_req, 2))
    rl_ms = rn.normal(size=(d, d))
    rl_sigma, rl_pscale = rl_ms @ rl_ms.T * 0.01 / d, rn.uniform(0.3, 3.0, n_req)
    logs = rl_log and on("rl")
    m = n_req if logs else 1
    rl_gaps, rl_sc = np.full((m, hsn.C, hsn.L), SENTINEL), np.full((m, hsn.N_SCALAR), SENTINEL)
    rl_act, rl_cum = np.full((m, 2), SENTINEL), np.full((m, 2), SENTINEL)
    rl_dec, rl_end = np.zeros(m, bool), np.full(2, SENTINEL)
    if not on("rl"):
        rl_par, rl_eps, rl_sigma, rl_pscale = np.zeros(hsn.n_params()), np.zeros((1, 2)), np.zeros((d, d)), np.zeros(1)
        rl_end = np.zeros(2)
    # the micro-price shift (placeholder as desk._ref_args gives it when off)
    ref_shift = np.random.default_rng([seed, 16]).normal(0.0, 0.5, n_req) if on("ref") else np.zeros(1)
    # the multi-currency impact-aware rule (placeholders as desk._lq_args gives them when off): H positive definite with
    # a dominant diagonal, the linear term's inventory part near -2 H, displacement terms of both signs
    rq = np.random.default_rng([seed, 17])
    mq_ = rq.normal(size=(d, d))
    lq_h = mq_ @ mq_.T * 2e-3 + np.diag(rq.uniform(0.02, 0.2, d))
    lq_qx, lq_cq = rq.normal(0.0, 0.3, (d, d)), -2.0 * lq_h + rq.normal(0.0, 1e-3, (d, d))
    lq_cx, lq_c0 = rq.normal(0.0, 0.5, (d, d)), rq.normal(0.0, 0.05, d)
    if "lq" not in use:
        lq_qx = lq_h = lq_cq = lq_cx = np.zeros((d, d))
        lq_c0 = np.zeros(d)
    # the risk layer (placeholders as desk._ro_args gives them when off; refused beside the memory, the signal and the
    # Volterra-Riccati rule, so use it with off=("memory", "signal", "vr")): a calibrated variance a row near the
    # market's, so the volatility multiplier moves on both sides of 1, a drawdown limit that trips during the run, event
    # windows of 2 to 3 and caps that bind in some currencies only
    ro_ = np.random.default_rng([seed, 18])
    ro_keep, ro_var = 0.5 ** (0.1 / ro_.uniform(30.0, 300.0)), ro_.uniform(0.05, 0.5, d)
    ro_vcap, ro_dd, ro_dmult = ro_.uniform(1.5, 3.0), ro_.uniform(5.0, 200.0), ro_.uniform(1.5, 3.0)
    ro_ev = np.ones(n_rows)
    for _ in range(3):
        ev_at = int(ro_.integers(0, max(n_rows, 1)))
        ro_ev[ev_at:ev_at + int(ro_.integers(200, 800))] = ro_.uniform(2.0, 3.0)
    ro_cap = ro_.uniform(5.0, 40.0, d) * (ro_.uniform(size=d) < 0.7)
    ro_ba = ro_.normal(0.0, 0.03, d)
    if "ro" not in use:
        ro_keep, ro_var, ro_vcap, ro_dd, ro_dmult = 1.0, np.ones(d), 1.0, 0.0, 1.0
        ro_ev, ro_cap, ro_ba = np.ones(1), np.zeros(d), np.zeros(d)
    if not on("readers"):
        rd_rho = np.zeros(n_tiers)
    if not on("flat"):
        flat = np.zeros(n_tiers, bool)
    if not on("impact"):
        kappa = np.zeros(d)
    if not on("last_look"):
        ll = np.zeros(n_req, bool)
    if not on("reputation"):
        rep_g = 0.0
    if not on("transient"):
        b0, keff = np.zeros(d), np.zeros(d)
    if not on("win_ratio"):
        wr_alpha = np.zeros(n_tiers)
    if not on("hit_ratio"):
        hr_kappa = np.zeros(n_tiers)
    return dict(value=value, psi=psi, row=row, pair=pair, side=side, z=z, u=u, u_rep=u_rep, tier=tier, alpha_d=alpha_d,
                beta_d=beta_d, alpha_t=alpha_t, beta_t=beta_t, mu=mu, ll=ll, tol=tol, pair_base=pair_base,
                pair_quote=pair_quote, a=a, b=b, eta=eta, skew=on("skew"), mode=mode, limit=limit,
                hedge_every=hedge_every, lat=lat, hold=hold, step_s=0.1, snap_every=snap_every, kappa=kappa, rho_t=rho_t,
                theta_p=theta_p, ll_mode=ll_mode, rep_rho=rep_rho, rep_g=rep_g, n_tiers=n_tiers, sched=sched, b0=b0,
                keff=keff, client=client, k_prior=k_prior, w0=w0, pair_vol=pair_vol, as_rows=as_rows, as_sqrt=as_sqrt,
                learn=on("learn"), ext_gate=on("learn") and on("gate"), hk_on=on("memory"), hk_decay=hk_decay,
                hk_branch=hk_branch, hk_mu0=hk_mu0, hk_weight=hk_weight, a_grid=a_grid, b_grid=b_grid, x_grid=x_grid,
                wr_alpha=wr_alpha, wr_gmin=wr_gmin, wr_ups=wr_ups, wr_r0=wr_r0, wr_init=wr_init, hr_kappa=hr_kappa,
                hr_target=hr_target, sig_on=on("signal"), sig_h=sig_h, sig_k=sig_k, u_flip=u_flip, rd_rho=rd_rho,
                rd_sref=rd_sref, flat=flat, vr_on=vr_mode, vr_w=vr_w, vr_v=vr_v, vr_w2=vr_w2, vr_v2=vr_v2,
                ab_rows=rows_per, ab_a=sched_a, ab_b=sched_b, nv_on="tables" in use, nv_v=tab_v, nv_u=tab_u, nv_q0=q_lo,
                nv_dq=q_step, nv_x0=x_lo, nv_dx=x_step, nv_nx=nx_each, ll_opt=on("ll_opt"), ll_w=ll_w, ll_m=ll_m,
                ll_nu=ll_nu, br_on="br" in use, br_cs=br_cs, br_cq=br_cq, br_c0=br_c0, br_gain=br_gain, br_decay=br_decay,
                br_drift=br_drift, br_w=br_w, rl_on=on("rl"), rl_par=rl_par, rl_eps=rl_eps, rl_sigma=rl_sigma,
                rl_pscale=rl_pscale, rl_log=logs, rl_gaps=rl_gaps, rl_sc=rl_sc, rl_act=rl_act, rl_cum=rl_cum,
                rl_dec=rl_dec, rl_end=rl_end, ref_on=on("ref"), ref_shift=ref_shift, lq_on="lq" in use, lq_qx=lq_qx,
                lq_h=lq_h, lq_cq=lq_cq, lq_cx=lq_cx, lq_c0=lq_c0, ro_on="ro" in use, ro_keep=ro_keep, ro_var=ro_var,
                ro_vcap=ro_vcap, ro_dd=ro_dd, ro_dmult=ro_dmult, ro_ev=ro_ev, ro_cap=ro_cap, ro_ba=ro_ba)


def positional(kw):
    """The arguments in numba's order; the output arrays (OUTPUTS) as copies, so that a call does not fill kw's."""
    return [kw[name].copy() if name in OUTPUTS else kw[name] for name in NAMES]


def test_argument_names_match_the_numba_run2():
    """Also a drift alarm: if sim2.run2 gains, loses or renames an argument, the C++ binding has to follow."""
    assert len(NAMES) == 126
    kw = rough2(1, n_rows=600, n_req=80)
    assert list(kw) == NAMES                     # rough2 builds the arguments in the numba order, by name
    ref = sim2.run2(*positional(kw))
    assert_agree(ref, g10core.run2(**kw))
    assert_agree(ref, g10core.run2(*positional(kw)))


def test_the_comparison_itself_sees_a_last_bit_difference_in_every_output():
    ref = both_kw(rough2(1, n_rows=600, n_req=80))
    assert len(ref) == len(KEYS) == 14
    for i, key in enumerate(KEYS):
        new = list(ref)
        if np.ndim(ref[i]) == 0:
            new[i] = float(np.nextafter(ref[i], np.inf))
        else:
            new[i] = ref[i].copy()
            last = new[i].flat[-1]
            new[i].flat[-1] = last + 1 if new[i].dtype.kind in "iu" else np.nextafter(last, np.inf)
        with pytest.raises(AssertionError, match=key):
            assert_agree(ref, new)


def test_the_comparison_ignores_the_sign_of_a_nan_and_nothing_else():
    neg_nan = np.array([0xFFF8000000000000], np.uint64).view(np.float64)[0]
    pos_nan = np.array([0x7FF8000000000000], np.uint64).view(np.float64)[0]
    x = np.array([1.0, neg_nan, 2.0, -0.0, np.inf])
    assert same_bits(x, np.array([1.0, pos_nan, 2.0, -0.0, np.inf]))                 # a NaN of the other sign
    assert not same_bits(x, np.array([1.0, 3.0, 2.0, -0.0, np.inf]))                 # a number where the NaN was
    assert not same_bits(x, np.array([neg_nan, 1.0, 2.0, -0.0, np.inf]))             # a NaN somewhere else
    assert not same_bits(x, np.array([1.0, neg_nan, np.nextafter(2.0, 3.0), -0.0, np.inf]))     # one bit of a number
    assert not same_bits(x, np.array([1.0, neg_nan, 2.0, 0.0, np.inf]))              # the sign of a zero
    assert not same_bits(np.array([1, 2], np.int8), np.array([1, 3], np.int8))       # integers: exact


@pytest.mark.parametrize("vr_on", [0, 1, 2])
@pytest.mark.parametrize("seed", [1, 2])
@pytest.mark.parametrize("ll_mode", [1, 2])
@pytest.mark.parametrize("mode", [0, 1, 2, 3])
def test_every_feature_on_together_agrees(mode, ll_mode, seed, vr_on):
    """vr_on 0: the memory quotes from its grid (the Volterra-Riccati rule off, as before it existed); 1 and 2: the rule
    in its two modes replaces the grid, with everything else on. (Under the fair protocol the last-look optimum is on
    as well, and its tolerance is about the markup, several bp in these scenarios: it rejects less than the fixed
    tolerances do, 12 to 22 fills of about 200.)"""
    res = both_kw(rough2(seed, mode=mode, ll_mode=ll_mode, vr_on=vr_on),
                  label=f"mode {mode}, last look {ll_mode}, vr_on {vr_on}")
    c = counts(res)
    assert c[0] > 50 and c[1] > 50 and c[2] > (10 if ll_mode == 2 else 20) and c[3] > 20   # misses, fills, rejects, absent
    assert res[10] > 0 and res[13] > 0 and np.any(res[12] != 0)             # hedged, walked the book, left a displacement


def only(feature):
    """`off` for a scenario in which one feature is on and the rest are neutral (the externalisation gate needs learning;
    the Volterra-Riccati rule needs the memory it reads and the skew that quotes with the A and B it sets)."""
    keep = {feature, *NEEDS.get(feature, ())}
    return tuple(f for f in FEATURES if f not in keep)


@pytest.mark.parametrize("mode", [0, 2])
@pytest.mark.parametrize("feature", FEATURES)
def test_each_feature_alone_agrees(feature, mode):
    res = both_kw(rough2(5, mode=mode, ll_mode=2, off=only(feature)), label=f"{feature} alone, mode {mode}")
    assert counts(res)[1] > 50 and res[10] > 0


@pytest.mark.parametrize("feature", FEATURES)
def test_every_feature_is_live_in_the_random_scenario(feature):
    """Switching one feature off changes the numba result, so agreement on the all-on scenario covers its code. (The
    externalisation gate only acts when the hedging mode is not back-to-back, hence mode 0.)"""
    ref = sim2.run2(*positional(rough2(1, mode=0, ll_mode=2)))
    off = sim2.run2(*positional(rough2(1, mode=0, ll_mode=2, off=(feature,))))
    differing = [key for key, x, y in zip(KEYS, ref, off) if np.asarray(x).tobytes() != np.asarray(y).tobytes()]
    assert differing, f"switching {feature} off changed nothing: the scenario does not exercise it"


SHAPES = [dict(d=4), dict(d=3, hedge_every=7, snap_every=37, hold=0, lat=0),
          dict(hold=10, lat=50, hedge_every=1, snap_every=1, n_rows=800, n_req=300),
          dict(n_tiers=2), dict(n_tiers=3, n_clients=3), dict(lat=0), dict(lat=1), dict(lat=3),
          dict(lat=10_000), dict(hedge_every=1, snap_every=1, n_rows=600, n_req=120),
          dict(hold=0), dict(sched_rows=7), dict(n_rows=1, n_req=5), dict(n_rows=0, n_req=5),
          dict(n_rows=500, n_req=0)]


@pytest.mark.parametrize("vr_on", [1, 2])
@pytest.mark.parametrize("mode", [0, 1, 2, 3])
@pytest.mark.parametrize("kw", SHAPES)
def test_other_shapes_cadences_and_latencies_agree(kw, mode, vr_on):
    """Other universe sizes, tier and client counts, hedge and snapshot cadences, hold and latency (0 and 1 take the
    ring buffer of displacements through its degenerate sizes; 10,000 is longer than the day), a schedule shorter than
    the day, and degenerate sizes (no rows, one row, no requests); the Volterra-Riccati rule in both its modes, whose
    responses take their shapes from d and n_tiers. (Without the last-look optimum, which costs thousands of erfc a
    quote and has the shapes test below.)"""
    both_kw(rough2(7, mode=mode, ll_mode=2, vr_on=vr_on, off=("ll_opt",), **kw), label=f"{kw}, vr_on {vr_on}")


@pytest.mark.parametrize("mode", [0, 2])
@pytest.mark.parametrize("kw", SHAPES)
def test_the_last_look_optimum_in_other_shapes_cadences_and_latencies_agrees(kw, mode):
    """The same shapes with everything on, the last-look optimum included: its reputation table takes the tier count,
    its marks the request count (none, a few, many)."""
    both_kw(rough2(7, mode=mode, ll_mode=2, **kw), label=str(kw))


@pytest.mark.parametrize("seed", [1, 2, 3])
def test_hedge_that_runs_into_the_sweep_cap_agrees(seed):
    """Same iteration count and stopping rule in the optimal hedge: here the 50-sweep cap, not the 1e-10 test, ends it."""
    res = both_kw(rough2(seed, mode=0, ll_mode=2, ill=True, off=("impact",)))
    assert res[10] > 0 and counts(res)[1] > 50


@pytest.mark.parametrize("seed", [1, 2])
@pytest.mark.parametrize("mode", [0, 1, 3])
def test_strong_impact_with_a_displacement_of_several_bp_agrees(seed, mode):
    kw = rough2(seed, mode=mode, ll_mode=2)
    kw["kappa"], kw["theta_p"] = kw["kappa"] * 10.0, 0.8                  # mostly permanent, so the displacement builds up
    res = both_kw(kw, label=f"strong impact, mode {mode}")
    assert np.abs(res[12]).max() > 2.0 and res[13] > 0


def test_edge_values_agree():
    """Extreme requests: zero-size ones (harmless unless the skew or the last-look optimum divides by the size), a huge
    size (also in the last-look optimum, whose bracket and bisection then stretch), a huge latency."""
    kw = rough2(3, mode=0, ll_mode=2, off=("skew", "ll_opt", "rl"))     # (the network takes the log of the size)
    kw["z"] = np.where(np.arange(kw["z"].size) % 7 == 0, 0.0, kw["z"])
    kw["z"] = np.where(np.arange(kw["z"].size) % 11 == 0, 5e4, kw["z"])
    both_kw(kw)
    kw["lat"] = 10_000
    both_kw(kw)
    big = rough2(3, mode=0, ll_mode=2, off=("skew",))                    # the last-look optimum with a huge size, no zero ones
    big["z"] = np.where(np.arange(big["z"].size) % 11 == 0, 5e4, big["z"])
    both_kw(big)


def with_(kw, **change):
    out = dict(kw)
    out.update(change)
    return out


VR_INPUTS = ("vr_w", "vr_v", "vr_w2", "vr_v2")


def vr_only(signal=False):
    """`off` for a scenario with the Volterra-Riccati rule, the memory it reads and the skew that quotes with it (see
    only) and, if asked, the own-flow signal, whose adjustment of B the rule's state feedback has to re-apply."""
    return tuple(f for f in only("vr") if not (signal and f == "signal"))


@pytest.mark.parametrize("signal", [False, True])
@pytest.mark.parametrize("vr_on", [1, 2])
@pytest.mark.parametrize("mode", [0, 1, 2, 3])
def test_volterra_riccati_rule_agrees_in_both_modes_with_and_without_the_signal(mode, vr_on, signal):
    """The rule in the pre-request mode (1) and in state feedback (2), with the memory it reads and the skew that quotes
    with it, in every hedging mode; with the own-flow signal on as well, where mode 2 has to apply the signal's
    adjustment of B again after every request. The responses move the quotes (zeroing them changes the numba result)."""
    kw = rough2(3, mode=mode, ll_mode=2, off=vr_only(signal), vr_on=vr_on)
    assert kw["vr_on"] == vr_on and kw["hk_on"] and kw["sig_on"] == signal
    res = both_kw(kw, label=f"mode {mode}, vr_on {vr_on}, signal {signal}")
    assert counts(res)[1] > 50 and res[10] > 0
    static = sim2.run2(*positional(with_(kw, **{name: np.zeros_like(kw[name]) for name in VR_INPUTS})))
    assert static[1].tobytes() != res[1].tobytes()


@pytest.mark.parametrize("signal", [False, True])
def test_the_two_volterra_riccati_modes_quote_differently(signal):
    """Mode 2 quotes a request from the memory that includes it, mode 1 from the memory before it."""
    one, two = (sim2.run2(*positional(rough2(3, mode=0, ll_mode=2, off=vr_only(signal), vr_on=m))) for m in (1, 2))
    assert one[1].tobytes() != two[1].tobytes()


@pytest.mark.parametrize("vr_on", [1, 2])
@pytest.mark.parametrize("name", VR_INPUTS)
def test_every_volterra_riccati_input_is_live(name, vr_on):
    """Each of the four response arrays alone, zeroed, changes the numba result: agreement covers all of them."""
    kw = rough2(3, mode=0, ll_mode=2, off=only("vr"), vr_on=vr_on)
    full = sim2.run2(*positional(kw))
    cut = sim2.run2(*positional(with_(kw, **{name: np.zeros_like(kw[name])})))
    assert full[1].tobytes() != cut[1].tobytes(), f"{name} does not move the quotes"


@pytest.mark.parametrize("vr_on", [1, 2])
@pytest.mark.parametrize("mode", [0, 2])
def test_volterra_riccati_responses_that_are_not_symmetric_agree(mode, vr_on):
    """A swapped currency or tier index in the responses is invisible when they are symmetric in it. Here the
    first-order ones are not symmetric in (i, j), the second-order ones in neither (i, j) nor the tier pair (t, s)."""
    kw = rough2(4, mode=mode, ll_mode=2, off=vr_only(True), vr_on=vr_on, vr_asym=True)
    assert not np.array_equal(kw["vr_w"], kw["vr_w"].swapaxes(-1, -2))
    assert not np.array_equal(kw["vr_w2"], kw["vr_w2"].swapaxes(0, 1))
    both_kw(kw, label=f"asymmetric responses, mode {mode}, vr_on {vr_on}")


@pytest.mark.parametrize("vr_on", [1, 2])
def test_volterra_riccati_tiers_without_memory_and_with_a_deviation_of_zero_agree(vr_on):
    """desk.vr_policy gives a tier without Hawkes flow decay, branching and immigration rate 0: its mean intensity is 0
    and _vr_set leaves its deviation at 0 (the `lam_bar > 0` guard). A tier with branching 0 has an intensity ratio of
    exactly 1, a deviation of exactly 0, and every product with it is skipped (`e2 != 0`). Tiers 0 and 1 here have no
    memory, tier 2 has no branching; their responses are not zero, the other tiers' move the quotes."""
    kw = rough2(5, mode=0, ll_mode=2, off=vr_only(True), vr_on=vr_on)
    mu0, branch, decay = kw["hk_mu0"].copy(), kw["hk_branch"].copy(), kw["hk_decay"].copy()
    mu0[:2], branch[:2], decay[:2] = 0.0, 0.0, 0.0
    branch[2], decay[2] = 0.0, max(decay[2], 0.1)
    kw = with_(kw, hk_mu0=mu0, hk_branch=branch, hk_decay=decay)
    assert np.all(kw["vr_w"][:3] != 0) and np.all(kw["vr_w2"][:3] != 0)
    res = both_kw(kw, label=f"tiers without memory, vr_on {vr_on}")
    assert counts(res)[1] > 50 and res[10] > 0
    static = sim2.run2(*positional(with_(kw, **{name: np.zeros_like(kw[name]) for name in VR_INPUTS})))
    assert static[1].tobytes() != res[1].tobytes()
    # The guard and the skip keep the entries they bypass out of the sums: put infinities and NaNs exactly there (the
    # first-order responses of tiers 0 and 1, every second-order response with tier 0, 1 or 2 in it) and nothing changes.
    # (Tier 2's first-order response is read: its deviation is 0, but 0 times a number is not skipped.)
    poisoned = {name: kw[name].copy() for name in VR_INPUTS}
    poisoned["vr_w"][:2], poisoned["vr_v"][:2] = np.inf, np.nan
    for index in (np.s_[:3], np.s_[:, :3]):
        poisoned["vr_w2"][index], poisoned["vr_v2"][index] = -np.inf, np.nan
    assert_agree(res, both_kw(with_(kw, **poisoned), label=f"poisoned responses, vr_on {vr_on}"),
                 label="poisoned responses vs finite ones:")


# ---- F1, F6, F5: the schedule of A and B, the value tables, the last-look optimum -----------------------------------------

def same_double(x, y):
    return np.float64(x).tobytes() == np.float64(y).tobytes()


@pytest.mark.parametrize("seed", [1, 2, 3])
def test_the_last_look_and_table_helpers_agree_with_numba_bit_for_bit(seed):
    """The pieces on their own, on random arguments, so that a difference in erfc, exp, the golden section or the
    bisection shows without a simulation around it: lastlook_hjb's best_quote (also at the ends of its range: logistic
    curves from alpha = -45 to +5, sizes from 1e-3 to 5e4, latency s.d. from 1e-3 to 5), best_eps, increment and
    _interp_r, and sim2._tab (both extrapolation modes, nodes anywhere in and around the grid, one impact node or many)."""
    from g10desk import lastlook_hjb as hjb
    rng = np.random.default_rng(seed)
    for _ in range(300):
        alpha, beta = rng.uniform(-45.0, 5.0), 10 ** rng.uniform(-1.3, 1.5)
        p, j = rng.normal(0.0, 0.5), -rng.uniform(0.0, 3.0) * (rng.uniform() < 0.8)
        z, m, nu = 10 ** rng.uniform(-3.0, 4.7), rng.normal(-0.05, 0.3), 10 ** rng.uniform(-3.0, 0.7)
        ref, new = hjb.best_quote(alpha, beta, p, j, z, m, nu), g10core.best_quote(alpha, beta, p, j, z, m, nu)
        assert all(same_double(x, y) for x, y in zip(ref, new)), ((alpha, beta, p, j, z, m, nu), ref, new)
        delta, eps = p + rng.normal(0.0, 4.0), abs(rng.normal(0.0, 0.6))
        assert same_double(hjb.best_eps(delta, p, j, z, m, nu), g10core.best_eps(delta, p, j, z, m, nu))
        assert same_double(hjb.increment(delta, eps, p, j, z, m, nu), g10core.increment(delta, eps, p, j, z, m, nu))
        w, r = np.sort(rng.normal(size=int(rng.integers(2, 90)))), rng.uniform(0.0, 1.0 + 1e-9)
        assert same_double(hjb._interp_r(w, r), g10core.interp_r(w, r))
        nq, nxm = int(rng.integers(2, 40)), int(rng.integers(1, 9))
        t, i, nx = rng.normal(size=(3, nq, nxm)), int(rng.integers(0, 3)), int(rng.integers(1, nxm + 1))
        q0, dq, x0, dx = rng.uniform(-50.0, 0.0), rng.uniform(0.3, 3.0), rng.uniform(-1.0, 0.0), rng.uniform(0.2, 1.5)
        q, x = q0 + dq * rng.uniform(-3.0, nq + 3.0), x0 + dx * rng.uniform(-2.0, nxm + 2.0)
        for extrap in (True, False):
            assert same_double(sim2._tab(t, i, q, x, q0, dq, x0, dx, nx, extrap),
                               g10core.tab(t, i, q, x, q0, dq, x0, dx, nx, extrap))
    for bad in (dict(nu=0.0), dict(z=0.0), dict(beta=0.0)):             # division by zero: the same error on both sides
        args_ = dict(alpha=0.0, beta=2.0, p=0.1, j=-0.1, z=5.0, m=-0.05, nu=0.1) | bad
        for fn in (hjb.best_quote, g10core.best_quote):
            with pytest.raises(ZeroDivisionError):
                fn(**args_)
    t = np.zeros((2, 5, 3))
    for fn in (sim2._tab, g10core.tab):
        with pytest.raises(ZeroDivisionError):
            fn(t, 0, 1.0, 0.0, 0.0, 0.0, 0.0, 1.0, 2, True)             # dq = 0
        with pytest.raises(ZeroDivisionError):
            fn(t, 0, 1.0, 0.0, 0.0, 1.0, 0.0, 0.0, 2, True)             # dx = 0 with an impact grid
        fn(t, 0, 1.0, 0.0, 0.0, 1.0, 0.0, 0.0, 1, True)                 # ... but not with one node: x is not used


def test_a_nan_state_in_a_table_lookup_is_refused_where_numba_would_index_out_of_bounds():
    t = np.zeros((2, 5, 3))
    with pytest.raises(ValueError):
        g10core.tab(t, 0, float("nan"), 0.0, 0.0, 1.0, 0.0, 1.0, 2, True)           # the inventory
    with pytest.raises(ValueError):
        g10core.tab(t, 0, 1.0, float("nan"), 0.0, 1.0, 0.0, 1.0, 2, True)           # the impact state
    assert g10core.tab(t, 0, 1.0, float("nan"), 0.0, 1.0, 0.0, 1.0, 1, True) == 0.0    # not read with one impact node
    with pytest.raises(ValueError):
        g10core.interp_r(np.zeros(5), float("nan"))
    kw = rough2(1, mode=0, ll_mode=2, n_rows=300, n_req=40, use=("tables",), nv_nx=2)
    with pytest.raises(ValueError):
        g10core.run2(**with_(kw, nv_q0=float("nan")))                               # in a run: a NaN inventory grid
    with pytest.raises(ValueError):
        g10core.run2(**with_(kw, nv_x0=np.full(D, np.nan)))                         # a NaN impact grid


def schedule_scenario(seed, mode, **kw):
    """The schedule of A and B on without the memory that would overwrite it, everything else on."""
    return rough2(seed, mode=mode, ll_mode=2, off=("memory",), use=("schedule",), **kw)


@pytest.mark.parametrize("seed", [1, 2])
@pytest.mark.parametrize("mode", [0, 1, 2, 3])
def test_the_schedule_of_a_and_b_agrees(mode, seed):
    """F1. Without the memory the schedule sets A and B at the start of every row (the own-flow signal, on here too,
    works from the schedule's first slot, as numba's b_sig does), and moves the quotes and the optimal hedge."""
    kw = schedule_scenario(seed, mode)
    assert kw["ab_rows"] > 0 and not kw["hk_on"] and kw["sig_on"] and kw["ab_a"].shape[0] > 1
    res = both_kw(kw, label=f"schedule, mode {mode}")
    assert counts(res)[1] > 50 and res[10] > 0
    static = sim2.run2(*positional(rough2(seed, mode=mode, ll_mode=2, off=("memory",))))
    assert static[1].tobytes() != res[1].tobytes()                      # the schedule moves the quotes


@pytest.mark.parametrize("kw", [dict(ab_rows=1), dict(ab_rows=7, n_slots=1), dict(ab_rows=10_000), dict(ab_rows=33, n_slots=2),
                                dict(ab_rows=50, n_slots=200), dict(ab_rows=500, n_slots=3), dict(d=4), dict(n_tiers=2),
                                dict(hold=0, lat=0, hedge_every=1, snap_every=1, n_rows=600, n_req=120),
                                dict(n_rows=1, n_req=5), dict(n_rows=0, n_req=5), dict(n_rows=500, n_req=0)])
@pytest.mark.parametrize("mode", [0, 2])
def test_the_schedule_in_other_cadences_and_shapes_agrees(kw, mode):
    """One row a slot, one slot (every row after the first slot's is the held last one), a slot longer than the run (the
    interpolation between a slot and itself), two slots, more slots than the run, a slot that ends on a row where
    nothing else does, other universe sizes, degenerate sizes."""
    both_kw(schedule_scenario(7, mode, **kw), label=str(kw))


@pytest.mark.parametrize("vr_on", [0, 1, 2])
def test_the_memory_overwrites_the_schedule_whole(vr_on):
    """With the memory on (its grid, or the Volterra-Riccati rule) the schedule has no effect at all: A and B are set
    whole from the memory in every row before anything reads them. Numba's results do not change when the schedule is
    switched on, and C++ agrees with both."""
    on = rough2(3, mode=0, ll_mode=2, vr_on=vr_on, use=("schedule",))
    off = rough2(3, mode=0, ll_mode=2, vr_on=vr_on)
    assert on["hk_on"] and on["ab_rows"] > 0 and off["ab_rows"] == 0
    assert_agree(both_kw(on, label=f"memory over schedule, vr_on {vr_on}"), sim2.run2(*positional(off)),
                 label="schedule on vs off, numba:")


@pytest.mark.parametrize("seed", [1, 2])
@pytest.mark.parametrize("ll_mode", [1, 2])
@pytest.mark.parametrize("mode", [0, 1, 2, 3])
def test_the_value_and_speed_tables_agree(mode, ll_mode, seed):
    """F6, beside every other feature: currencies with one impact node and with several, values linear or curved in the
    inventory, some with noise, speeds of both signs and zero, the grid overrun by the inventory on one side or both
    (the value tables' slope continues, the speed tables hold their edge). The tables replace A and B in the quotes
    (skew on) and, in mode 0, the optimal hedge by a hedge of the tabulated speed."""
    kw = rough2(seed, mode=mode, ll_mode=ll_mode, use=("tables",))
    assert kw["nv_on"] and kw["nv_nx"].max() > 1 and kw["nv_nx"].min() == 1
    res = both_kw(kw, label=f"tables, mode {mode}, last look {ll_mode}")
    assert counts(res)[1] > 50 and (mode != 0 or res[10] > 0)
    q = res[4]                                                          # the inventory snapshots
    top = kw["nv_q0"] + (kw["nv_v"].shape[1] - 1) * kw["nv_dq"]
    if mode in (0, 3):                                                  # (back-to-back keeps it at 0, the limit at 20)
        assert ((q < kw["nv_q0"]) | (q > top)).any()                    # the run leaves the grid
    off = sim2.run2(*positional(with_(kw, nv_on=False)))
    assert off[1].tobytes() != res[1].tobytes()                         # the tables move the quotes


@pytest.mark.parametrize("mode", [0, 2])
def test_the_tables_quote_only_with_the_skew_on_and_hedge_whatever_it_does(mode):
    """numba reads the tables in the quote under `skew and nv_on`, and in the mode-0 hedge under `nv_on and mode == 0`.
    With the skew off the quotes carry no inventory term, tables or not, and the mode-0 hedge still trades the tabulated
    speeds."""
    kw = rough2(2, mode=mode, ll_mode=2, off=("skew",), use=("tables",))
    res = both_kw(kw, label=f"tables, skew off, mode {mode}")
    off = sim2.run2(*positional(with_(kw, nv_on=False)))
    assert (off[10] != res[10]) == (mode == 0)                          # hedged differently, in mode 0 only


@pytest.mark.parametrize("nv_nx", [1, 2, 11])
@pytest.mark.parametrize("mode", [0, 3])
def test_value_tables_with_the_same_number_of_impact_nodes_in_every_currency_agree(mode, nv_nx):
    """One node (no dependence on the impact state), two (the smallest grid with a cell) and eleven for all currencies."""
    kw = rough2(4, mode=mode, ll_mode=2, use=("tables",), nv_nx=nv_nx)
    assert np.all(kw["nv_nx"] == nv_nx) and kw["nv_v"].shape[2] == nv_nx
    res = both_kw(kw, label=f"tables with {nv_nx} impact nodes, mode {mode}")
    assert counts(res)[1] > 50


@pytest.mark.parametrize("kw", [dict(d=4), dict(d=3, hedge_every=7, snap_every=37, hold=0, lat=0),
                                dict(n_tiers=2), dict(n_tiers=3, n_clients=3),
                                dict(hedge_every=1, snap_every=1, n_rows=600, n_req=120),
                                dict(n_rows=1, n_req=5), dict(n_rows=0, n_req=5), dict(n_rows=500, n_req=0)])
@pytest.mark.parametrize("mode", [0, 1, 2, 3])
def test_value_tables_in_other_shapes_agree(kw, mode):
    both_kw(rough2(7, mode=mode, ll_mode=2, use=("tables",), **kw), label=str(kw))


@pytest.mark.parametrize("seed", [1, 2])
@pytest.mark.parametrize("mode", [0, 2])
def test_the_last_look_optimum_quotes_and_tolerances_agree_and_move_the_result(mode, seed):
    """F5, among everything else: under the fair protocol each last-look request is quoted, and given its tolerance, by
    the joint optimum. Not under the symmetric one (ll_mode 1), where the tolerance copy equals tol and the quote is
    the Lambert-W one: numba's results are those of the run without the optimum."""
    kw = rough2(seed, mode=mode, ll_mode=2)
    assert kw["ll_opt"]
    res = both_kw(kw, label=f"last-look optimum, mode {mode}")
    assert counts(res)[2] > 5
    plain = sim2.run2(*positional(with_(kw, ll_opt=False)))
    assert plain[1].tobytes() != res[1].tobytes() and plain[0].tobytes() != res[0].tobytes()
    symmetric = rough2(seed, mode=mode, ll_mode=1)
    assert_agree(both_kw(symmetric, label="symmetric protocol"), sim2.run2(*positional(with_(symmetric, ll_opt=False))),
                 label="ll_opt on vs off under ll_mode 1, numba:")


def test_the_last_look_optimum_leaves_the_client_learning_prior_weight_alone():
    """The reputation value W(R) lives in a variable of its own (w_r); until the third batch of arguments it was assigned
    to w0, the client-learning prior weight, and reputation values of zero (W(0) = 0, as the solver's are) then made
    _client_mu divide 0 by 0 + 0 for a client with no markout yet. Now such a run goes on, with learning and the
    externalisation gate on, and the two loops agree."""
    kw = rough2(2, mode=0, ll_mode=2, n_rows=2_000, n_req=300)
    assert kw["learn"] and kw["ext_gate"] and kw["ll_opt"] and kw["w0"] > 0
    zero = with_(kw, ll_w=np.zeros_like(kw["ll_w"]))
    both_kw(zero, label="reputation values of zero, client learning on")
    sim2.run2(*positional(zero))                        # (no ZeroDivisionError)


@pytest.mark.parametrize("rep_rho, rep_g", [(0.0, 2.0), (1.0, 2.0), (0.5, 0.0), (1.0, 0.0), (0.02, 4.0)])
@pytest.mark.parametrize("n_r", [2, 3, 81])
def test_the_last_look_optimum_with_extreme_reputation_tables_and_scores_agree(n_r, rep_rho, rep_g):
    """Two to 81 reputation nodes; a score that never moves (rho 0), jumps to 1 and back (rho 1: the interpolation at
    the end of the table), or does not move because there is no feedback (g 0). (The tables are offset by 0.01: with
    W(0) = 0, as the solver's are, client learning, which is on here, would meet the prior weight w0 = 0 that the
    last-look optimum leaves behind, and divide by zero; test_the_last_look_optimum_overwrites_the_prior_weight... does.)"""
    kw = rough2(5, mode=0, ll_mode=2, n_rows=3_000, n_req=400)
    rng = np.random.default_rng(n_r)
    w = 0.01 - rng.uniform(0.0, 3.0, (6, 1)) * np.linspace(0.0, 1.0, n_r)[None, :] ** 1.3
    res = both_kw(with_(kw, ll_w=w, rep_rho=rep_rho, rep_g=rep_g), label=f"{n_r} nodes, rho {rep_rho}, g {rep_g}")
    assert counts(res)[1] > 20


@pytest.mark.parametrize("name, change", [
    ("a tiny latency s.d.", lambda kw: dict(ll_nu=np.full(kw["z"].size, 1e-3))),
    ("a large latency s.d.", lambda kw: dict(ll_nu=np.full(kw["z"].size, 5.0))),
    ("a latency mark far against the desk", lambda kw: dict(ll_m=np.full(kw["z"].size, -3.0))),
    ("a latency mark far in its favour", lambda kw: dict(ll_m=np.full(kw["z"].size, 3.0))),
    ("a very large value of rejection", lambda kw: dict(ll_w=kw["ll_w"] * 500.0)),
    ("a positive value of rejection (J > 0)", lambda kw: dict(ll_w=-kw["ll_w"])),
])
def test_the_last_look_optimum_with_extreme_marks_agrees(name, change):
    kw = rough2(6, mode=0, ll_mode=2, n_rows=3_000, n_req=400)
    both_kw(with_(kw, **change(kw)), label=name)


@pytest.mark.parametrize("name, change", [
    ("ab_a that is not (n_slots, d, d) (schedule on)", lambda kw: dict(ab_a=kw["ab_a"][:, :4])),
    ("ab_a with a dimension fewer", lambda kw: dict(ab_a=kw["ab_a"][0])),
    ("ab_a without a slot", lambda kw: dict(ab_a=kw["ab_a"][:0], ab_b=kw["ab_b"][:0])),
    ("ab_b with a slot fewer than ab_a", lambda kw: dict(ab_b=kw["ab_b"][:-1])),
    ("ab_b of the wrong width", lambda kw: dict(ab_b=kw["ab_b"][:, :4])),
    ("nv_v that is not (d, nq, nx) (tables on)", lambda kw: dict(nv_v=kw["nv_v"][:4])),
    ("nv_v with a dimension fewer", lambda kw: dict(nv_v=kw["nv_v"][0])),
    ("nv_u that is not (d, nq, nx)", lambda kw: dict(nv_u=kw["nv_u"][:, :, :, None])),
    ("nv_u with a currency fewer", lambda kw: dict(nv_u=kw["nv_u"][:-1])),
    ("tables with one inventory node", lambda kw: dict(nv_v=kw["nv_v"][:, :1], nv_u=kw["nv_u"][:, :1])),
    ("nv_u with one inventory node", lambda kw: dict(nv_u=kw["nv_u"][:, :1])),
    ("tables narrower than the largest nv_nx", lambda kw: dict(nv_v=kw["nv_v"][:, :, :1], nv_u=kw["nv_u"][:, :, :1])),
    ("nv_u narrower than the largest nv_nx", lambda kw: dict(nv_u=kw["nv_u"][:, :, :1])),
    ("nv_nx beyond the tables", lambda kw: dict(nv_nx=kw["nv_nx"] + 20)),
    ("nv_nx of zero", lambda kw: dict(nv_nx=np.where(np.arange(D) == 3, 0, kw["nv_nx"]))),
    ("nv_nx negative", lambda kw: dict(nv_nx=np.where(np.arange(D) == 3, -1, kw["nv_nx"]))),
    ("nv_nx of the wrong length", lambda kw: dict(nv_nx=kw["nv_nx"][:4])),
    ("nv_x0 of the wrong length", lambda kw: dict(nv_x0=kw["nv_x0"][:4])),
    ("nv_dx of the wrong length", lambda kw: dict(nv_dx=kw["nv_dx"][:4])),
    ("ll_w with a tier fewer (ll_opt on)", lambda kw: dict(ll_w=kw["ll_w"][:3])),
    ("ll_w with a dimension fewer", lambda kw: dict(ll_w=kw["ll_w"][0])),
    ("ll_w with one reputation node", lambda kw: dict(ll_w=kw["ll_w"][:, :1])),
    ("ll_m with an entry fewer", lambda kw: dict(ll_m=kw["ll_m"][:-1])),
    ("ll_nu with an entry fewer", lambda kw: dict(ll_nu=kw["ll_nu"][:-1])),
    ("rep_rho above 1 (ll_opt, fair protocol)", dict(rep_rho=1.5)),
    ("rep_rho below 0 (ll_opt, fair protocol)", dict(rep_rho=-0.1)),
    ("rep_rho NaN (ll_opt, fair protocol)", dict(rep_rho=float("nan"))),
])
def test_bad_arguments_of_the_schedule_the_tables_and_the_last_look_optimum_are_refused(name, change):
    kw = rough2(1, mode=0, ll_mode=2, n_rows=300, n_req=40, use=("schedule", "tables"))
    assert kw["ab_rows"] > 0 and kw["ab_a"].shape[0] > 1 and kw["nv_on"] and kw["ll_opt"] and kw["nv_nx"].max() > 1
    wrong = with_(kw, **(change(kw) if callable(change) else change))
    with pytest.raises(ValueError):
        g10core.run2(**wrong)


@pytest.mark.parametrize("name, change", [
    ("division by zero in the table: nv_dq = 0", lambda kw: dict(nv_dq=0.0)),
    ("division by zero in the table: nv_dx = 0 where there is an impact grid", lambda kw: dict(nv_dx=np.zeros(D))),
    ("division by zero in the last-look optimum: ll_nu = 0", lambda kw: dict(ll_nu=np.zeros(kw["z"].size))),
])
def test_division_by_zero_in_the_tables_and_the_last_look_optimum_raises_in_both(name, change):
    kw = rough2(3, mode=0, ll_mode=2, n_rows=2_000, n_req=100, use=("tables",))
    changed = with_(kw, **change(kw))
    with pytest.raises(ZeroDivisionError):
        sim2.run2(*positional(changed))
    with pytest.raises(ZeroDivisionError):
        g10core.run2(**changed)
    size = rough2(3, mode=0, ll_mode=2, n_rows=2_000, n_req=100, off=("skew",))        # a zero-size request under ll_opt
    size = with_(size, z=np.where(np.arange(size["z"].size) % 5 == 0, 0.0, size["z"]))
    with pytest.raises(ZeroDivisionError):
        sim2.run2(*positional(size))
    with pytest.raises(ZeroDivisionError):
        g10core.run2(**size)


@pytest.mark.parametrize("name, change", [
    ("z = 0 with the skew on", lambda kw: with_(kw, z=np.where(np.arange(kw["z"].size) % 5 == 0, 0.0, kw["z"]))),
    ("beta_d = 0", lambda kw: with_(kw, beta_d=np.where(np.arange(kw["z"].size) % 5 == 0, 0.0, kw["beta_d"]))),
    ("step_s = 0 (a zero hedge interval)", lambda kw: with_(kw, step_s=0.0)),
    ("a currency worth zero", lambda kw: with_(kw, value=np.concatenate([kw["value"][:500], np.zeros((1, D)),
                                                                          kw["value"][501:]]))),
    ("no prior weight and no markouts yet (client learning divides by zero)", lambda kw: with_(kw, w0=0.0)),
    ("a permanent displacement of -100 percent (1 + disp / 1e4 is exactly 0 on the next row)",
     lambda kw: with_(kw, kappa=np.full(D, 100.0), theta_p=1.0, mode=3,
                      sched=np.where(np.arange(201)[:, None] == 3, -100.0, np.zeros((201, D))))),
])
def test_division_by_zero_raises_in_both(name, change):
    """numba's default error model turns a float division by exactly 0.0 into ZeroDivisionError; the C++ loop does the
    same at each division instead of carrying inf/NaN on."""
    kw = rough2(3, mode=0, ll_mode=2, n_rows=2_000, n_req=100)
    changed = change(kw)
    with pytest.raises(ZeroDivisionError):
        sim2.run2(*positional(changed))
    with pytest.raises(ZeroDivisionError):
        g10core.run2(**changed)


@pytest.mark.parametrize("name, change", [
    ("hedge_every = 0", dict(hedge_every=0)), ("snap_every = 0", dict(snap_every=0)), ("lat < 0", dict(lat=-1)),
    ("tier beyond n_tiers", lambda kw: dict(tier=kw["tier"] + 100)),
    ("negative tier", lambda kw: dict(tier=kw["tier"] - 100)),
    ("client beyond the priors", lambda kw: dict(client=kw["client"] + 100)),
    ("pair beyond pair_base", lambda kw: dict(pair=kw["pair"] + 100)),
    ("pair_base shorter than pair_quote", lambda kw: dict(pair_base=kw["pair_base"][:3])),
    ("pair_vol shorter than the pairs (learning on)", lambda kw: dict(pair_vol=kw["pair_vol"][:3])),
    ("psi with a row fewer than value", lambda kw: dict(psi=kw["psi"][:-1])),
    ("a that is not (d, d)", lambda kw: dict(a=kw["a"][:4])),
    ("kappa of the wrong length", lambda kw: dict(kappa=kw["kappa"][:4])),
    ("b0 of the wrong length", lambda kw: dict(b0=kw["b0"][:4])),
    ("keff of the wrong length", lambda kw: dict(keff=kw["keff"][:4])),
    ("u_rep with one entry fewer", lambda kw: dict(u_rep=kw["u_rep"][:-1])),
    ("tier with one entry fewer", lambda kw: dict(tier=kw["tier"][:-1])),
    ("client with one entry fewer", lambda kw: dict(client=kw["client"][:-1])),
    ("wr_alpha shorter than n_tiers", lambda kw: dict(wr_alpha=kw["wr_alpha"][:3])),
    ("hr_target longer than n_tiers", lambda kw: dict(hr_target=np.zeros(9))),
    ("hk_weight shorter than n_tiers (memory on)", lambda kw: dict(hk_weight=kw["hk_weight"][:3])),
    ("a_grid that does not match x_grid (memory on)", lambda kw: dict(a_grid=kw["a_grid"][:3])),
    ("b_grid that does not match d (memory on)", lambda kw: dict(b_grid=kw["b_grid"][:, :4])),
    ("a one-point x_grid (memory on)", lambda kw: dict(x_grid=kw["x_grid"][:1], a_grid=kw["a_grid"][:1],
                                                       b_grid=kw["b_grid"][:1])),
    ("n_tiers < 0", dict(n_tiers=-1)),
    ("sig_k that is not (d, d) (signal on)", lambda kw: dict(sig_k=kw["sig_k"][:4])),
    ("rd_rho shorter than n_tiers", lambda kw: dict(rd_rho=kw["rd_rho"][:3])),
    ("flat longer than n_tiers", lambda kw: dict(flat=np.zeros(9, bool))),
    ("u_flip with one entry fewer (readers on)", lambda kw: dict(u_flip=kw["u_flip"][:-1], rd_rho=np.ones(6))),
    ("vr_w with a tier fewer (vr on)", lambda kw: dict(vr_w=kw["vr_w"][:3])),
    ("vr_w that is not (n_tiers, d, d) (vr on)", lambda kw: dict(vr_w=kw["vr_w"][:, :4])),
    ("vr_w with a dimension fewer (vr on)", lambda kw: dict(vr_w=kw["vr_w"][0])),
    ("vr_v of the wrong width (vr on)", lambda kw: dict(vr_v=kw["vr_v"][:, :4])),
    ("vr_v with a tier fewer (vr on)", lambda kw: dict(vr_v=kw["vr_v"][:3])),
    ("vr_w2 that is not (n_tiers, n_tiers, d, d) (vr on)", lambda kw: dict(vr_w2=kw["vr_w2"][:, :3])),
    ("vr_w2 of the wrong matrix size (vr on)", lambda kw: dict(vr_w2=kw["vr_w2"][..., :4])),
    ("vr_w2 with a dimension fewer (vr on)", lambda kw: dict(vr_w2=kw["vr_w2"][0])),
    ("vr_v2 that is not (n_tiers, n_tiers, d) (vr on)", lambda kw: dict(vr_v2=kw["vr_v2"][:3])),
    ("vr_v2 of the wrong width (vr on)", lambda kw: dict(vr_v2=kw["vr_v2"][..., :4])),
    ("vr_on = 3", dict(vr_on=3)),
    ("vr_on = -1", dict(vr_on=-1)),
])
def test_bad_arguments_are_refused_not_run(name, change):
    """Inputs on which the numba loop would read out of bounds, wrap a negative index or divide by an integer zero (and
    a vr_on that is not 0, 1 or 2: numba takes any other value as on, and as the pre-request mode unless it is 2)."""
    kw = rough2(1, mode=0, ll_mode=2, n_rows=300, n_req=40)
    assert kw["vr_on"] in (1, 2)                       # the vr arrays are read in this scenario
    wrong = with_(kw, **(change(kw) if callable(change) else change))
    with pytest.raises(ValueError):
        g10core.run2(**wrong)


def test_arguments_that_numba_never_reads_are_not_checked():
    """Where a feature is off its arrays are placeholders, as desk.simulate and test_sim2.extra pass them: they may have
    any shape, and the loop must not look at them."""
    kw = rough2(2, mode=0, ll_mode=2, n_rows=600, n_req=80, off=("memory", "learn", "gate"))
    kw = with_(kw, a_grid=np.zeros((2, 9, 9)), b_grid=np.zeros((2, 9)), x_grid=np.array([0.0, 1.0]),
               hk_decay=np.zeros(6), hk_branch=np.zeros(6), hk_mu0=np.zeros(6), hk_weight=np.zeros(6),
               sched=np.zeros((1, 9)), k_prior=np.zeros(1), pair_vol=np.ones(2), client=np.zeros(kw["row"].size, np.int64))
    both_kw(kw)
    assert kw["vr_on"] == 0                            # the rule is off with the memory it reads: placeholders
    no_vr = dict(vr_w=np.zeros((2, 9, 9)), vr_v=np.zeros((2, 9)), vr_w2=np.zeros((2, 2, 9, 9)),
                 vr_v2=np.zeros((2, 2, 9)))
    both_kw(with_(kw, **no_vr))
    grid = with_(rough2(2, mode=0, ll_mode=2, n_rows=600, n_req=80, off=("vr",)), **no_vr)    # memory on, rule off
    assert grid["hk_on"] and grid["vr_on"] == 0
    both_kw(grid)
    # the schedule, the tables and the last-look optimum, off: placeholders of any shape (but the dimensions numba types)
    assert kw["ab_rows"] == 0 and not kw["nv_on"] and kw["ll_opt"]
    no_new = dict(ab_a=np.zeros((5, 9, 9)), ab_b=np.zeros((5, 9)), nv_v=np.zeros((2, 3, 4)), nv_u=np.zeros((9, 1, 1)),
                  nv_x0=np.zeros(2), nv_dx=np.zeros(9), nv_nx=np.zeros(9, np.int64))
    both_kw(with_(kw, **no_new))
    off = with_(kw, ll_opt=False, ll_w=np.zeros((2, 3)), ll_m=np.zeros(4), ll_nu=np.zeros(3), **no_new)
    both_kw(off)
    both_kw(with_(off, rep_rho=1.7))                   # rep_rho leaves [0, 1] only where the optimum would read the table
    both_kw(with_(rough2(2, mode=0, ll_mode=1, n_rows=600, n_req=80), rep_rho=1.7), label="ll_opt, symmetric protocol")
    # the filtered-flow hedging, the network and the micro-price shift, off: placeholders of any shape
    odd = dict(br_cs=np.zeros((3, 4)), br_cq=np.zeros((7, 1)), br_c0=np.zeros((1, 2)), br_gain=np.zeros(2), br_decay=np.zeros(3),
               br_drift=np.zeros(4), br_w=np.zeros(1), rl_par=np.zeros(5), rl_eps=np.zeros((3, 4)), rl_sigma=np.zeros((2, 2)),
               rl_pscale=np.zeros(3), rl_gaps=np.zeros((2, 3, 4)), rl_sc=np.zeros((5, 6)), rl_act=np.zeros((1, 3)),
               rl_cum=np.zeros((4, 1)), rl_dec=np.zeros(7, bool), rl_end=np.zeros(5), ref_shift=np.zeros(9))
    quiet = rough2(2, mode=0, ll_mode=2, n_rows=600, n_req=80, off=("rl", "ref"))
    assert not quiet["br_on"] and not quiet["rl_on"] and not quiet["ref_on"]
    both_kw(with_(quiet, **odd), label="features off")
    only_end = rough2(2, mode=0, ll_mode=2, n_rows=600, n_req=80, rl_log=False)          # the network on, not logging
    assert only_end["rl_on"] and not only_end["rl_log"]
    both_kw(with_(only_end, **{k: v for k, v in odd.items() if k in ("rl_gaps", "rl_sc", "rl_act", "rl_cum", "rl_dec")}),
            label="network on, log arrays unused")
    wrong_schedule = with_(rough2(2, mode=3, ll_mode=2, n_rows=600, n_req=80), sched=np.zeros((60, 4)))
    with pytest.raises(ValueError):
        g10core.run2(**wrong_schedule)


def test_non_contiguous_and_other_array_layouts_give_the_same_result():
    """The binding copies what is not C-contiguous float64 / int64 / bool; the result must not depend on the layout."""
    kw = rough2(4, mode=0, ll_mode=2, n_rows=800, n_req=100)
    ref = g10core.run2(**with_(kw, **{name: kw[name].copy() for name in OUTPUTS}))

    def strided(x):                                     # the same values in a non-contiguous view
        if x.ndim == 0:
            return x
        out = np.empty((*x.shape[:-1], 2 * x.shape[-1]), x.dtype)
        out[..., ::2] = x
        return out[..., ::2]

    def fortran(x):
        return np.asfortranarray(x) if x.ndim >= 2 else x

    for layout in (strided, fortran):
        changed = {k: (layout(v) if isinstance(v, np.ndarray) and k not in OUTPUTS else v) for k, v in kw.items()}
        assert any(not v.flags.c_contiguous for v in changed.values() if isinstance(v, np.ndarray))
        assert_agree(ref, g10core.run2(**changed), label=layout.__name__)


def test_run2_returns_fresh_arrays_on_every_call():
    """Two calls with the same inputs return different array objects with equal contents (no shared output buffers)."""
    kw = rough2(4, mode=0, ll_mode=2, n_rows=800, n_req=100)
    r1, r2 = g10core.run2(**kw), g10core.run2(**kw)
    assert_agree(r1, r2)
    assert not any(np.shares_memory(x, y) for x, y in zip(r1, r2) if isinstance(x, np.ndarray))


# ---- F9, F7, F11 and the micro-price: filtered-flow hedging, the Hawkes-structured network, the reference shift -------------

def test_the_network_helpers_agree_with_numba_bit_for_bit_and_the_constants_are_hsns():
    """hsn.nb_mean (softplus, exp, tanh, the sigmoid, the clip-free mean action) and sim2._rl_act on random parameters,
    states and arrival histories, and the constants the port has (hsn's C, P, L, N_SCALAR, N_IN, HID, N_ACT, OFFSET_MAX,
    LOG_SKEW_MAX, LOG_STD_IDX, RISK_SCALE and n_params())."""
    for name in ("C", "P", "L", "N_SCALAR", "N_IN", "HID", "N_ACT", "OFFSET_MAX", "LOG_SKEW_MAX", "LOG_STD_IDX", "RISK_SCALE"):
        assert g10core.rl_constants[name] == getattr(hsn, name), name
    assert g10core.rl_constants["N_PARAMS"] == hsn.n_params()
    rng = np.random.default_rng(11)
    for _ in range(150):
        par = hsn.pack(hsn.init_params(int(rng.integers(0, 50)))) + rng.normal(0.0, rng.choice([0.0, 0.1, 1.0, 5.0]),
                                                                              hsn.n_params())
        gaps = rng.exponential(120.0, (hsn.C, hsn.L)).cumsum(axis=1)
        gaps[rng.uniform(size=gaps.shape) < rng.choice([0.0, 0.3, 1.0])] = np.inf          # channels with fewer arrivals
        scalars = rng.normal(size=hsn.N_SCALAR) * rng.choice([1.0, 30.0])
        out = np.zeros(2)
        hsn.nb_mean(par, gaps, scalars, out)
        assert out.tobytes() == g10core.nb_mean(par, gaps, scalars).tobytes()
        d = int(rng.choice([3, 9]))
        q, root = rng.normal(0.0, rng.choice([1.0, 60.0]), d), rng.normal(size=(d, d))
        sigma = root @ root.T * 0.01
        times = rng.uniform(0.0, 5000.0, (hsn.C, hsn.L))
        times[rng.uniform(size=times.shape) < 0.4] = -np.inf
        g, n_rows = int(rng.integers(0, 72_000)), 72_000
        s, zz, t_k = int(rng.choice([-1, 1])), float(rng.choice([0.5, 1.0, 5.0, 50.0])), int(rng.integers(0, 9))
        p, mu_k, pscale = rng.normal(0.0, 1.0), rng.uniform(0.0, 0.3), rng.uniform(0.2, 3.0)
        std, eps = float(np.exp(par[hsn.LOG_STD_IDX])), rng.standard_normal(2)
        gaps_n, sc_n, out_n = np.empty((hsn.C, hsn.L)), np.zeros(hsn.N_SCALAR), np.zeros(2)
        sim2._rl_act(g, n_rows, 0.1, s, zz, t_k, p, mu_k, pscale, q, sigma, par, std, eps, times, gaps_n, sc_n, out_n)
        gaps_c, sc_c, out_c = g10core.rl_act(g, n_rows, 0.1, s, zz, t_k, p, mu_k, pscale, q, sigma, par, std, eps, times)
        assert gaps_n.tobytes() == gaps_c.tobytes() and sc_n.tobytes() == sc_c.tobytes()
        assert out_n.tobytes() == out_c.tobytes()
    for fn in (lambda *a: sim2._rl_act(*a, np.empty((hsn.C, hsn.L)), np.zeros(hsn.N_SCALAR), np.zeros(2)),
               lambda *a: g10core.rl_act(*a)):                                    # a zero spread scale: the same error
        with pytest.raises(ZeroDivisionError):
            fn(5, 100, 0.1, 1, 1.0, 0, 0.1, 0.1, 0.0, np.zeros(3), np.eye(3), par, 0.3, np.zeros(2),
               np.full((hsn.C, hsn.L), -np.inf))


@pytest.mark.parametrize("seed", [1, 2])
@pytest.mark.parametrize("mode", [0, 1, 2, 3])
def test_filtered_flow_hedging_agrees_and_acts_in_mode_0_only(mode, seed):
    """F9, F7: each currency's filtered signal (decay and drift of both kinds, tier weights of both signs) follows the
    fills in every hedging mode, but only mode 0 hedges from it, from the tables' row at the hedge index (the last row
    when the tables are shorter than the run). In modes 1 to 3 the run is what it would be without the filter."""
    kw = rough2(seed, mode=mode, ll_mode=2, use=("br",))
    assert kw["br_on"] and (kw["br_decay"] == 0.0).any() and (kw["br_decay"] > 0.0).any() and (kw["br_drift"] != 0.0).any()
    res = both_kw(kw, label=f"filtered-flow hedging, mode {mode}")
    assert counts(res)[1] > 50 and res[10] > 0
    off = sim2.run2(*positional(with_(kw, br_on=False)))
    if mode == 0:
        assert off[10] != res[10] and not np.array_equal(off[11], res[11])          # other hedges, other inventory
    else:
        assert_agree(off, res, label="br on vs off, numba:")


@pytest.mark.parametrize("br_rows", [1, 2, 7, 120, 10_000])
def test_the_hedge_tables_are_read_at_the_hedge_index_up_to_their_last_row(br_rows):
    """One row (every hedge reads it), a few, about a quarter and a bit more than the run's 501 hedges, far more."""
    kw = rough2(4, mode=0, ll_mode=2, use=("br",), br_rows=br_rows)
    assert kw["br_cs"].shape[0] == br_rows
    both_kw(kw, label=f"{br_rows} rows")


def test_filtered_flow_hedging_comes_before_the_tables_in_mode_0():
    """With both, mode 0 hedges from the filter; the tables still quote."""
    kw = rough2(5, mode=0, ll_mode=2, use=("br", "tables"))
    assert kw["br_on"] and kw["nv_on"]
    res = both_kw(kw, label="filter and tables")
    only_filter = sim2.run2(*positional(with_(kw, nv_on=False)))
    only_tables = sim2.run2(*positional(with_(kw, br_on=False)))
    assert res[10] != only_filter[10] and res[10] != only_tables[10]                  # the tables quote, the filter hedges


@pytest.mark.parametrize("mode", [0, 2])
@pytest.mark.parametrize("kw", SHAPES)
def test_filtered_flow_hedging_in_other_shapes_agrees(kw, mode):
    both_kw(rough2(7, mode=mode, ll_mode=2, use=("br",), **kw), label=str(kw))


@pytest.mark.parametrize("seed", [1, 2])
@pytest.mark.parametrize("ll_mode", [1, 2])
@pytest.mark.parametrize("mode", [0, 1, 2, 3])
def test_the_impact_aware_rule_agrees_and_hedges_in_mode_0_only(mode, ll_mode, seed):
    """The multi-currency impact-aware rule beside every feature: its displacement term moves the quotes in every
    hedging mode, its hedge replaces mode 0's only."""
    kw = rough2(seed, mode=mode, ll_mode=ll_mode, use=("lq",))
    assert kw["lq_on"]
    res = both_kw(kw, label=f"impact-aware rule, mode {mode}, last look {ll_mode}")
    assert counts(res)[1] > 50 and res[10] > 0 and np.any(res[12] != 0)
    no_term = sim2.run2(*positional(with_(kw, lq_qx=np.zeros_like(kw["lq_qx"]))))
    assert not np.array_equal(no_term[1], res[1])                                  # the displacement term quotes
    other = sim2.run2(*positional(with_(kw, lq_cq=2.0 * kw["lq_cq"], lq_c0=-kw["lq_c0"])))
    if mode == 0:
        assert other[10] != res[10]                                                # its hedge, in mode 0
    else:
        assert_agree(other, res, label="hedge coefficients outside mode 0, numba:")


def test_the_filter_and_the_tables_come_before_the_impact_aware_rule_in_mode_0():
    """With the tables, they quote and hedge; with the filter, it hedges and the rule's displacement term still quotes."""
    kw = rough2(5, mode=0, ll_mode=2, use=("tables", "lq"))
    res = both_kw(kw, label="tables and rule")
    assert_agree(sim2.run2(*positional(with_(kw, lq_on=False))), res, label="the tables alone, numba:")
    kw = rough2(5, mode=0, ll_mode=2, use=("br", "lq"))
    res = both_kw(kw, label="filter and rule")
    no_term = sim2.run2(*positional(with_(kw, lq_qx=np.zeros_like(kw["lq_qx"]))))
    no_hedge = sim2.run2(*positional(with_(kw, lq_cq=np.zeros_like(kw["lq_cq"]), lq_c0=np.zeros_like(kw["lq_c0"]))))
    assert not np.array_equal(no_term[1], res[1])
    assert_agree(no_hedge, res, label="the filter hedges, numba:")


@pytest.mark.parametrize("seed", [1, 2])
def test_the_impact_aware_rule_under_strong_impact_and_in_other_shapes_agrees(seed):
    kw = rough2(seed, mode=0, ll_mode=2, use=("lq",))
    kw["kappa"], kw["theta_p"] = kw["kappa"] * 10.0, 0.8
    res = both_kw(kw, label="strong impact")
    assert np.abs(res[12]).max() > 2.0
    for shape in SHAPES:
        both_kw(rough2(7 + seed, mode=0, ll_mode=2, use=("lq",), **shape), label=str(shape))


def test_the_impact_aware_rule_refuses_coefficients_of_the_wrong_shape_and_raises_on_a_zero_curvature():
    kw = rough2(3, mode=0, ll_mode=2, n_rows=2_000, n_req=100, use=("lq",))
    for name in ("lq_qx", "lq_h", "lq_cq", "lq_cx"):
        with pytest.raises(ValueError, match="lq_qx, lq_h, lq_cq and lq_cx must be"):
            g10core.run2(**with_(kw, **{name: kw[name][:-1]}))
    with pytest.raises(ValueError, match="lq_c0"):
        g10core.run2(**with_(kw, lq_c0=kw["lq_c0"][:-1]))
    h = kw["lq_h"].copy()
    h[0, 0] = 0.0
    for run in (sim2.run2, g10core.run2):
        with pytest.raises(ZeroDivisionError):
            run(*positional(with_(kw, lq_h=h)))


RO_OFF = ("memory", "signal", "vr")             # the features the risk layer is refused beside


@pytest.mark.parametrize("seed", [1, 2])
@pytest.mark.parametrize("ll_mode", [1, 2])
@pytest.mark.parametrize("mode", [0, 1, 2, 3])
def test_the_risk_layer_agrees_beside_every_feature_it_allows(mode, ll_mode, seed):
    kw = rough2(seed, mode=mode, ll_mode=ll_mode, use=("ro",), off=RO_OFF)
    assert kw["ro_on"]
    res = both_kw(kw, label=f"risk layer, mode {mode}, last look {ll_mode}")
    assert counts(res)[1] > 50 and res[10] > 0
    off = sim2.run2(*positional(with_(kw, ro_on=False)))
    assert not np.array_equal(off[1], res[1])                                       # it moves the quotes in every mode


@pytest.mark.parametrize("part", ["vol", "dd", "ev", "cap"])
def test_each_part_of_the_risk_layer_is_live_and_agrees_alone(part):
    kw = rough2(3, mode=0, ll_mode=2, use=("ro",), off=RO_OFF)
    n_rows = kw["value"].shape[0]
    neutral = dict(vol=dict(ro_vcap=1.0), dd=dict(ro_dd=0.0), ev=dict(ro_ev=np.ones(n_rows)),
                   cap=dict(ro_cap=np.zeros(kw["ro_cap"].size)))
    alone = dict(kw)
    for other, change in neutral.items():
        if other != part:
            alone.update(change)
    res = both_kw(alone, label=f"{part} alone")
    without = sim2.run2(*positional(with_(alone, **neutral[part])))
    assert any(np.asarray(x).tobytes() != np.asarray(y).tobytes() for x, y in zip(res, without)), part


@pytest.mark.parametrize("kw", SHAPES)
def test_the_risk_layer_in_other_shapes_agrees(kw):
    both_kw(rough2(7, mode=0, ll_mode=2, use=("ro",), off=RO_OFF, **kw), label=str(kw))


@pytest.mark.parametrize("change", [dict(hk_on=True), dict(sig_on=True), dict(ab_rows=50), dict(nv_on=True),
                                    dict(br_on=True), dict(lq_on=True)])
def test_the_risk_layer_is_refused_beside_a_rule_that_moves_its_coefficients(change):
    kw = rough2(4, mode=0, ll_mode=2, n_rows=1_000, n_req=60, use=("ro", "tables", "br", "lq"), off=RO_OFF)
    kw.update(nv_on=False, br_on=False, lq_on=False)
    for run in (sim2.run2, g10core.run2):
        with pytest.raises(ValueError):
            run(*positional(with_(kw, **change)))
    with pytest.raises(ValueError, match="ro_ev"):
        g10core.run2(**with_(kw, ro_ev=kw["ro_ev"][:-1]))


@pytest.mark.parametrize("rl_greedy", [False, True])
@pytest.mark.parametrize("rl_log", [False, True])
@pytest.mark.parametrize("mode", [0, 2])
def test_the_network_agrees_with_and_without_logging_and_with_random_or_mean_actions(mode, rl_log, rl_greedy):
    """F11: the six arrays run2 fills in place come out as numba's, the entries it does not write (requests that are absent
    or past the last row) still at the sentinel; the actions are clipped to their ranges where the draws overshoot them."""
    kw = rough2(3, mode=mode, ll_mode=2, rl_log=rl_log, rl_greedy=rl_greedy)
    assert kw["rl_on"] and kw["rl_log"] == rl_log
    res = both_kw(kw, label=f"network, mode {mode}, log {rl_log}, greedy {rl_greedy}")        # (kw holds numba's arrays now)
    assert kw["rl_end"][0] != SENTINEL and (kw["rl_end"][1] == 0.0) == (mode == 2)       # (back-to-back holds no risk)
    assert kw["rl_end"][0] == res[6] + res[7] - res[8] - res[9]
    if rl_log:
        dec, act = kw["rl_dec"], kw["rl_act"]
        assert dec.any() and (~dec).any()                                        # decided and not (absent, past the end)
        assert (act[~dec] == SENTINEL).all() and (kw["rl_gaps"][~dec] == SENTINEL).all()
        assert dec.sum() == (res[0] != 3).sum() - ((kw["row"] >= kw["value"].shape[0]) & (res[0] != 3)).sum()
        over = (np.abs(act[dec, 0]) > hsn.OFFSET_MAX) | (np.abs(act[dec, 1]) > hsn.LOG_SKEW_MAX)
        assert over.any() == (not rl_greedy)                                     # the clip is exercised by the draws only
    else:
        assert (kw["rl_gaps"] == SENTINEL).all()                                  # never written, not even in the placeholder


def test_the_network_skips_tiers_beyond_its_channels():
    """numba's guards, not refusals: a request of a tier with no channel (ch >= C) enters no arrival history, and one with
    no scalar-state one-hot (6 + t >= N_SCALAR) has none."""
    kw = rough2(2, mode=0, ll_mode=2, n_tiers=8)
    assert kw["tier"].max() >= 6 and kw["rl_on"]
    both_kw(kw, label="eight tiers")


def test_division_by_zero_in_the_network_raises_in_both():
    kw = rough2(3, mode=0, ll_mode=2, n_rows=1_000, n_req=100)
    bad = with_(kw, rl_pscale=np.where(np.arange(100) % 5 == 0, 0.0, kw["rl_pscale"]))
    with pytest.raises(ZeroDivisionError):
        sim2.run2(*positional(bad))
    with pytest.raises(ZeroDivisionError):
        g10core.run2(**with_(bad, **{name: bad[name].copy() for name in OUTPUTS}))


def readonly(a):
    out = a.copy()
    out.flags.writeable = False
    return out


@pytest.mark.parametrize("name, change", [
    ("br_cs that is not (n_hedges, d) (br on)", lambda kw: dict(br_cs=kw["br_cs"][:, :4])),
    ("br_cs with a dimension fewer", lambda kw: dict(br_cs=kw["br_cs"][0])),
    ("br_cq with a row fewer than br_cs", lambda kw: dict(br_cq=kw["br_cq"][:-1])),
    ("br_c0 of the wrong width", lambda kw: dict(br_c0=kw["br_c0"][:, :4])),
    ("tables without a row", lambda kw: dict(br_cs=kw["br_cs"][:0], br_cq=kw["br_cq"][:0], br_c0=kw["br_c0"][:0])),
    ("br_gain of the wrong length", lambda kw: dict(br_gain=kw["br_gain"][:4])),
    ("br_decay of the wrong length", lambda kw: dict(br_decay=kw["br_decay"][:4])),
    ("br_drift of the wrong length", lambda kw: dict(br_drift=kw["br_drift"][:4])),
    ("br_w of the wrong length", lambda kw: dict(br_w=kw["br_w"][:3])),
    ("rl_par of the wrong length (rl on)", lambda kw: dict(rl_par=kw["rl_par"][:-1])),
    ("rl_eps with a row fewer", lambda kw: dict(rl_eps=kw["rl_eps"][:-1])),
    ("rl_eps of the wrong width", lambda kw: dict(rl_eps=np.zeros((kw["row"].size, 3)))),
    ("rl_sigma that is not (d, d)", lambda kw: dict(rl_sigma=kw["rl_sigma"][:4])),
    ("rl_pscale with an entry fewer", lambda kw: dict(rl_pscale=kw["rl_pscale"][:-1])),
    ("rl_end of three entries", lambda kw: dict(rl_end=np.full(3, SENTINEL))),
    ("rl_end that is float32", lambda kw: dict(rl_end=np.full(2, SENTINEL, np.float32))),
    ("rl_end that is read-only", lambda kw: dict(rl_end=readonly(kw["rl_end"]))),
    ("rl_end that is a list (it would be copied)", dict(rl_end=[SENTINEL, SENTINEL])),
    ("rl_gaps with a row fewer (rl_log on)", lambda kw: dict(rl_gaps=kw["rl_gaps"][:-1])),
    ("rl_gaps that is float32", lambda kw: dict(rl_gaps=kw["rl_gaps"].astype(np.float32))),
    ("rl_gaps that is not C-contiguous", lambda kw: dict(rl_gaps=np.asfortranarray(kw["rl_gaps"]))),
    ("rl_gaps that is read-only", lambda kw: dict(rl_gaps=readonly(kw["rl_gaps"]))),
    ("rl_sc of the wrong width", lambda kw: dict(rl_sc=kw["rl_sc"][:, :6])),
    ("rl_act that is int64", lambda kw: dict(rl_act=kw["rl_act"].astype(np.int64))),
    ("rl_cum that is read-only", lambda kw: dict(rl_cum=readonly(kw["rl_cum"]))),
    ("rl_dec that is float64", lambda kw: dict(rl_dec=kw["rl_dec"].astype(float))),
    ("rl_dec with an entry fewer", lambda kw: dict(rl_dec=kw["rl_dec"][:-1])),
    ("ref_shift with an entry fewer (ref on)", lambda kw: dict(ref_shift=kw["ref_shift"][:-1])),
])
def test_bad_arguments_of_the_br_rl_and_ref_features_are_refused(name, change):
    kw = rough2(1, mode=0, ll_mode=2, n_rows=300, n_req=40, use=("br",))
    assert kw["br_on"] and kw["rl_on"] and kw["rl_log"] and kw["ref_on"] and kw["br_cs"].shape[0] > 1
    wrong = with_(kw, **(change(kw) if callable(change) else change))
    with pytest.raises(ValueError):
        g10core.run2(**wrong)


# ---- desk.simulate and the core module --------------------------------------------------------------------------------

def test_core_exports_the_cpp_run2_when_it_is_built():
    from g10desk import core
    assert core.BACKEND == "cpp" and core.run is g10core.run
    assert core.BACKEND2 == "cpp" and core.run2 is g10core.run2


def load_core_with(monkeypatch, module):
    """Execute g10desk/core.py afresh with sys.modules['g10desk.g10core'] set to `module` (None: cannot be imported)."""
    from g10desk import core
    monkeypatch.setitem(sys.modules, "g10desk.g10core", module)
    spec = importlib.util.spec_from_file_location("core_under_test", core.__file__)
    fresh = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(fresh)
    return fresh


def test_core_falls_back_to_numba_when_the_extension_cannot_be_imported(monkeypatch):
    fallback = load_core_with(monkeypatch, None)
    assert fallback.BACKEND == "numba" and fallback.run is sim.run
    assert fallback.BACKEND2 == "numba" and fallback.run2 is sim2.run2


def test_core_takes_run_from_an_older_build_without_run2_and_run2_from_numba(monkeypatch):
    """A g10core built before run2 existed: run stays the C++ one, run2 is numba's."""
    old = types.ModuleType("g10desk.g10core")
    old.run = lambda *a: None
    fresh = load_core_with(monkeypatch, old)
    assert fresh.BACKEND == "cpp" and fresh.run is old.run
    assert fresh.BACKEND2 == "numba" and fresh.run2 is sim2.run2


# ---- group (c): the real window ---------------------------------------------------------------------------------------

# desk.vr_policy's levels: the pre-request forecast (vr_on 1), state feedback (2), and with the covariance correction (2)
VR_LEVELS = ("mean", "sf", "sf_noise")


@pytest.fixture(scope="module")
def real2():
    """experiment.Desk on 28 Oct 2026 12:00-15:59 UTC as tests/test_core.py builds it (the first two hours calibrate the
    desk, the other two are run), its numbers as the desk.Calibration that desk.simulate takes (as tests/test_desk.py
    does), a matrix of tier adverse-selection shifts, and the policy set built once from them (desk.vr_policy at its
    three levels among them, desk.seasonal_policies and desk.numerical_impact_policies as noted below, and a policy with
    the last-look optimum through desk.simulate's own plumbing)."""
    from g10desk import impact_hjb, lastlook_hjb
    from g10desk.experiment import DAY, STEP_MS, Desk, Window
    try:
        window = Window(DAY, 12, 15, STEP_MS)
    except FileNotFoundError as e:
        pytest.skip(f"real data not on disk: {e}")
    old = Desk(window, 2 * 36_000)
    cal = desk.Calibration(old.sigma, old.hs, old.pair_scale, old.pair_vol, old.eta, old.la_rate, old.alpha, old.beta, ())
    mu = np.outer(np.linspace(0.0, 0.2, len(flow.TIERS)), np.linspace(1.0, 2.0, len(PAIRS)))
    base, with_mu = desk.policies(cal), desk.policies(cal, mu=mu)        # b2b, warehouse, single, multi; + AS, AS no last look
    with equal_class_counts():
        memory = desk.memory_policy(cal, mu=mu)
    vr = {level: desk.vr_policy(cal, mu=mu, level=level) for level in VR_LEVELS}
    # F1: the multi-currency rule's time-dependent Riccati coefficients every 10 s (desk.seasonal_policies), under a made-up
    # intraday pattern of the covariance (the real forecast, seasonal.py's, needs 20 calibration days and the HAR fit)
    pattern = 1.0 + 0.4 * np.sin(2 * np.pi * np.arange(168) / 168)
    (seasonal,) = desk.seasonal_policies(cal, cal.sigma[None] * pattern[:, None, None], desk.GAMMA, which=("multi",))
    # F6: the numerical HJB tables (desk.numerical_impact_policies) of the C6 world, on coarse grids (inventory +-10 USD m,
    # five impact nodes: seconds; the production grids are +-150 and fifteen) so that the requests' sizes overrun them
    world_c6 = desk.World(kappa0=0.005, rho_t=1000 / 86_400)
    with mock.patch.object(impact_hjb, "Q_MAX", 10.0), mock.patch.object(impact_hjb, "NX", 5):
        tables = desk.numerical_impact_policies(cal, world_c6, mu=mu)
    # F5: C3's rule under the fair protocol with the last-look optimum, as desk.fair_hjb_policy builds it, but with made-up
    # reputation values and latency marks (its solver, lastlook_hjb.reputation_value, takes far too long for a test)
    w = np.zeros((len(flow.TIERS), lastlook_hjb.N_R))
    for t, tier in enumerate(flow.TIERS):
        if tier["channel"] == "ESP":
            w[t] = 0.01 - (0.5 + 0.2 * t) * np.linspace(0.0, 1.0, lastlook_hjb.N_R) ** 1.2
    per_tier = np.ones((len(flow.TIERS), 1))
    marks = (-0.1 * cal.pair_vol[None, :] * per_tier, 0.3 * cal.pair_vol[None, :] * per_tier)     # mean and s.d., bp
    fair_hjb = desk.Policy("fair last look, quote and tolerance from the joint optimum", with_mu[4].a, with_mu[4].b, True, 0,
                           mu, True, 2, desk.TOL, ll=(w, *marks))
    # F9: the broker's equilibrium hedging, with its coefficients over the day from the paper's ODEs (desk.broker_policy)
    broker = desk.broker_policy(cal, mu=mu)
    # F7: the optimal unwind of toxic flow (desk.unwind_policy) from small made-up toxicity fits, one per currency (the real
    # ones, desk.fit_toxicity, come from days of per-minute inflows)
    fits = [dict(m=0.001 * (i - 4) / 4, a=-(1.0 + 0.1 * i) / 300.0, d=0.004 * (1.0 + 0.05 * i), sigma=0.05)
            for i in range(9)]
    unwind = desk.unwind_policy(cal, desk.GAMMA, mu, fits, alpha=10.0)
    # F11: C3's rule with the Hawkes-structured network's residuals, its draws random and its mean action, with logging
    par = hsn.pack(hsn.init_params(0))
    hsn_random = desk.Policy("HSN, random draws", with_mu[4].a, with_mu[4].b, True, 0, mu,
                             rl=dict(par=par, greedy=False, log=True, seed=1))
    hsn_greedy = desk.Policy("HSN, greedy", with_mu[4].a, with_mu[4].b, True, 0, mu,
                             rl=dict(par=par, greedy=True, log=True, seed=1))
    # the micro-price: C3's rule quoted around the mid moved by the stream's "micro_bp"
    micro = desk.Policy("micro-price", with_mu[4].a, with_mu[4].b, True, 0, mu, micro=True)
    return types.SimpleNamespace(window=window, start=old.cal_rows, cal=cal, mu=mu, base=base, with_mu=with_mu,
                                 memory=memory, vr=vr, seasonal=seasonal, tables=tables, world_c6=world_c6,
                                 fair_hjb=fair_hjb, broker=broker, unwind=unwind, hsn_random=hsn_random,
                                 hsn_greedy=hsn_greedy, micro=micro)


@contextlib.contextmanager
def equal_class_counts():
    """flow.TIERS with every tier cut to its first three sizes. desk.memory_policy takes the number of request classes
    of a tier to be len(classes) // len(tiers), which is wrong for the calibrated tiers (4, 4, 3, 3, 3, 3 sizes: 640
    classes, 106 a tier, an array of 636 against 640: ValueError); with equal counts it runs, and builds the arrays
    (decay, branch, mu0, weight, the A and B grids) in the shapes the production policy has. Only their values differ
    from what a corrected desk.memory_policy would give, which cannot matter to an agreement test."""
    saved = flow.TIERS
    flow.TIERS = tuple(dict(t, sizes=t["sizes"][:3], size_p=tuple(np.array(t["size_p"][:3]) / sum(t["size_p"][:3])))
                       for t in saved)
    try:
        yield
    finally:
        flow.TIERS = saved


def test_desk_memory_policy_runs_with_the_calibrated_tiers(real2):
    """desk.memory_policy maps each request class to its tier by the tier's own number of sizes (the calibrated tiers
    have 4, 4, 3, 3, 3, 3); it used to assume equal numbers and raised ValueError, so harness.policies_c8 could not
    run."""
    policy = desk.memory_policy(real2.cal, mu=real2.mu)
    assert policy.memory[0] is True


def real_both(r, st, pol, world=desk.NEUTRAL, start=None, stop=None, sched=None, outputs=False):
    """desk.simulate on the real window with its call to run2 intercepted: numba's result on the arguments it builds and
    C++'s on the same, asserted equal, and the six arrays run2 fills in place (the network's logs) too: numba fills the
    ones desk.simulate made, C++ a copy of them as they were. Returns numba's 14 results (and with `outputs` also a dict
    of the six arrays as numba filled them). start defaults to the first evaluated row."""
    seen = {}

    def spy(*a):
        seen["args"] = a
        seen["init"] = [x.copy() if isinstance(x, np.ndarray) else x for x in a]       # before numba fills the outputs
        seen["ref"] = sim2.run2(*a)
        return seen["ref"]

    with mock.patch.object(desk, "run2", spy):
        desk.simulate(r.window, r.cal, st, pol, world, r.start if start is None else start, stop, sched)
    assert len(seen["args"]) == len(NAMES)
    cpp = [x.copy() if isinstance(x, np.ndarray) else x for x in seen["init"]]
    new = g10core.run2(*cpp)
    for name, x, y in zip(NAMES, cpp, seen["init"]):
        if isinstance(x, np.ndarray) and name not in OUTPUTS:
            assert x.dtype == y.dtype and x.tobytes() == y.tobytes(), f"{pol.name}: C++ modified {name}"
    assert_agree(seen["ref"], new, label=pol.name)
    assert_outputs_agree([seen["args"][i] for i in OUT_AT], [cpp[i] for i in OUT_AT], label=pol.name)
    if outputs:
        return seen["ref"], {name: seen["args"][i] for name, i in zip(OUTPUTS, OUT_AT)}
    return seen["ref"]


def live(res, name, rejects=True):
    """The run is not vacuous: fills, last-look rejects (if the policy has last look) and a hedge that traded."""
    c = counts(res)
    assert c[1] > 100 and (c[2] > 20 or not rejects) and res[10] > 0, (name, c)


def test_real_window_neutral_world_policies_agree(real2):
    """Back-to-back, warehouse, single-currency and multi-currency optimal, the last with tier adverse selection (with
    and without last look) and the memory-aware policy, in the neutral world (kappa = 0, ll_mode = 1, no gates)."""
    r = real2
    st = flow.stream(0, r.window, desk.LAT, r.cal.pair_scale, r.start)
    assert {p.mode for p in r.base} == {0, 1, 2}
    for pol in r.base + r.with_mu[4:]:
        live(real_both(r, st, pol), pol.name, rejects=pol.last_look)
    assert r.memory.memory[0] is True
    live(real_both(r, st, r.memory), r.memory.name)


def test_real_window_volterra_riccati_policies_agree(real2):
    """desk.vr_policy at its three levels (arXiv:2608.02002, g10desk/vr.py): the pre-request forecast by linear response
    ("mean", vr_on 1), state feedback with the second-order terms ("sf", vr_on 2) and with the covariance correction
    ("sf_noise"), each recomputing A and B from the Hawkes memory the desk tracks on the real stream. C3's rule (the
    multi-currency optimal policy with tier adverse selection) is the static rule these policies start from, so the
    quotes of each level differ from it, and the levels differ from one another."""
    r = real2
    st = flow.stream(0, r.window, desk.LAT, r.cal.pair_scale, r.start)
    c3 = real_both(r, st, r.with_mu[4])
    out = {}
    for level, pol in r.vr.items():
        assert pol.vr_w is not None and pol.vr_mode == (1 if level == "mean" else 2) and pol.memory[0] is True
        assert (pol.vr_w2 is None) == (level == "mean")                  # the second-order terms: state feedback only
        out[level] = real_both(r, st, pol)
        live(out[level], pol.name)
        assert not np.array_equal(out[level][1], c3[1]), level           # the memory moves the quotes
    assert not np.array_equal(out["mean"][1], out["sf"][1]) and not np.array_equal(out["sf"][1], out["sf_noise"][1])


def test_real_window_seasonal_schedule_agrees(real2):
    """F1: desk.seasonal_policies' multi-currency rule, A and B every 10 s (100 rows) interpolated row by row; a schedule
    starts at the window's first row, so this runs the calibration slice [0, cal_rows) as estimate_adverse_selection does,
    once with the whole schedule and once cut to 300 slots, the last of which is then held for the rest of the slice."""
    import dataclasses
    r = real2
    st = flow.stream(1000, r.window, desk.LAT, r.cal.pair_scale, 0, r.start - 600)
    pol = r.seasonal
    assert pol.ab[2] == 100 and pol.ab[0].shape[0] > r.start // 100 + 1
    cut = dataclasses.replace(pol, name="cut schedule", ab=(pol.ab[0][:300], pol.ab[1][:300], pol.ab[2]))
    static = real_both(r, st, dataclasses.replace(pol, name="static", ab=None), start=0, stop=r.start)
    for p in (pol, cut):
        res = real_both(r, st, p, start=0, stop=r.start)
        live(res, p.name)
        assert not np.array_equal(res[1], static[1])                     # the coefficients through the day move the quotes


def test_real_window_numerical_impact_tables_agree(real2):
    """F6: desk.numerical_impact_policies in the C6 world (blind to the transient impact and aware of it), on coarse grids
    (inventory +-10 USD m, five impact nodes): quotes from the value tables, hedges at the tabulated speeds. The requests'
    sizes overrun the inventory grid, so the value tables' slope continues beyond it and the speed tables hold their edge."""
    r = real2
    st = flow.stream(0, r.window, desk.LAT, r.cal.pair_scale, r.start)
    blind, aware = r.tables
    assert blind.nv[6].max() == 1 and aware.nv[6].max() == 5 and blind.nv[0].shape[1] == 21
    out = []
    for pol in (blind, aware):
        res = real_both(r, st, pol, r.world_c6)
        live(res, pol.name)
        assert res[13] > 0 and all(np.isfinite(x).all() for x in res if np.ndim(x) > 0 and np.asarray(x).dtype.kind == "f")
        out.append(res)
    assert not np.array_equal(out[0][1], out[1][1])                      # aware of the impact state or not: other quotes


def test_real_window_last_look_optimum_agrees(real2):
    """F5: the fair protocol with each last-look request quoted and given its tolerance by lastlook_hjb's joint optimum
    (reputation values and latency marks made up here), in a world with reputation feedback, against the fair protocol
    at the fixed tolerance."""
    r = real2
    st = flow.stream(0, r.window, desk.LAT, r.cal.pair_scale, r.start)
    world = desk.World(rep_rho=0.01, rep_g=0.1)
    fixed = real_both(r, st, desk.Policy("fair last look, fixed tolerance", r.with_mu[4].a, r.with_mu[4].b, True, 0, r.mu, True,
                                         2, desk.TOL), world)
    res = real_both(r, st, r.fair_hjb, world)
    live(res, r.fair_hjb.name)
    assert not np.array_equal(res[1], fixed[1]) and not np.array_equal(res[0], fixed[0])


def test_real_window_impact_blind_and_aware_policies_agree(real2):
    """desk.impact_policies in desk.World(kappa0=0.005, rho_t=1000/86400) (the C6 world), and in the same world with a
    smaller kappa0 (0.002).

    On this window, with gamma 0.1 and a calibration from the first two hours only, the impact-aware policy in the C6
    world is unstable in numba itself: the effective curvature A - keff / 2 is negative in several currencies, the
    positions grow without bound and the quotes go to NaN (887 of 1,027 requests, a book-walking cost of inf). The C++
    loop reproduces that run too, NaN for NaN (same_bits: it differs from numba only in the sign bit of the NaNs). With
    kappa0 = 0.002 the same policy is stable and everything is finite. (The test asserts neither the instability nor its
    absence: it is a property of the policy, not of the port.)"""
    r = real2
    st = flow.stream(0, r.window, desk.LAT, r.cal.pair_scale, r.start)
    for kappa0, stable in ((0.005, False), (0.002, True)):
        world = desk.World(kappa0=kappa0, rho_t=1000 / 86_400)
        blind, aware = desk.impact_policies(r.cal, world, mu=r.mu)
        assert blind.b0 is None and aware.b0 is not None and np.any(aware.b0 != 0) and np.any(aware.keff != 0)
        res = real_both(r, st, blind, world)
        live(res, blind.name)
        assert res[13] > 0 and np.any(res[12] != 0)                      # the hedges walked the book and moved prices
        res = real_both(r, st, aware, world)
        if stable:
            live(res, aware.name)
            assert res[13] > 0 and all(np.isfinite(x).all() for x in res if np.ndim(x) > 0 and np.asarray(x).dtype.kind == "f")


def test_real_window_strong_impact_agrees(real2):
    """Impact large and partly permanent (kappa0 = 0.3 bp a USD m, 30 percent permanent), which leaves a displacement of
    several bp: the policies that ignore it (b2b, warehouse, single- and multi-currency optimal) and a schedule."""
    r = real2
    st = flow.stream(0, r.window, desk.LAT, r.cal.pair_scale, r.start)
    world = desk.World(kappa0=0.3, rho_t=0.02, theta_p=0.3)
    displaced = []
    for pol in r.base:
        res = real_both(r, st, pol, world)
        live(res, pol.name)
        assert res[13] > 0, pol.name
        displaced.append(float(np.abs(res[12]).max()))
    assert max(displaced) > 1.0, displaced


def test_real_window_hit_ratio_targeting_agrees(real2):
    """The win-ratio gate (desk.World(rfq_gate=True), arXiv:2607.11328) with the control policy and with the hit-ratio
    policy of harness.hit_ratio_policy at several penalties."""
    from g10desk import harness
    r = real2
    st = flow.stream(0, r.window, desk.LAT, r.cal.pair_scale, r.start)
    world = harness.WORLD_C10
    assert world == desk.World(rfq_gate=True)
    base = r.with_mu[4]
    results = [real_both(r, st, pol, world) for pol in [base] + [harness.hit_ratio_policy(base, k) for k in (1.0, 4.0, 8.0)]]
    for res in results:
        live(res, "hit ratio")
    ungated = real_both(r, st, base)
    assert counts(results[0])[3] > 0 and counts(ungated)[3] == 0, "the win-ratio gate does not thin the flow here"
    assert not np.array_equal(results[0][1], results[2][1])             # targeting moved the quotes


def test_real_window_fair_last_look_and_reputation_agree(real2):
    """The fair protocol (ll_mode 2) at several tolerances in the reputation world of harness.WORLD_C5, and the
    symmetric one in a fast, steep feedback that does make flow disappear."""
    r = real2
    st = flow.stream(0, r.window, desk.LAT, r.cal.pair_scale, r.start)
    base = r.with_mu[4]
    for tol in (0.1, desk.TOL, 1.0):
        pol = desk.Policy("fair", base.a, base.b, True, 0, r.mu, True, 2, tol)
        live(real_both(r, st, pol, desk.World(rep_rho=0.01, rep_g=0.1)), f"fair, tol {tol}", rejects=tol <= desk.TOL)
    steep = desk.World(rep_rho=0.2, rep_g=20.0)
    res = real_both(r, st, desk.Policy("symmetric", base.a, base.b, True, 0, r.mu, True, 1, 0.1), steep)
    assert counts(res)[3] > 0


def test_real_window_client_learning_and_the_externalisation_gate_agree(real2):
    """Client toxicity learnt online, with and without the externalisation gate, and with the prior weight so large that
    the priors decide (the C7 policies' construction), on a stream with named clients."""
    import dataclasses
    r = real2
    st = flow.stream_clients(0, r.window, desk.LAT, r.cal.pair_scale, r.start)
    c_tier, c_share = flow.client_universe()
    k_prior = np.linspace(0.0, 0.6, len(flow.TIERS))[c_tier]
    base = r.with_mu[4]
    learnt = dataclasses.replace(base, name="learnt", learn=True, k_prior=k_prior)
    gated = dataclasses.replace(learnt, name="learnt + gate", ext_gate=True)
    oracle = dataclasses.replace(base, name="oracle", learn=True, k_prior=k_prior * c_share, w0=1e12)
    out = {pol.name: real_both(r, st, pol) for pol in (learnt, gated, oracle)}
    for name, res in out.items():
        live(res, name, rejects=False)                                    # (clients priced up reject little)
    assert out["learnt + gate"][10] != out["learnt"][10]                  # the gate changed what was hedged


def test_real_window_scheduled_hedging_agrees(real2):
    """Mode 3 with a schedule of random sparse clips (a TWAP-like execution), alone, with impact, and with a schedule
    that ends before the window does."""
    r = real2
    st = flow.stream(0, r.window, desk.LAT, r.cal.pair_scale, r.start)
    rng = np.random.default_rng(3)
    n_hedges = (len(r.window.t_ms) - r.start) // desk.HEDGE_EVERY + 1
    sched = np.where(rng.uniform(size=(n_hedges, 9)) < 0.01, rng.normal(0.0, 8.0, (n_hedges, 9)), 0.0)
    pol = desk.Policy("scheduled", np.zeros((9, 9)), np.zeros(9), False, 3, np.zeros((len(flow.TIERS), len(PAIRS))))
    for world in (desk.NEUTRAL, desk.World(kappa0=0.02, rho_t=0.05, theta_p=0.2)):
        live(real_both(r, st, pol, world, sched=sched), "scheduled")
    live(real_both(r, st, pol, sched=sched[:50]), "scheduled, short")


def test_real_window_other_streams_and_the_calibration_slice_agree(real2):
    """More seeds, and the calibration slice [0, cal_rows) as estimate_adverse_selection runs it."""
    r = real2
    pols = [r.base[0], r.with_mu[4], r.memory]
    for seed in (1, 2):
        st = flow.stream(seed, r.window, desk.LAT, r.cal.pair_scale, r.start)
        for pol in pols:
            live(real_both(r, st, pol), f"seed {seed} {pol.name}")
    st = flow.stream(1000, r.window, desk.LAT, r.cal.pair_scale, 0, r.start - 600)
    for pol in pols:
        real_both(r, st, pol, start=0, stop=r.start)


def test_real_window_filtered_flow_hedging_agrees(real2):
    """F9, F7: desk.broker_policy (the broker's equilibrium rule on a filter of the informed-weighted flow, coefficients
    over the day) and desk.unwind_policy (arXiv:2407.04510's optimal unwind from the toxicity filter, with small made-up
    fits), run on the calibration slice as estimate_adverse_selection runs it; against C3's multi-currency rule the
    hedges differ."""
    r = real2
    st = flow.stream(1000, r.window, desk.LAT, r.cal.pair_scale, 0, r.start - 600)
    c3 = real_both(r, st, r.with_mu[4], start=0, stop=r.start)
    for pol in (r.broker, r.unwind):
        assert pol.br is not None and pol.br[0].shape[0] > r.start // desk.HEDGE_EVERY
        res = real_both(r, st, pol, start=0, stop=r.start)
        live(res, pol.name)
        assert res[10] != c3[10] and not np.array_equal(res[4], c3[4])           # other hedges, other inventories
        assert all(np.isfinite(x).all() for x in res if np.ndim(x) > 0 and np.asarray(x).dtype.kind == "f")


def test_real_window_hawkes_structured_network_agrees(real2):
    """F11: the network with random draws and with its mean action (greedy), logging every decision: numba's twelve results,
    final displacement and book cost, and the six arrays the loop fills in place, bit for bit."""
    r = real2
    st = flow.stream(0, r.window, desk.LAT, r.cal.pair_scale, r.start)
    c3 = real_both(r, st, r.with_mu[4])
    out = {}
    for pol in (r.hsn_random, r.hsn_greedy):
        res, logs = real_both(r, st, pol, outputs=True)
        live(res, pol.name)
        assert logs["rl_dec"].sum() == (res[0] != 3).sum() and logs["rl_dec"].any()
        assert np.isfinite(logs["rl_end"]).all() and logs["rl_end"][1] > 0.0
        assert not np.array_equal(res[1], c3[1])                                   # the network moves the quotes
        out[pol.name] = (res, logs)
    greedy, random = out["HSN, greedy"][1], out["HSN, random draws"][1]
    assert not np.array_equal(greedy["rl_act"], random["rl_act"])                   # the draws move the actions
    n_dec = int(greedy["rl_dec"].sum())
    assert np.abs(greedy["rl_act"][greedy["rl_dec"]]).max() < 0.5 and n_dec > 100   # (the initial network: small actions)


def test_real_window_micro_price_quotes_agree(real2):
    """The micro-price: C3's rule quoted around the mid moved by the stream's `micro_bp` (a made-up series here)."""
    r = real2
    st = flow.stream(0, r.window, desk.LAT, r.cal.pair_scale, r.start)
    st = dict(st, micro_bp=np.random.default_rng(5).normal(0.0, 0.3, st["row"].size))
    plain = real_both(r, st, r.with_mu[4])
    res = real_both(r, st, r.micro)
    live(res, r.micro.name)
    assert res[1][0] == plain[1][0] and not np.array_equal(res[3], plain[3])    # the first markup is the same (no position yet)
