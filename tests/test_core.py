"""The C++ event loop (g10desk.g10core, built from cpp/) against the numba loop it was ported from (g10desk.sim.run).

Agreement is asserted exactly, not to a tolerance: integer outputs element for element, every floating-point output bit
for bit, dtypes and shapes included. That is achievable because the port keeps the numba code's order of operations
and both sides call the same libm (UCRT exp, log, log1p) with no fused multiply-add (see the comment at the top of
cpp/include/g10/sim.hpp), and it is the right bar: a tolerance of 1e-9 would pass builds with fused multiply-adds or
/fp:fast (relative differences of 1e-13 to 4e-10 on these scenarios), and one request flipping between hit and miss
on a last-bit difference is a different simulation, not a rounding error. If a different compiler or libm cannot reach
bit-identity, set FLOAT_RTOL below to 1e-9 (accumulated rounding only): floating-point outputs then need a difference,
relative to the output's largest value, below that, while the integer outputs (status, exec_row) must still be equal
exactly. The failure message always lists the largest absolute and relative difference per output.

Skipped if the extension is not built (run cpp/build.ps1); the real-data tests are skipped if the Dukascopy files for
28 Oct 2026, 12:00-15:59 UTC are not on disk.
"""
import importlib.util
import sys

import numpy as np
import pytest

from g10desk import sim
from g10desk.market import PAIR_BASE, PAIR_QUOTE
from g10desk.universe import PAIRS

g10core = pytest.importorskip("g10desk.g10core", reason="C++ extension not built: run cpp/build.ps1")

D = 9
EURUSD, USDCHF = PAIRS.index("EURUSD"), PAIRS.index("USDCHF")
KEYS = ("status", "delta", "exec_row", "pnl", "snap_q", "snap_pnl", "spread", "inventory", "hedge_spread",
        "hedge_impact", "hedge_volume", "q_end")
STATUS = KEYS.index("status")
FLOAT_RTOL = 0.0       # 0: floating-point outputs bit-identical (what is achieved); see the module docstring


def market(n=2_000, vol=0.0, seed=0):                  # copied from tests/test_sim.py
    rng = np.random.default_rng(seed)
    value = np.exp(np.cumsum(rng.normal(0, vol * 1e-4, (n, D)), axis=0)) * np.linspace(0.5, 1.5, D)
    return value, np.full((n, D), 0.05)


def requests(rows, pairs, sides, sizes, u=None):       # copied from tests/test_sim.py
    n = len(rows)
    return dict(row=np.asarray(rows, np.int64), pair=np.asarray(pairs, np.int64), side=np.asarray(sides, np.int64),
                z=np.asarray(sizes, float), u=np.zeros(n) if u is None else np.asarray(u, float))


def differences(x, y):
    """Largest absolute difference of two float arrays, and that difference relative to the larger array's largest value."""
    diff = float(np.nanmax(np.abs(x - y))) if x.size else 0.0
    scale = float(np.nanmax(np.maximum(np.abs(x), np.abs(y)))) if x.size else 0.0
    return diff, (diff / scale if scale > 0 else 0.0)


def close_enough(x, y):
    """Only with a nonzero FLOAT_RTOL: float arrays with NaNs in the same places and a small enough difference."""
    return (FLOAT_RTOL > 0 and x.dtype.kind == "f" and np.array_equal(np.isnan(x), np.isnan(y))
            and differences(x, y)[1] <= FLOAT_RTOL)


def describe(key, x, y):
    """Why two outputs differ: dtype, shape, or the largest absolute and relative difference."""
    x, y = np.asarray(x), np.asarray(y)
    if x.dtype != y.dtype or x.shape != y.shape:
        return f"{key}: numba {x.dtype}{x.shape} vs C++ {y.dtype}{y.shape}"
    if x.dtype.kind in "iu":
        return f"{key}: {int(np.count_nonzero(x != y))} of {x.size} entries differ"
    diff, rel = differences(x, y)
    return f"{key}: max abs diff {diff:.3e}, max rel diff {rel:.3e}"


def assert_agree(ref, new, label=""):
    """ref: sim.run's 12 results, new: g10core.run's; equal in type, shape and every bit (FLOAT_RTOL aside)."""
    assert len(ref) == len(new) == len(KEYS)
    bad = []
    for key, x, y in zip(KEYS, ref, new):
        if np.ndim(x) == 0 and not (isinstance(x, float) and isinstance(y, float)):
            bad.append(f"{key}: types {type(x).__name__} vs {type(y).__name__}")
            continue
        xa, ya = np.asarray(x), np.asarray(y)
        if xa.dtype != ya.dtype or xa.shape != ya.shape:
            bad.append(describe(key, x, y))
        elif xa.tobytes() != ya.tobytes() and not close_enough(xa, ya):
            bad.append(describe(key, x, y))
    assert not bad, f"{label} C++ and numba disagree: " + "; ".join(bad)


def both(*args):
    ref, new = sim.run(*args), g10core.run(*args)
    assert_agree(ref, new)
    return ref


def go(value, psi, req, a=None, b=None, skew=False, mode=1, limit=1e9, ll=False, tol=1e9, hold=1, lat=0, mu=0.0,
       alpha=-5.0, beta=1.0, eta=0.1):
    """tests/test_sim.py's helper with the same defaults, running both backends and checking them against each other."""
    n = req["row"].size
    full = lambda x: np.full(n, x, float)
    a = np.zeros((D, D)) if a is None else a
    b = np.zeros(D) if b is None else b
    res = both(value, psi, req["row"], req["pair"], req["side"], req["z"], req["u"], full(alpha), full(beta), full(alpha),
               full(beta), full(mu), np.full(n, ll), full(tol), PAIR_BASE, PAIR_QUOTE, a, b, np.full(D, eta), skew, mode,
               limit, 10, lat, hold, 0.1, 100)
    return dict(zip(KEYS, res))


def rough(seed, mode, skew, last_look, d=D, n_rows=6_000, n_req=800, hold=3, lat=2, hedge_every=10, snap_every=100,
          limit=20.0, ill=False):
    """A random market and flow with every per-request input different (so any index mix-up shows), some requests past
    the last row (never processed), alpha_d low enough to use the large-argument branch of the Lambert W (y > 30), a
    dense positive-definite risk matrix and half-spreads that vary by row and currency. ill: an ill-conditioned risk
    matrix and a tiny impact coefficient, so that the hedge's coordinate descent mostly runs into its 50-sweep cap
    (it takes 8 to 13 sweeps otherwise; counted on a Python copy of the rule)."""
    rng = np.random.default_rng(seed)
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
    alpha_d, beta_d = rng.uniform(-45, 3, n_req), rng.uniform(0.3, 3, n_req)
    alpha_t, beta_t = rng.uniform(-8, 0, n_req), rng.uniform(0.02, 0.5, n_req)
    mu = rng.uniform(0, 0.3, n_req)
    ll = rng.uniform(size=n_req) < 0.7 if last_look else np.zeros(n_req, bool)
    tol = rng.uniform(0.05, 3, n_req)
    m = rng.normal(size=(d, d))
    a = (m @ m.T) * 2e-3 + np.eye(d) * 5e-3
    b = rng.normal(0, 0.05, d)
    eta = rng.uniform(0.01, 0.2, d)
    if ill:
        a, eta = (m @ m.T) * 1e-2 + np.eye(d) * 1e-7, np.full(d, 1e-7)
    return (value, psi, row, pair, side, z, u, alpha_d, beta_d, alpha_t, beta_t, mu, ll, tol, pair_base, pair_quote, a, b,
            eta, skew, mode, limit, hedge_every, lat, hold, 0.1, snap_every)


def test_argument_names_match_the_numba_run():
    """Also a drift alarm: if sim.run gains, loses or renames an argument, the C++ binding has to follow."""
    import inspect
    names = list(inspect.signature(sim.run.py_func).parameters)
    assert len(names) == 27
    args = rough(1, 0, True, True, n_rows=600, n_req=80)
    assert_agree(sim.run(*args), g10core.run(**dict(zip(names, args))))


def test_the_comparison_itself_sees_a_last_bit_difference_in_every_output():
    args = rough(1, 0, True, True, n_rows=600, n_req=80)
    ref = sim.run(*args)
    assert_agree(ref, g10core.run(*args))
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


def test_w_exp_agrees_bit_for_bit():
    ys = np.concatenate([np.linspace(-60, 60, 20_001), np.linspace(29.9, 30.1, 2_001), [100.0, 400.0, 700.0, -700.0]])
    bad = [y for y in ys.tolist() if sim._w_exp(y) != g10core.w_exp(y)]
    assert not bad, f"{len(bad)} of {ys.size} arguments differ, first {bad[:3]}"


@pytest.mark.parametrize("last_look", [False, True])
@pytest.mark.parametrize("mode", [0, 1, 2])
@pytest.mark.parametrize("skew", [False, True])
def test_random_flow_in_test_sims_market_agrees(mode, last_look, skew):
    """The flow of test_attribution_reconciles_with_a_cash_and_holdings_ledger (3,000 rows, 200 requests) on the helpers
    copied from test_sim.py, with a risk matrix so that the skew and the optimal hedge are live."""
    value, psi = market(n=3_000, vol=0.5, seed=11)
    rng = np.random.default_rng(12)
    n = 200
    req = requests(np.sort(rng.integers(0, 2_900, n)), rng.integers(0, len(PAIRS), n), rng.choice([-1, 1], n),
                   rng.choice([1.0, 5.0, 20.0], n), rng.uniform(size=n))
    a = np.eye(D) * 5e-3
    a[0, 5] = a[5, 0] = 4e-3
    r = go(value, psi, req, a=a, b=np.linspace(-0.02, 0.02, D), skew=skew, mode=mode, limit=15.0, ll=last_look, tol=1.0,
           hold=3, lat=1, alpha=0.0, beta=2.0, eta=0.1)
    status = r["status"]
    assert (status == 1).sum() > 20                       # not a vacuous comparison: there are fills, rejects exactly
    assert ((status == 2).sum() > 0) == last_look         # when last look is on, and the hedge traded
    assert r["hedge_volume"] > 0


@pytest.mark.parametrize("last_look", [False, True])
@pytest.mark.parametrize("mode", [0, 1, 2])
@pytest.mark.parametrize("skew", [False, True])
@pytest.mark.parametrize("seed", [1, 2])
def test_random_per_request_inputs_agree(seed, mode, skew, last_look):
    res = both(*rough(seed, mode, skew, last_look))
    status = res[STATUS]
    assert (status == 1).sum() > 100 and (status == 0).sum() > 100       # fills and misses (and the unprocessed tail)
    assert ((status == 2).sum() > 20) == last_look
    assert res[10] > 0                                                    # the hedge traded


@pytest.mark.parametrize("seed", [1, 2, 3])
def test_hedge_that_runs_into_the_sweep_cap_agrees(seed):
    """Same iteration count and stopping rule in the optimal hedge: here the 50-sweep cap, not the 1e-10 test, ends it."""
    res = both(*rough(seed, 0, True, True, ill=True))
    assert res[10] > 0 and (res[STATUS] == 1).sum() > 100


@pytest.mark.parametrize("kw", [dict(d=4), dict(d=3, hedge_every=7, snap_every=37, hold=0, lat=0),
                                dict(hold=10, lat=50, hedge_every=1, snap_every=1, n_rows=800, n_req=300),
                                dict(n_rows=1, n_req=5), dict(n_rows=0, n_req=5), dict(n_rows=500, n_req=0)])
@pytest.mark.parametrize("mode", [0, 1, 2])
def test_other_shapes_and_cadences_agree(kw, mode):
    """Other universe sizes, hedge and snapshot cadences, hold and latency, and degenerate sizes (no rows, one row, no
    requests), where the numba loop's Python floor division and empty arrays matter."""
    both(*rough(7, mode, True, True, **kw))


def test_edge_values_agree():
    """Extreme requests: zero-size ones (harmless unless the skew divides by the size), a huge size, and a latency longer
    than the day."""
    args = list(rough(3, 0, False, True, n_rows=2_000, n_req=100))
    args[5] = np.where(np.arange(100) % 7 == 0, 0.0, args[5])                  # z
    args[5] = np.where(np.arange(100) % 11 == 0, 5e4, args[5])
    both(*args)
    args[23] = 10_000                                                          # lat
    both(*args)


def _zero(args, index, value):
    args = list(args)
    args[index] = value
    return args


@pytest.mark.parametrize("name, change", [
    ("z = 0 with the skew on", lambda a: _zero(_zero(a, 19, True), 5, np.where(np.arange(a[2].size) % 5 == 0, 0.0, a[5]))),
    ("beta_d = 0", lambda a: _zero(a, 8, np.where(np.arange(a[2].size) % 5 == 0, 0.0, a[8]))),
    ("step_s = 0 (a zero hedge interval)", lambda a: _zero(a, 25, 0.0)),
    ("a currency worth zero", lambda a: _zero(a, 0, np.concatenate([a[0][:500], np.zeros((1, D)), a[0][501:]])))])
def test_division_by_zero_raises_in_both(name, change):
    """numba's default error model turns a float division by exactly 0.0 into ZeroDivisionError; the C++ loop does the
    same at each division instead of carrying inf/NaN on."""
    args = change(rough(3, 0, False, False, n_rows=2_000, n_req=100))
    with pytest.raises(ZeroDivisionError):
        sim.run(*args)
    with pytest.raises(ZeroDivisionError):
        g10core.run(*args)


def test_hand_built_cases_of_test_sim_agree():
    value, psi = market(vol=1.0, seed=3)
    go(value, psi, requests([100], [EURUSD], [1], [10.0]))
    value, psi = market(vol=1.0, seed=4)
    go(value, psi, requests([50, 70, 90], [EURUSD, USDCHF, PAIRS.index("EURCHF")], [1, -1, 1], [10.0, 5.0, 20.0]), mode=2)
    value, psi = market()
    a = np.eye(D) * 1e-3
    a[0, 5] = a[5, 0] = 0.8e-3
    go(value, psi, requests([10, 20, 20], [USDCHF, EURUSD, EURUSD], [1, 1, -1], [100.0, 1.0, 1.0]), a=a, skew=True,
       mode=1, alpha=0.0, beta=1.0)
    value[200:, 0] *= 1 + 2e-4
    value[400:, 0] *= 1 - 4e-4
    req = requests([199, 199, 399, 399], [EURUSD] * 4, [1, -1, 1, -1], [1.0] * 4)
    r = go(value, psi, req, ll=True, tol=1.0, hold=1, alpha=0.0, beta=5.0)
    assert np.all(r["status"] == 2)
    r = go(value, psi, req, ll=True, tol=1e9, hold=1, alpha=0.0, beta=5.0)
    assert np.all(r["status"] == 1)
    value, psi = market()
    for size in (10.0, 100.0):
        go(value, psi, requests([10], [EURUSD], [1], [size]), a=np.eye(D) * 1e-3, skew=True, mode=0)


def test_bad_arguments_are_refused_not_run():
    """Inputs on which the numba loop would read out of bounds, wrap a negative index or divide by an integer zero."""
    args = list(rough(1, 1, False, False, n_rows=300, n_req=10))
    bad_inputs = {22: 0,                        # hedge_every
                  26: 0,                        # snap_every
                  23: -1,                       # lat
                  1: args[1][:-1],              # psi with a row fewer than value
                  3: args[3] + 100,             # pair index beyond pair_base
                  14: args[14][:3],             # pair_base shorter than pair_quote
                  16: args[16][:4]}             # a that is not (d, d)
    for index, bad in bad_inputs.items():
        wrong = list(args)
        wrong[index] = bad
        with pytest.raises(ValueError):
            g10core.run(*wrong)


def test_core_exports_the_cpp_run_when_it_is_built():
    from g10desk import core
    assert core.BACKEND == "cpp" and core.run is g10core.run


def test_core_falls_back_to_numba_when_the_extension_cannot_be_imported(monkeypatch):
    from g10desk import core
    monkeypatch.setitem(sys.modules, "g10desk.g10core", None)           # "from g10desk.g10core import run" now raises
    spec = importlib.util.spec_from_file_location("core_without_the_extension", core.__file__)
    fallback = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(fallback)
    assert fallback.BACKEND == "numba" and fallback.run is sim.run


# ---- the real window -----------------------------------------------------------------------------------------------

@pytest.fixture(scope="module")
def real():
    """Desk, the four policies and one client stream exactly as g10desk/experiment.py main() builds them, on 28 Oct 2026
    12:00-15:59 UTC (the first two hours calibrate the desk, the other two are run)."""
    from g10desk import flow
    from g10desk.experiment import Desk, Window, DAY, STEP_MS, LAT
    try:
        market_window = Window(DAY, 12, 15, STEP_MS)
    except FileNotFoundError as e:
        pytest.skip(f"real data not on disk: {e}")
    desk = Desk(market_window, 2 * 36_000)
    policies = desk.policies()
    stream = flow.stream(0, market_window, LAT, desk.pair_scale, desk.cal_rows)
    return desk, policies, stream


def simulate_args(desk, st, pol, start, stop=None):
    """The arguments Desk.simulate (g10desk/experiment.py) passes to run, copied."""
    from g10desk.experiment import HEDGE_EVERY, HOLD, LAT, LIMIT, SNAP_EVERY, STEP_MS
    ev = desk.events(st, pol)
    value, psi = desk.m.value[start:stop], desk.m.half_spread_bp[start:stop]
    return (value, psi, st["row"] - start, st["pair"], st["side"], st["z"], st["u"], ev["alpha_d"], ev["beta_d"],
            ev["alpha_t"], ev["beta_t"], ev["mu"], ev["ll"], ev["tol"], PAIR_BASE, PAIR_QUOTE, pol.a, pol.b, desk.eta,
            pol.skew, pol.mode, LIMIT, HEDGE_EVERY, LAT, HOLD, STEP_MS / 1000, SNAP_EVERY)


def test_real_window_every_policy_agrees(real):
    desk, policies, st = real
    assert {p.mode for p in policies} == {0, 1, 2}
    for pol in policies:
        ref = both(*simulate_args(desk, st, pol, desk.cal_rows))
        status = ref[STATUS]
        assert (status == 1).sum() > 100 and (status == 2).sum() > 20, pol.name      # fills and last-look rejects
        assert ref[10] > 0, pol.name                                                   # the hedge traded


def test_real_window_other_streams_slices_and_adverse_selection_agree(real):
    """More seeds, the calibration slice [0, cal_rows) as estimate_adverse_selection runs it, and policies with a tier
    adverse-selection shift mu, with and without last look."""
    from g10desk import flow
    from g10desk.experiment import LAT
    desk, policies, _ = real
    mu = np.outer(np.linspace(0.0, 0.2, len(desk.zero_mu)), np.linspace(1.0, 2.0, desk.zero_mu.shape[1]))
    with_mu = desk.policies(mu=mu)
    assert len(with_mu) == 6 and not with_mu[-1].last_look
    for seed in (1, 2):
        st = flow.stream(seed, desk.m, LAT, desk.pair_scale, desk.cal_rows)
        for pol in with_mu:
            both(*simulate_args(desk, st, pol, desk.cal_rows))
    st = flow.stream(1000, desk.m, LAT, desk.pair_scale, 0, desk.cal_rows - 600)
    for pol in policies:
        both(*simulate_args(desk, st, pol, 0, desk.cal_rows))
