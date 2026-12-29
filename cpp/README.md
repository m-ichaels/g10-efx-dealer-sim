# g10core: the desk event loop in C++20

`g10desk/sim.py` runs every policy through one numba event loop. This folder is its C++ twin, the same arithmetic in
the same order:

- `include/g10/sim.hpp`: header-only port (namespace `g10`) of `_w_exp`, `_mid`, `_hedge`, `_fill` and `run`, plain
  loops over raw arrays. Its header comment records the sha256 of the `sim.py` it was ported from.
- `src/g10core.cpp`: the pybind11 module `g10core`: `run(...)` with the numba signature (27 arguments in the same
  order and under the same names, 12 results) and `w_exp(y)`.
- `CMakeLists.txt`, `build.ps1`: MSVC 19.51, Release, `/O2 /W3 /EHsc /permissive- /Zc:__cplusplus /utf-8 /fp:precise`.

## Build

    powershell -ExecutionPolicy Bypass -File cpp\build.ps1        # -Clean for a fresh cpp\build

It enters the Visual Studio developer environment (`vcvars64.bat`), configures
with CMake and Ninja (Python 3.14 at `C:\Python314`, pybind11 from `python -m pybind11 --cmakedir`), builds with
`ninja -j 2` into `cpp/build/g10core.cp314-win_amd64.pyd` (about 15 s) and copies that file into `g10desk/`. A change
to `sim.py` has to be ported into `sim.hpp` and the module rebuilt (`tests/test_core.py` fails on the covered paths
and on a changed argument list if that is forgotten). The file name carries the Python ABI tag, so another Python
needs its own build. `cpp/build/` and `*.pyd` are in `.gitignore`.

## How the module is found

The `.pyd` sits inside the `g10desk` package, so `import g10desk.g10core` works with no path change.
`g10desk/core.py` wraps it: `from g10desk.core import run, BACKEND` gives the C++ `run` and `"cpp"` when the module
imports, otherwise `g10desk.sim.run` and `"numba"`. When this was written nothing imported `core` yet
(`experiment.py` still calls `sim.run`).

## Agreement with numba

Bit for bit: for every output (`status`, `exec_row`, `delta`, `pnl`, `snap_q`, `snap_pnl`, `spread`, `inventory`,
`hedge_spread`, `hedge_impact`, `hedge_volume`, `q_end`) dtype, shape and every bit are equal, so the maximum absolute
and relative difference is exactly 0 for each.

- `tests/test_core.py` (71 tests, 2 s) asserts it: random flow and the hand-built cases of `tests/test_sim.py` in
  modes 0, 1 and 2 with last look off and on and the skew off and on; random per-request inputs (including the
  large-argument branch of the Lambert W, a hedge that runs into its 50-sweep cap, other universe sizes and cadences,
  windows of 0 and 1 rows, no requests); the real window (28 Oct 2026, 12:00-15:59 UTC) for the four policies, six
  with tier adverse-selection shifts, several seeds and the calibration slice; 22,000 `w_exp` arguments.
- A larger one-off soak, not in the suite: 600 random scenarios (3-9 currencies, 50-9,000 rows, 0-1,500 requests,
  random hold, latency and cadences) and 66 real-window runs (10 seeds x 6 policies plus the whole four hours), 3.6
  million output values: none differs.
- Teeth: the same source built with `/arch:AVX2 /fp:contract` (fused multiply-add) or `/fp:fast` differs from numba in
  all 28 scenarios of that check, by up to 1.3e-13 and 3.9e-10 relative, which a 1e-9 tolerance would have passed. The
  shipped flags differ in 0 of 28. So numba's code uses no FMA, and the tests assert exactness (`FLOAT_RTOL = 0.0`).

Why it can be exact: same order of operations as each Python line, same loops and stopping rules (`np.sign`, `max`
and the 50-sweep coordinate descent written out as numba compiles them), no FMA or reassociation (`/fp:precise`,
no `/arch:AVX2`), and `exp`, `log`, `log1p` from the same UCRT as numba's JIT code.

## Speed

Real window, 72,000 rows and 1,533 requests per run, one core. Other jobs were running, so
absolute times moved by 30% between repeats; the ratios below come from alternating the two backends call by call.

| policy (mode)                  | numba, ms | C++, ms | numba / C++ (median of 200, two repeats) |
|--------------------------------|-----------|---------|------------------------------------------|
| back-to-back (2)               | 4.2       | 3.5     | 1.20, 1.20                               |
| warehouse to a limit (1)       | 4.2-4.5   | 3.5-3.7 | 1.21, 1.20                               |
| single-currency optimal (0)    | 4.6-5.4   | 4.1-4.7 | 1.15, 1.12                               |
| multi-currency optimal (0)     | 4.3-5.0   | 3.8-4.5 | 1.11, 1.12                               |

The requested protocol (a warm-up call, then the mean of 5 runs, multi-currency optimal) gave numba 5.5 and 6.4 ms
and C++ 4.5 and 6.3 ms in two repeats of eight (ratios 1.22 and 1.02; one repeat hit a load spike). So the C++ is
about 10-20% faster, not a different league: both spend roughly 50-60 ns per grid row on the same arithmetic.
Measured on a quieter PC, numba took 3.0-4.2 ms. A first port that kept `g % hedge_every`, `g % snap_every` and
`g // snap_every` as 64-bit integer divisions was 6-12% slower than numba (ratio 0.89-0.94); counting instead of
dividing (the one structural liberty in `sim.hpp`, integer-only) removed that. To repeat the measurement (repo root):

    from tests.test_core import simulate_args           # then as in experiment.py main()
    market = Window(DAY, 12, 15, STEP_MS); desk = Desk(market, 2 * 36_000); pol = desk.policies()[3]
    args = simulate_args(desk, flow.stream(0, market, LAT, desk.pair_scale, desk.cal_rows), pol, desk.cal_rows)
    # time sim.run(*args) and g10core.run(*args) with time.perf_counter(), one warm-up call first

## Where the two differ

Only on degenerate input. A float division whose divisor is exactly 0.0 is a `ZeroDivisionError` in the numba loop
(its default error model; for example `z = 0` with the skew on, `beta_d = 0`, `step_s = 0`, a currency worth 0), and
the C++ loop raises the same error at every division. Where numba would read out of bounds, wrap a negative index
or divide by an integer zero, the C++ module raises `ValueError` instead: shape mismatches, `pair` entries outside
`pair_base`, `pair_base` or `pair_quote` entries outside `[-1, d)`, `lat < 0`, `hedge_every < 1`, `snap_every < 1`.
The arrays are cast to float64, int64 and bool (copied if they are not already contiguous) and the GIL is released
during the loop. `sim2.py` (the M1 and M6 loop) is not ported.
