"""M4 in full (F1): the desk's covariance forecast with daily dynamics and an intraday pattern, and the desk's
time-dependent Riccati solution along it.

The first family's forecast is the covariance of 30-second returns pooled over the 20 calibration days, the same at
every hour. Here, for each currency i, the variance rate at the 5-minute interval n of day d is
    sigma_d,i^2 s_i(n)^2 / W,    W = 50,400 s (the 07:00-21:00 UTC window),
and the covariance adds the hourly correlation R(h(n)) of the standardised returns:
- daily level: Corsi's HAR-RV (Journal of Financial Econometrics 7(2), 2009, 174-196; eq. 8) per currency, on the
  realised volatility of the day's 30-second returns over the window (RV_d = sqrt(sum r^2), eq. 3), with the weekly and
  monthly terms the averages over the last 5 and 22 days (eq. 4), fitted by OLS on every complete day before d (from
  3 Nov 2025); the variance forecast is the square of the volatility forecast plus the regression's residual variance
  (the square of an unbiased volatility forecast understates the variance by the forecast error's variance);
- intraday pattern: Andersen and Bollerslev's FFF regression (NBER Working Paper 5783, 1996, eqs. 1-4; Journal of
  Finance 53(1), 1998): on the 20 calibration days' 5-minute log returns, x = 2 log|R - Rbar| - log(sigma_t^2 / N)
  regressed by OLS on Fourier terms of the time of day, cos and sin of 2 pi p n / 288 for p = 1..P (n the 5-minute
  interval of the UTC day; mu1 = mu2 = 0 as the paper imposes, footnote 16), and dummies for the 5-minute interval
  holding a scheduled event and the one after (8:30 and 10:00 New York, US data; 16:00 London, the WM/R fix) on every
  day (no release calendar is used); sigma_t is the day's realised volatility (eq. 6 with the realised level in place
  of a daily GARCH estimate) and returns below 0.00036% are set to zero before the log (footnote 17); P minimises BIC
  over 1..12 on the calibration days. The pattern is s(n) = exp(f(n) / 2), scaled so that s^2 averages one over the
  window (a variance-preserving normalisation; the paper's own is not used);
- correlation: by hour of the window, of the 30-second returns divided by each day's realised volatility and the
  pattern, over the calibration days.

Under this forecast the desk's value function follows the time-dependent Riccati equations
    dA/dt = A M A - (gamma / 2) Sigma(t),   dB/dt = A (c1 + T[A] + M B)
(g10desk/vr.py's flow with constant flow and a time-varying Sigma), integrated backward over the day from the
stationary solution for the last interval's Sigma at 21:00 (the desk carries on), by RK4 on 0.25 s steps.
"""
import dataclasses
import datetime as dt
from pathlib import Path
from zoneinfo import ZoneInfo

import numpy as np
from numba import njit

from g10desk import desk, flow, theory, vr
from g10desk.market import Window, ticks_hd
from g10desk.universe import PAIRS

H0, H1 = 7, 21
W = (H1 - H0) * 3600                          # window, s
N30 = W // 30                                 # 1680 thirty-second returns
N5 = W // 300                                 # 168 five-minute intervals
DAY5 = 288                                    # five-minute intervals in a day
FIRST5 = H0 * 12                              # the window's first interval of the UTC day
EVENTS = (("America/New_York", 8, 30), ("America/New_York", 10, 0), ("Europe/London", 16, 0))
INLIER = 0.036                                # bp: 0.00036%, Andersen and Bollerslev's footnote 17
P_MAX = 12
HAR_FIRST = dt.date(2025, 11, 3)
RIC_DT = 0.25                                 # s, RK4 step of the day's Riccati
STORE = 10.0                                  # s between stored coefficients


def values30(day, cache_dir):
    """The nine currencies' USD values every 30 s over the window, and at its last row (1681, 9); cached."""
    f = Path(cache_dir) / f"v30_{day}.npy"
    if f.exists():
        return np.load(f)
    m = Window(day, H0, H1 - 1, desk.STEP_MS, loader=ticks_hd)
    v = np.vstack([m.value[::desk.RET_ROWS], m.value[-1:]])           # every 30 s on the desk's grid
    np.save(f, v)
    return v


def returns30(v):
    """30-second log returns, bp (1680, 9)."""
    return np.log(v[1:] / v[:-1]) * 1e4


def returns5(r30):
    """5-minute log returns, bp (168, 9)."""
    return r30.reshape(N5, 10, -1).sum(axis=1)


def realised_vol(r30):
    """Corsi's eq. 3: the square root of the sum of squared intraday returns, per currency."""
    return np.sqrt((r30 ** 2).sum(axis=0))


# ---- daily level: HAR-RV ---------------------------------------------------------------------------------------------

def har_rows(rv):
    """Regressors (n - 22, 4) and targets for eq. 8 from consecutive daily volatilities rv (n,): the day, the 5-day
    and the 22-day averages ending on day t, and RV on day t + 1."""
    n = rv.size
    x = np.array([[1.0, rv[t], rv[t - 4:t + 1].mean(), rv[t - 21:t + 1].mean()] for t in range(21, n - 1)])
    return x, rv[22:]


def har_forecast(rv):
    """Next-day variance forecast per currency from the daily volatilities rv (n_days, k) of every complete day so far:
    OLS of eq. 8, the volatility forecast squared plus the residual variance. Returns (variance (k,), coefficients
    (k, 4), residual s.d. (k,))."""
    k = rv.shape[1]
    var, coef, sd = np.zeros(k), np.zeros((k, 4)), np.zeros(k)
    for i in range(k):
        x, y = har_rows(rv[:, i])
        beta, *_ = np.linalg.lstsq(x, y, rcond=None)
        resid = y - x @ beta
        s2 = resid @ resid / (y.size - 4)
        last = rv[:, i]
        f = beta @ np.array([1.0, last[-1], last[-5:].mean(), last[-22:].mean()])
        var[i], coef[i], sd[i] = max(f, 0.0) ** 2 + s2, beta, np.sqrt(s2)
    return var, coef, sd


# ---- intraday pattern: the FFF regression ----------------------------------------------------------------------------

def event_intervals(day):
    """Window intervals (0..167) holding each scheduled event on `day`, in EVENTS order (-1 when outside)."""
    out = []
    for tz, h, m in EVENTS:
        local = dt.datetime(day.year, day.month, day.day, h, m, tzinfo=ZoneInfo(tz))
        utc = local.astimezone(dt.timezone.utc)
        n = (utc.hour * 60 + utc.minute) // 5 - FIRST5
        out.append(n if 0 <= n < N5 else -1)
    return out


def design(day, p):
    """FFF regressors over the window's intervals of `day` (168, 1 + 2p + 2 len(EVENTS)): constant, cos and sin of
    2 pi j n / 288 for j = 1..p, and for each event dummies for its interval and the next."""
    n = FIRST5 + np.arange(N5)
    cols = [np.ones(N5)]
    for j in range(1, p + 1):
        cols += [np.cos(2 * np.pi * j * n / DAY5), np.sin(2 * np.pi * j * n / DAY5)]
    for e in event_intervals(day):
        for lag in (0, 1):
            dmy = np.zeros(N5)
            if 0 <= e + lag < N5:
                dmy[e + lag] = 1.0
            cols.append(dmy)
    return np.column_stack(cols)


def fff_fit(days, r5s, rvs):
    """Per currency, the FFF regression (eq. 4) on the calibration days: r5s (n_days, 168, k) 5-minute returns,
    rvs (n_days, k) the days' realised volatilities. Returns (P chosen by BIC, coefficients (k, 1 + 2P + dummies))."""
    k = r5s.shape[2]
    rbar = r5s.reshape(-1, k).mean(axis=0)
    dev = np.where(np.abs(r5s) < INLIER, 0.0, r5s) - rbar
    y = 2 * np.log(np.abs(dev)) - np.log(rvs[:, None, :] ** 2 / N5)
    best = None
    for p in range(1, P_MAX + 1):
        x = np.vstack([design(d, p) for d in days])
        nobs = x.shape[0]
        coefs, bic = [], 0.0
        for i in range(k):
            beta, *_ = np.linalg.lstsq(x, y[:, :, i].ravel(), rcond=None)
            rss = float(((y[:, :, i].ravel() - x @ beta) ** 2).sum())
            bic += nobs * np.log(rss / nobs) + x.shape[1] * np.log(nobs)
            coefs.append(beta)
        if best is None or bic < best[0]:
            best = (bic, p, np.array(coefs))
    return best[1], best[2]


def pattern(day, p, coefs):
    """s(n) on `day` (168, k): exp(f / 2) without the constant, scaled so that s^2 averages one over the window."""
    x = design(day, p)
    f = x[:, 1:] @ coefs[:, 1:].T
    s = np.exp(f / 2)
    return s / np.sqrt((s ** 2).mean(axis=0))


def hourly_corr(days, r30s, rvs, p, coefs):
    """Correlation by hour of the window (14, k, k) of the 30-second returns divided by the day's level and the
    pattern, over the calibration days."""
    z = []
    for d, r30, rv in zip(days, r30s, rvs):
        s = np.repeat(pattern(d, p, coefs), 10, axis=0)               # each 30-s return in its 5-minute interval
        z.append(r30 / (rv[None, :] / np.sqrt(N30) * s))
    z = np.array(z)                                                     # (n_days, 1680, k)
    per_hour = N30 // (H1 - H0)
    return np.array([np.corrcoef(z[:, h * per_hour:(h + 1) * per_hour].reshape(-1, z.shape[2]), rowvar=False)
                     for h in range(H1 - H0)])


@dataclasses.dataclass
class Forecast:
    day: object
    var: np.ndarray        # (k,) the day's variance forecast over the window, bp^2
    s: np.ndarray          # (168, k) the intraday pattern
    corr: np.ndarray       # (14, k, k) hourly correlations
    p: int                 # FFF harmonics
    har: np.ndarray        # (k, 4) HAR coefficients
    har_sd: np.ndarray     # (k,) HAR residual s.d.

    def cov5(self):
        """(168, k, k) covariance per second (bp^2 / s) in each 5-minute interval."""
        vol = np.sqrt(self.var)[None, :] * self.s                       # (168, k)
        hour = np.arange(N5) // 12
        return np.einsum("ni,nij,nj->nij", vol, self.corr[hour], vol) / W

    def daily(self):
        """The day's covariance over the window, bp^2."""
        return self.cov5().sum(axis=0) * 300.0


class Model:
    """Walk-forward forecasts over the complete trading days from HAR_FIRST, with values cached in `cache_dir`."""

    def __init__(self, days, cache_dir):
        self.days = list(days)
        self.cache_dir = Path(cache_dir)
        self.cache_dir.mkdir(parents=True, exist_ok=True)
        self._r30 = {}

    def r30(self, day):
        if day not in self._r30:
            self._r30[day] = returns30(values30(day, self.cache_dir))
        return self._r30[day]

    def forecast(self, day, cal_days=20):
        i = self.days.index(day)
        hist = self.days[:i]
        rv_hist = np.array([realised_vol(self.r30(d)) for d in hist])
        var, coef, sd = har_forecast(rv_hist)
        cal = hist[-cal_days:]
        r30s = [self.r30(d) for d in cal]
        rvs = np.array([realised_vol(r) for r in r30s])
        p, fc = fff_fit(cal, np.array([returns5(r) for r in r30s]), rvs)
        corr = hourly_corr(cal, r30s, rvs, p, fc)
        return Forecast(day, var, pattern(day, p, fc), corr, p, coef, sd)


# ---- the desk's time-dependent Riccati -------------------------------------------------------------------------------

@njit(cache=True)
def _rhs(a, b, h, m, c1, t3, da, db):
    d = a.shape[0]
    ma = m @ a
    ama = a @ ma
    g = c1 + m @ b
    for i in range(d):
        for j in range(d):
            da[i, j] = ama[i, j] - h[i, j]
            for l in range(d):
                g[i] += t3[i, j, l] * a[j, l]
    for i in range(d):
        s = 0.0
        for j in range(d):
            s += a[i, j] * g[j]
        db[i] = s


@njit(cache=True)
def _day_rk4(h_int, steps_int, dt_s, m, c1, t3, a_end, b_end, store_every):
    """Backward RK4 over len(h_int) intervals of steps_int steps of dt_s, (gamma / 2) Sigma = h_int[k] in interval k;
    A and B stored every store_every steps from the start (index 0) to the end of the day."""
    n_int, d = h_int.shape[0], a_end.shape[0]
    n_steps = n_int * steps_int
    out_a = np.zeros((n_steps // store_every + 1, d, d))
    out_b = np.zeros((n_steps // store_every + 1, d))
    a, b = a_end.copy(), b_end.copy()
    out_a[-1], out_b[-1] = a, b
    k1a, k2a, k3a, k4a = np.empty((d, d)), np.empty((d, d)), np.empty((d, d)), np.empty((d, d))
    k1b, k2b, k3b, k4b = np.empty(d), np.empty(d), np.empty(d), np.empty(d)
    hs = -dt_s
    for s in range(n_steps - 1, -1, -1):
        h = h_int[s // steps_int]
        _rhs(a, b, h, m, c1, t3, k1a, k1b)
        _rhs(a + hs / 2 * k1a, b + hs / 2 * k1b, h, m, c1, t3, k2a, k2b)
        _rhs(a + hs / 2 * k2a, b + hs / 2 * k2b, h, m, c1, t3, k3a, k3b)
        _rhs(a + hs * k3a, b + hs * k3b, h, m, c1, t3, k4a, k4b)
        a = a + hs / 6 * (k1a + 2 * k2a + 2 * k3a + k4a)
        b = b + hs / 6 * (k1b + 2 * k2b + 2 * k3b + k4b)
        a = (a + a.T) / 2
        if s % store_every == 0:
            out_a[s // store_every], out_b[s // store_every] = a, b
    return out_a, out_b


def day_coefficients(cal, cov5, gamma, mu=None, dt_s=RIC_DT, store_s=STORE):
    """A(t), B(t) every store_s seconds from 07:00 to 21:00 (n, d, d), (n, d) for the 5-minute covariances cov5 (168, d,
    d) (the flow, hedging cost and adverse selection of `cal`, as theory.riccati)."""
    classes = flow.classes(cal.pair_scale, cal.la_rate, mu)
    p = vr.pieces(classes, np.zeros(classes["lam"].size, np.int64), 1, cal.eta, cov5[-1], gamma)
    m = p["n_inv"] + p["m_t"][0]
    a_end, b_end = theory.riccati(classes, cov5[-1], cal.eta, gamma)
    # RK4 step: at most dt_s, and at most half the inverse of the fastest relaxation rate over the day (the most
    # volatile interval), so that a large gamma cannot make the integration unstable
    peak = int(np.argmax(np.einsum("nii->n", np.asarray(cov5))))
    a_peak, _ = theory.riccati(classes, cov5[peak], cal.eta, gamma)
    omega = float(np.linalg.eigvals(m @ a_peak).real.max())
    per_store = max(int(np.ceil(store_s / min(dt_s, 0.5 / omega))), 1)  # steps between stored nodes
    steps_int = per_store * int(round(300 / store_s))
    return _day_rk4(gamma / 2 * np.asarray(cov5), steps_int, 300.0 / steps_int, m, p["c1_t"][0], p["t_t"][0], a_end,
                    b_end, per_store)
