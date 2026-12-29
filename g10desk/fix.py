"""M13: client orders at the WM/R 4 pm London fix, as a risk transfer, on real ticks around the fix.

A client asks the desk to buy (sign +1) or sell N USD m of a currency at the fix rate F. F is taken as the median of the
1-second mid over WM/R's five-minute window, 15:57:30-16:02:30 London (the window the 2015 reform introduced), here
the median of the desk's displaced mid, so that the desk's own trading moves it. The desk executes N in the market on a
schedule and owes the client N at F. Policies differ only in the schedule: all inside the window (a TWAP over it), a
share phi pre-hedged over the 15 minutes before the window (FX Global Code, Principle 11: pre-hedging only in the
client's interest; the limit is phi N), or nothing until the window has closed (the desk carries the risk and the
client gets the fix without the desk's impact).

Impact is the Obizhaeva-Wang displacement of C6's world: a trade of q USD m moves the currency's price by kappa q bp,
of which theta stays and the rest decays at rate beta; trades pay the half-spread of the data and kappa q / 2 bp of
book walking. With F0 the fix without the desk's trading (the median of the undisplaced mid), the desk's P&L on the
order splits exactly into
    fix impact borne by the client   s N (F - F0)
    market move from trade to fix    s sum_t q_t (F0 - S_t)
    execution cost                   - s sum_t q_t S_t c_t  (c_t: half-spread, displacement and book walking, bp/1e4)
with S_t the undisplaced mid, q_t >= 0 the amounts traded (sum N), s the client's side, all in USD (order notional
times rate). Order sizes and impact parameters are assumptions (no public source gives a dealer's fix flow); every
result is reported for each.
"""
import dataclasses
import datetime as dt

import numpy as np
from scipy.signal import lfilter

from g10desk import market

WINDOW_S = 150                                  # half the five-minute window, seconds
PRE_S = 900                                     # pre-hedging runs over the 15 minutes before the window
POST_S = 600                                    # "after the fix": a TWAP over the 10 minutes after the window


def uk_summer(day):
    """British summer time: from the last Sunday of March to the last Sunday of October."""
    def last_sunday(month):
        d = dt.date(day.year, month, 31)
        return d - dt.timedelta(days=(d.weekday() + 1) % 7)
    return last_sunday(3) <= day < last_sunday(10)


def fix_hour_utc(day):
    return 15 if uk_summer(day) else 16


@dataclasses.dataclass
class Impact:
    kappa: float = 0.005                        # bp per USD m (EUR; the C6 world)
    beta: float = 1000 / 86_400                 # decay of the transient part, 1/s
    theta: float = 0.0                          # permanent share


def schedule(policy, n_rows, fix_row, notional, phi=0.0):
    """Amounts (USD m, >= 0) traded each second. policy: "window", "pre" (phi of the order over the 15 minutes before
    the window, the rest in it) or "after"."""
    q = np.zeros(n_rows)
    w0, w1 = fix_row - WINDOW_S, fix_row + WINDOW_S
    if policy == "after":
        q[w1:w1 + POST_S] = notional / POST_S
        return q
    pre = phi * notional if policy == "pre" else 0.0
    if pre > 0:
        q[w0 - PRE_S:w0] = pre / PRE_S
    q[w0:w1] += (notional - pre) / (w1 - w0)
    return q


def run(mid, half_spread_bp, fix_row, q, side, imp):
    """One order on one currency's 1-second mid path. Returns F, F0, the desk's P&L and its three parts (USD per USD m
    of notional, i.e. units of the rate times 1e6 cancel: everything is in USD m), and the pre-hedge exposure."""
    fade = np.exp(-imp.beta)
    # displacement before second t's trade: transient x_t = fade (x_{t-1} + y_{t-1}), y the transient kick; permanent
    # part the running sum of earlier kicks
    y = (1.0 - imp.theta) * imp.kappa * side * q
    x = lfilter([0.0, fade], [1.0, -fade], y)
    p = imp.theta * imp.kappa * side * (np.cumsum(q) - q)
    disp = x + p
    cost = half_spread_bp + side * disp + imp.kappa * q / 2      # bp a unit traded: half-spread, displacement, book walk
    window = slice(fix_row - WINDOW_S, fix_row + WINDOW_S)
    shown = mid * (1.0 + disp * 1e-4)
    f, f0 = float(np.median(shown[window])), float(np.median(mid[window]))
    notional = q.sum()
    client = side * notional * (f - f0)
    move = side * float(np.sum(q * (f0 - mid)))
    execution = -float(np.sum(q * mid * cost * 1e-4))
    pnl = side * notional * f - side * float(np.sum(q * mid * (1.0 + side * cost * 1e-4)))
    pre_exposure = float(q[:fix_row - WINDOW_S].sum())
    return dict(fix=f, fix0=f0, pnl=pnl, client_impact=client, market_move=move, execution=execution,
                pre_exposure=pre_exposure)


def day_paths(day, step_ms=1000):
    """The nine USD pairs on a 1-second grid over the hour before and the hour of the fix, and the fix's row."""
    h = fix_hour_utc(day)
    w = market.Window(day, h - 1, h, step_ms=step_ms, loader=market.ticks_hd)
    fix_ms = int(dt.datetime(day.year, day.month, day.day, h, tzinfo=dt.timezone.utc).timestamp() * 1000)
    return w, int(np.searchsorted(w.t_ms, fix_ms))
