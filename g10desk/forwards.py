"""M14: outright forwards and FX swaps by covered interest parity from the official overnight rates
(g10desk/data/rates.py), with a stated cross-currency basis.

Conventions. Each currency's overnight rate r (percent a year) compounds daily over the tenor's calendar days on its
money-market day count (ACT/360: USD, EUR, JPY, CHF, NOK, SEK; ACT/365: GBP, AUD, CAD, NZD), held flat at today's
fixing: a stated simplification, no OIS term curve. The basis b (bp a year) is added to the non-USD currency's rate,
the convention for cross-currency basis against USD (b < 0 makes USD dearer to borrow through the swap). For a pair
BASE/QUOTE at spot S (QUOTE per BASE):
    F = S G_quote(T) / G_base(T),   G_c(T) = (1 + (r_c + b_c / 100) / (100 D_c)) ** days,
forward points F - S. A cross is the product of its USD legs at spot and forward alike. Identities (tests):
a forward plus a base-currency deposit replicates a quote-currency deposit; a cross equals the product of its legs;
an FX swap (spot leg, forward leg) nets to the points.
"""
import numpy as np

DAYCOUNT = {"USD": 360, "EUR": 360, "JPY": 360, "CHF": 360, "NOK": 360, "SEK": 360, "GBP": 365, "AUD": 365, "CAD": 365,
            "NZD": 365}


def growth(rate_pct, ccy, days, basis_bp=0.0):
    """Value at T of one unit of `ccy` deposited today at its overnight rate (plus basis), compounded daily."""
    return (1.0 + (rate_pct + basis_bp / 100.0) / (100.0 * DAYCOUNT[ccy])) ** days


def forward(spot, base, quote, rates, days, basis=None):
    """Outright forward of BASE/QUOTE (quote currency per base unit) for `days` calendar days. rates: percent a year
    by currency; basis: bp a year by currency (applied to non-USD currencies only)."""
    basis = basis or {}
    g_q = growth(rates[quote], quote, days, 0.0 if quote == "USD" else basis.get(quote, 0.0))
    g_b = growth(rates[base], base, days, 0.0 if base == "USD" else basis.get(base, 0.0))
    return spot * g_q / g_b


def points(spot, base, quote, rates, days, basis=None):
    return forward(spot, base, quote, rates, days, basis) - spot


def basis_sensitivity(spot, base, quote, rates, days, ccy, bp=1.0):
    """Change in the outright for a 1 bp a year change in `ccy`'s basis (quote currency per base unit)."""
    up = forward(spot, base, quote, rates, days, {ccy: bp})
    return up - forward(spot, base, quote, rates, days)


def value(notional, strike, spot, base, quote, rates, days, basis=None):
    """Today's value, in quote currency, of receiving `notional` BASE and paying notional x strike QUOTE in `days`:
    notional (F - K) discounted at the quote currency's growth."""
    g_q = growth(rates[quote], quote, days, 0.0 if quote == "USD" else (basis or {}).get(quote, 0.0))
    return notional * (forward(spot, base, quote, rates, days, basis) - strike) / g_q


def spot_delta(notional, base, rates, days, basis=None):
    """Base-currency amount to sell spot to hedge a long forward: the notional discounted at the base currency's growth."""
    return notional / growth(rates[base], base, days, 0.0 if base == "USD" else (basis or {}).get(base, 0.0))
