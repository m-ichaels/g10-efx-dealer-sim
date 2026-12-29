"""M14: forwards by covered interest parity (g10desk/forwards.py); parity identities exact."""
import pytest

from g10desk import forwards as fw

RATES = {"USD": 3.94, "EUR": 2.439, "GBP": 3.734, "JPY": 1.227, "CHF": -0.06, "AUD": 4.6, "CAD": 2.49, "NOK": 4.5,
         "SEK": 1.642}
BASIS = {"EUR": -12.0, "JPY": -35.0, "GBP": -5.0}


@pytest.mark.parametrize("base,quote,spot", [("EUR", "USD", 1.085), ("USD", "JPY", 151.2), ("GBP", "USD", 1.29),
                                             ("USD", "CHF", 0.86), ("EUR", "JPY", 164.05)])
@pytest.mark.parametrize("days", [1, 30, 91, 365])
def test_a_forward_replicates_from_deposits(base, quote, spot, days):
    """Borrow S quote, buy one base spot and deposit it, sell the proceeds forward: nothing is left at T."""
    f = fw.forward(spot, base, quote, RATES, days, BASIS)
    g_b = fw.growth(RATES[base], base, days, 0.0 if base == "USD" else BASIS.get(base, 0.0))
    g_q = fw.growth(RATES[quote], quote, days, 0.0 if quote == "USD" else BASIS.get(quote, 0.0))
    assert f * g_b == pytest.approx(spot * g_q, rel=1e-15)
    assert fw.points(spot, base, quote, RATES, days, BASIS) == pytest.approx(f - spot, abs=1e-15 * spot)


@pytest.mark.parametrize("days", [7, 91])
def test_a_cross_is_the_product_of_its_legs(days):
    eurusd, usdjpy = 1.085, 151.2
    cross = fw.forward(eurusd * usdjpy, "EUR", "JPY", RATES, days, BASIS)
    legs = fw.forward(eurusd, "EUR", "USD", RATES, days, BASIS) * fw.forward(usdjpy, "USD", "JPY", RATES, days, BASIS)
    assert cross == pytest.approx(legs, rel=1e-14)


def test_a_negative_basis_raises_the_eurusd_forward():
    """Lowering EUR's effective rate by the (negative) basis makes EUR cheaper to deposit, so EURUSD trades higher
    forward."""
    plain = fw.forward(1.085, "EUR", "USD", RATES, 91)
    neg = fw.forward(1.085, "EUR", "USD", RATES, 91, {"EUR": -20.0})
    assert neg > plain
    assert fw.basis_sensitivity(1.085, "EUR", "USD", RATES, 91, "EUR") < 0      # +1 bp on EUR lowers it


def test_value_at_the_fair_strike_is_zero_and_the_hedge_is_the_delta():
    s, days, n = 1.085, 91, 100.0
    k = fw.forward(s, "EUR", "USD", RATES, days, BASIS)
    assert fw.value(n, k, s, "EUR", "USD", RATES, days, BASIS) == pytest.approx(0.0, abs=1e-12)
    h = 1e-6
    num = (fw.value(n, k, s + h, "EUR", "USD", RATES, days, BASIS)
           - fw.value(n, k, s - h, "EUR", "USD", RATES, days, BASIS)) / (2 * h)
    assert num == pytest.approx(fw.spot_delta(n, "EUR", RATES, days, BASIS), rel=1e-8)


def test_a_one_day_turn_does_not_move_the_term_rate():
    import pandas as pd
    from g10desk.data import rates
    df = pd.DataFrame({"SEK": [1.65, 1.65, 1.65, -6.03, 1.67, 1.67, 1.65]})
    proxy = rates.term_proxy(df)["SEK"]
    assert proxy.min() > 1.6                                       # SWESTR's 30 Dec 2025 print is ignored
    step = rates.term_proxy(pd.DataFrame({"X": [2.0] * 5 + [2.25] * 5}))["X"]
    assert list(step.round(2)) == [2.0] * 7 + [2.25] * 3           # a 25 bp policy move is taken up on its third day


def test_day_counts():
    assert fw.growth(3.65, "GBP", 365) == pytest.approx((1 + 0.0365 / 365) ** 365)
    assert fw.growth(3.6, "USD", 360) == pytest.approx((1 + 0.036 / 360) ** 360)
