"""The pair universe: nine USD pairs and seven crosses, each cross a product of two USD legs."""

USD_PAIRS = ("EURUSD", "USDJPY", "GBPUSD", "AUDUSD", "USDCAD", "USDCHF", "NZDUSD", "USDNOK", "USDSEK")
CROSSES = ("EURJPY", "EURGBP", "EURCHF", "EURNOK", "EURSEK", "GBPJPY", "AUDJPY")
PAIRS = USD_PAIRS + CROSSES
CURRENCIES = ("USD", "EUR", "JPY", "GBP", "AUD", "CAD", "CHF", "NZD", "NOK", "SEK")


def base(pair):
    return pair[:3]


def quote(pair):
    return pair[3:]


def usd_leg(ccy):
    """The USD pair holding `ccy` and the exponent that turns it into the price of one `ccy` in USD."""
    if ccy + "USD" in USD_PAIRS:
        return ccy + "USD", 1
    if "USD" + ccy in USD_PAIRS:
        return "USD" + ccy, -1
    raise KeyError(ccy)


def legs(cross):
    """((pair, exponent), (pair, exponent)) with cross = pair1**e1 * pair2**e2.

    BASE/QUOTE = (BASE in USD) / (QUOTE in USD), e.g. EURGBP = EURUSD * GBPUSD**-1, EURJPY = EURUSD * USDJPY.
    """
    p1, e1 = usd_leg(base(cross))
    p2, e2 = usd_leg(quote(cross))
    return (p1, e1), (p2, -e2)


def point_scale(pair):
    """Dukascopy's integer price points per unit of price: 1e3 for JPY-quoted pairs, 1e5 otherwise."""
    return 1_000 if quote(pair) == "JPY" else 100_000
