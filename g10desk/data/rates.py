"""Official overnight rates for M14 (forwards), from the files in data/raw/rates, each downloaded once from its
administrator's free public endpoint (no login, no key):

    USD  SOFR    New York Fed, markets.newyorkfed.org/api/rates/secured/sofr/search.json
    EUR  ESTR    ECB data portal, data-api.ecb.europa.eu/service/data/EST/B.EU000A2X2A25.WT
    GBP  SONIA   Bank of England database, series IUDSOIA
    JPY  TONA    Bank of Japan, FM01'STRDCLUCON (uncollateralised overnight call rate, average)
    CHF  SARON   Swiss National Bank data portal, cube snbgwdzid, item SARON
    AUD  cash    Reserve Bank of Australia, table F1, FIRMMCRID (interbank overnight cash rate)
    CAD  CORRA   Bank of Canada Valet, AVG.INTWO
    NOK  NOWA    Norges Bank, SHORT_RATES B.NOWA.ON.R
    SEK  SWESTR  Riksbank, api.riksbank.se/swestr/v1
    NZD  OCR     Bank for International Settlements, stats.bis.org/api/v1/data/WS_CBPOL/D.NZ (central bank policy
                 rates, source Reserve Bank of New Zealand)

NZD's rate is the RBNZ's official cash rate, the policy rate the BIS republishes, not a transaction-based overnight
fixing like the other eight: the RBNZ's own overnight-rate file sits behind a browser check, which is not worked around.
Rates are percent a year as published; a day without a fixing (a local holiday) carries the last one.
"""
import json
import re
from pathlib import Path

import pandas as pd

RAW = Path(__file__).resolve().parents[2] / "data" / "raw" / "rates"
SOURCES = {"USD": "SOFR", "EUR": "ESTR", "GBP": "SONIA", "JPY": "TONA", "CHF": "SARON", "AUD": "RBA cash rate",
           "CAD": "CORRA", "NOK": "NOWA", "SEK": "SWESTR", "NZD": "RBNZ official cash rate (BIS)"}


def _sofr():
    d = json.loads((RAW / "sofr.json").read_text())["refRates"]
    return pd.Series({r["effectiveDate"]: float(r["percentRate"]) for r in d})


def _estr():
    df = pd.read_csv(RAW / "estr.csv")
    return pd.Series(df["OBS_VALUE"].to_numpy(float), index=df["TIME_PERIOD"])


def _sonia():
    df = pd.read_csv(RAW / "sonia.csv")
    return pd.Series(df["IUDSOIA"].to_numpy(float), index=pd.to_datetime(df["DATE"], format="%d %b %Y").dt.strftime(
        "%Y-%m-%d"))


def _tona():
    t = (RAW / "tona.html").read_text(encoding="shift_jis", errors="ignore")
    rows = re.findall(r"(\d{4})/(\d{2})/(\d{2})\s*</t[dh]>\s*<td[^>]*>\s*([-\d.]+)", t)
    return pd.Series({f"{y}-{m}-{d}": float(v) for y, m, d, v in rows})


def _saron():
    lines = (RAW / "saron_snb.csv").read_text(encoding="utf-8-sig").splitlines()
    out = {}
    for line in lines:
        parts = [p.strip('"') for p in line.split(";")]
        if len(parts) == 3 and parts[1] == "SARON" and parts[2]:
            out[parts[0]] = float(parts[2])
    return pd.Series(out)


def _aud():
    lines = (RAW / "rba_f1_daily.csv").read_text(encoding="utf-8-sig").splitlines()
    head = next(l for l in lines if l.startswith("Series ID")).split(",")
    col = head.index("FIRMMCRID")
    out = {}
    for line in lines:
        parts = line.split(",")
        if re.match(r"\d{2}-[A-Za-z]{3}-\d{4}$", parts[0]) and len(parts) > col and parts[col]:
            out[pd.to_datetime(parts[0], format="%d-%b-%Y").strftime("%Y-%m-%d")] = float(parts[col])
    return pd.Series(out)


def _corra():
    obs = json.loads((RAW / "corra.json").read_text())["observations"]
    return pd.Series({o["d"]: float(o["AVG.INTWO"]["v"]) for o in obs if o.get("AVG.INTWO", {}).get("v")})


def _nowa():
    df = pd.read_csv(RAW / "nowa.csv", sep=";")
    return pd.Series(df["OBS_VALUE"].to_numpy(float), index=df["TIME_PERIOD"])


def _swestr():
    d = json.loads((RAW / "swestr.json").read_text())
    return pd.Series({r["date"]: float(r["rate"]) for r in d})


def _nzd():
    df = pd.read_csv(RAW / "bis_cbpol_nz.csv")
    return pd.Series(df["OBS_VALUE"].to_numpy(float), index=df["TIME_PERIOD"])


PARSERS = {"USD": _sofr, "EUR": _estr, "GBP": _sonia, "JPY": _tona, "CHF": _saron, "AUD": _aud, "CAD": _corra,
           "NOK": _nowa, "SEK": _swestr, "NZD": _nzd}


def overnight(start="2025-10-01", end="2026-10-31"):
    """Percent a year by date (rows, business days of any market) and currency (columns); gaps carry the last fixing."""
    cols = {}
    for ccy, parse in PARSERS.items():
        s = parse()
        s.index = pd.to_datetime(s.index)
        cols[ccy] = s.sort_index()
    df = pd.DataFrame(cols).sort_index().ffill()
    return df.loc[start:end]


def term_proxy(df, window=5):
    """The term rate a forward uses: the median of the last `window` business days' fixings, so that a one-day turn
    (SWESTR printed -6.03% on 30 Dec 2025 on thin year-end volume) does not move a three-month curve; a policy move is
    taken up after three days."""
    return df.rolling(window, min_periods=1).median()


def sources():
    """Provenance per currency: the series, its observations in the files, the first and last fixing."""
    out = {}
    for ccy, parse in PARSERS.items():
        s = parse().sort_index()
        out[ccy] = dict(series=SOURCES[ccy], n=int(s.size), first=[str(s.index[0]), float(s.iloc[0])],
                        last=[str(s.index[-1]), float(s.iloc[-1])])
    return out
