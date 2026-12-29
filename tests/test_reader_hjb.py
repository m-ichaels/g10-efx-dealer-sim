"""M9 in full: g10desk/reader_hjb.py against fx-skew-internalisation's fxmm engine's published quote tables (tests/data, from
fx-skew-internalisation's results/quotes.json), at the settings of that run."""
import json
from pathlib import Path

import numpy as np
import pytest

from g10desk import reader_hjb as rh

PUB = json.loads((Path(__file__).parent / "data" / "fxmm_quotes_a125ab5.json").read_text())


@pytest.mark.parametrize("name, adverse, readers", [("HJB_2023", False, False), ("HJB_noread", True, False),
                                                    ("HJB", True, True)])
def test_the_port_reproduces_fxmms_quote_tables_exactly(name, adverse, readers):
    m = PUB["market"]
    mp = dict(rh.FXMM_MARKET, sigma=m["sigma"], gamma=m["gamma"], psi=m["psi"])
    assert PUB["tiers"]["Q"] == rh.FXMM_CLIENT_Q
    for t, ours in zip(PUB["tiers"]["tiers"], rh.FXMM_TIERS):
        assert (t["name"], t["lambda"], tuple(t["sizes"]), tuple(t["size_w"]), t["alpha"], t["beta"], t["mu"],
                t["tau"], t["reader"], t["rho"]) == ours
    rows = rh.quotes_rows(rh.solve(mp=mp, adverse=adverse, readers=readers))
    ref = PUB["quoters"][name]
    assert len(rows) == len(ref)
    for r, (q, hedge, bid, ask) in zip(ref, rows):
        assert r["q"] == q and r["hedge"] == hedge
        assert np.array_equal(np.array(r["bid"]), bid) and np.array_equal(np.array(r["ask"]), ask)


def test_reading_withdraws_the_reader_tiers_skew():
    """With price reading the reader tier's skew slope falls about tenfold and the others' barely move."""
    m = PUB["market"]
    mp = dict(rh.FXMM_MARKET, sigma=m["sigma"], gamma=m["gamma"], psi=m["psi"])
    noread = rh.skew_slopes(rh.quotes_rows(rh.solve(mp=mp, adverse=True, readers=False)))
    read = rh.skew_slopes(rh.quotes_rows(rh.solve(mp=mp, adverse=True, readers=True)))
    assert read[3] < 0.1 * noread[3]
    assert np.allclose(read[:3], noread[:3], atol=0.003)
