"""The primary days whose histdata stamps are whole seconds, and every Apr-Jun comparison without them (a sensitivity
check outside the registration, which keeps every day: docs/prereg.md, correction of 2 Nov 2026).

A day counts as whole-second when, in every one of the nine USD pairs, fewer than half of its ticks carry a nonzero
millisecond. Each comparison of holm.json (first family) and holm2.json (second) is recomputed from its folder's
runs.parquet with all days and without those days, with Holm's correction within the family as registered.

    python scripts/whole_second_days.py
"""
import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd
import pyarrow.parquet as pq

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from g10desk import analysis                                        # noqa: E402
from g10desk.data import histdata as hd                              # noqa: E402
from g10desk.universe import USD_PAIRS                               # noqa: E402

FULL = ROOT / "results" / "full"
OUT = FULL / "whole_second_days.json"


def ms_share(day):
    shares = {}
    for pair in USD_PAIRS:
        ts = pq.read_table(hd.parquet_path(pair, day), columns=["ts_ms"])["ts_ms"].to_numpy()
        shares[pair] = float(np.mean(ts % 1000 != 0))
    return shares


def family(holm_file, drop):
    h = json.loads((FULL / holm_file).read_text())["comparisons"]
    alls, excl, folders = {}, {}, {}
    for cid, r in h.items():
        folder = Path(r["folder"])
        folder = folder if folder.is_absolute() else ROOT / folder
        runs = pd.read_parquet(folder / "runs.parquet")
        sel = {cid: (r["a"], r["b"])}
        alls[cid] = analysis.analyse(runs, sel)[cid]
        excl[cid] = analysis.analyse(runs[~runs["day"].isin(drop)], sel)[cid]
        folders[cid] = folder.name
    analysis._holm_valid(alls)
    analysis._holm_valid(excl)
    out, changes = {}, 0
    for cid in h:
        a, e = alls[cid], excl[cid]
        same = (a.get("invalid") == e.get("invalid") and a["holm_reject_at_5pct"] == e["holm_reject_at_5pct"]
                and (a.get("invalid") or (a["mean"] > 0) == (e["mean"] > 0)))
        changes += not same
        out[cid] = dict(folder=folders[cid], all_days=a, without=e, verdict_changes=not same)
    return dict(comparisons=out, verdict_changes=changes)


def main():
    days = json.loads((FULL / "apr-jun" / "comparisons.json").read_text())["days"]
    shares = {d: ms_share(pd.Timestamp(d).date()) for d in days}
    whole = sorted(d for d, s in shares.items() if max(s.values()) < 0.5)
    result = dict(primary_days=len(days), whole_second_days=whole,
                  ms_share_on_those_days={d: shares[d] for d in whole},
                  min_ms_share_on_other_days=min(min(s.values()) for d, s in shares.items() if d not in whole),
                  first_family=family("holm.json", set(whole)), second_family=family("holm2.json", set(whole)))
    OUT.write_text(json.dumps(result, indent=1))
    print(f"{len(whole)} of {len(days)} primary days whole-second: {whole}; verdict changes without them: first family "
          f"{result['first_family']['verdict_changes']}, second {result['second_family']['verdict_changes']}")


if __name__ == "__main__":
    main()
