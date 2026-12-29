"""Robustness and sensitivity (docs/prereg.md; docs/assumptions.md): each comparison's mean daily P&L difference under
its base run and under every variant that has run, and whether its sign holds in all of them (the registered rule: a
conclusion is robust only when its sign holds in every run). Thousand USD a day, simulated client flow.

    python scripts/sensitivity_report.py
"""
import json
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
FULL = ROOT / "results" / "full"
OUT = FULL / "sensitivity.json"
# comparison ids, the family key in comparisons.json, the base folder and the prefixes of its variant folders
GROUPS = [(("C1", "C2", "C3", "C4"), "comparisons", "apr-jun", ("robust-capacity-", "robust-hit-", "robust-informed-",
                                                                "robust-spread-", "robust-placebo", "sens-core-")),
          (("C5",), "comparisons", "c5-reputation", ("robust-c5-reputation-", "sens-c5-")),
          (("C7",), "comparisons", "c7-clients", ("robust-c7-clients-",)),
          (("C8",), "comparisons", "c8-memory", ("robust-c8-memory-", "c8-placebo-poisson")),
          (("C9",), "comparisons", "c9-signal", ("robust-c9-signal-", "c9-placebo")),
          (("C10",), "comparisons", "c10-hit-ratio", ("robust-c10-hit-ratio-", "sens-c10-")),
          (("C11",), "comparisons", "c11-policy-search", ("robust-c11-policy-search-",)),
          (("I2",), "third", "i-dec-mar", ("sens-i2-",))]


def load(folder, key):
    p = FULL / folder / "comparisons.json"
    return json.loads(p.read_text()).get(key, {}) if p.exists() else None


def main():
    out = {}
    for ids, key, base, prefixes in GROUPS:
        folders = sorted({f.name for pre in prefixes for f in FULL.glob(f"{pre}*") if f.is_dir()})
        base_c = load(base, key)
        for cid in ids:
            b = (base_c or {}).get(cid)
            if not b or b.get("invalid"):
                out[cid] = dict(base="not run" if not b else "invalid")
                continue
            runs, placebos = {}, {}
            for f in folders:
                c = (load(f, key) or {}).get(cid)
                if c and not c.get("invalid"):
                    (placebos if "placebo" in f else runs)[f] = dict(mean_usd_k=c["mean_usd_k"], se_usd_k=c["se_usd_k"],
                                                                    p=c["p"], n_days=c["n_days"])
            signs = [b["mean"] > 0] + [r["mean_usd_k"] > 0 for r in runs.values()]
            out[cid] = dict(base=dict(folder=base, mean_usd_k=b["mean_usd_k"], se_usd_k=b["se_usd_k"], p=b["p"]),
                            variants=runs, n_variants=len(runs), sign_holds=bool(all(signs) or not any(signs)),
                            placebos=placebos)
            print(f"{cid}: base {b['mean_usd_k']:+.2f} +- {b['se_usd_k']:.2f}; sign holds in "
                  f"{sum(s == signs[0] for s in signs) - 1} of {len(runs)} variants; placebos "
                  f"{ {f: round(r['mean_usd_k'], 2) for f, r in placebos.items()} }", flush=True)
    OUT.write_text(json.dumps(dict(note="thousand USD a day, simulated client flow; robust when the sign holds in the "
                                        "base run and every variant", comparisons=out), indent=1))


if __name__ == "__main__":
    main()
