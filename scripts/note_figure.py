"""The one-page note's figure (results/note/note_figure.pdf and .png), from the results files only: (a) the
pre-registered comparisons with 95% intervals after day-level pairing, (b) cumulative P&L of the base policies over
the primary sample, (c) mean daily P&L against risk carried for every base policy. Client flow is simulated."""
import json
import sys
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
FULL = ROOT / "results" / "full"
OUT = ROOT / "results" / "note"
USD_K = 100 / 1e3
INK, INK2, MUTED, GRID, AXIS = "#0b0b0b", "#52514e", "#898781", "#e1e0d9", "#c3c2b7"
BLUE, ORANGE, GREEN, GOLD, PINK = "#2a78d6", "#eb6834", "#1baf7a", "#eda100", "#e87ba4"
plt.rcParams.update({
    "font.family": ["Segoe UI", "DejaVu Sans"], "font.size": 6.6, "axes.titlesize": 7.2, "axes.titleweight": "semibold",
    "axes.titlelocation": "left", "axes.titlecolor": INK, "axes.labelcolor": INK2, "axes.edgecolor": AXIS,
    "axes.linewidth": 0.6, "xtick.color": MUTED, "ytick.color": MUTED, "xtick.major.width": 0.5,
    "ytick.major.width": 0.5, "xtick.major.size": 2, "ytick.major.size": 2, "axes.grid": True, "grid.color": GRID,
    "grid.linewidth": 0.4, "axes.spines.top": False, "axes.spines.right": False, "lines.linewidth": 1.4,
    "legend.frameon": False, "figure.facecolor": "white", "axes.facecolor": "white", "savefig.facecolor": "white"})
ORDER = ("C1", "C3", "C4", "C5", "C6", "C7", "C8", "C9", "C10", "C11")
LABEL = {"C1": "C1 multi-currency", "C3": "C3 tier pricing", "C4": "C4 last look", "C5": "C5 tolerance",
         "C6": "C6 impact-aware", "C7": "C7 toxicity + gate", "C8": "C8 Hawkes state", "C9": "C9 own-flow signal",
         "C10": "C10 hit-ratio target", "C11": "C11 policy search"}
PATHS = (("back-to-back", "back-to-back", MUTED), ("single-currency optimal", "single currency", GOLD),
         ("multi-currency optimal", "multi-currency", BLUE),
         ("multi-currency + tier adverse selection", "+ tier adverse selection", GREEN))


def load(rel):
    p = FULL / rel
    return json.loads(p.read_text()) if p.exists() else None


def spread(ys, gap):
    """Label heights for values `ys`, kept in order and at least `gap` apart, each as close to its value as possible."""
    order = np.argsort(ys)[::-1]
    out = np.array(ys, float)
    prev = np.inf
    for i in order:
        out[i] = min(out[i], prev - gap)
        prev = out[i]
    return out


def panel_a(ax, comps):
    y = np.arange(len(ORDER))[::-1]
    for yy, cid in zip(y, ORDER):
        r = comps.get(cid)
        if r is None or r.get("invalid"):
            ax.annotate("not run" if r is None else "invalid: P&L diverged", (0, yy), xytext=(4, 0),
                        textcoords="offset points", va="center", ha="left", color=MUTED, fontsize=6.2)
            continue
        m, h = r["mean"] * USD_K, 1.96 * r["se"] * USD_K
        col = (BLUE if r["mean"] > 0 else ORANGE) if r.get("holm_reject_at_5pct") else MUTED
        ax.plot([m - h, m + h], [yy, yy], color=col, lw=1.4, solid_capstyle="butt")
        ax.plot(m, yy, "o", color=col, ms=3.2, mec="white", mew=0.5)
    ax.axvline(0, color=AXIS, lw=0.7, zorder=0)
    ax.set_yticks(y, [LABEL[c] for c in ORDER])
    ax.tick_params(axis="y", length=0, colors=INK2)
    ax.grid(axis="y", visible=False)
    c2 = comps.get("C2")
    note = (f"\nC2, against back-to-back: +{c2['mean'] * USD_K:,.0f} (off scale)"
            if c2 and not c2.get("invalid") else "")
    ax.set_xlabel("A minus B, thousand USD a day, 95% interval" + note)
    ax.set_title("a  Pre-registered comparisons")


def panel_b(ax, runs):
    total = runs.groupby(["day", "policy"])["total"].mean().unstack("policy").sort_index()
    x = np.arange(1, len(total) + 1)
    paths = [(label, col, total[name].cumsum() * USD_K / 1e3) for name, label, col in PATHS if name in total]
    for _, col, cum in paths:
        ax.plot(x, cum, color=col, lw=1.3)
    ends = [cum.iloc[-1] for _, _, cum in paths]
    top = max(ends + [0.0])
    for (label, col, _), y in zip(paths, spread(ends, 0.075 * (top - min(ends + [0.0])))):
        ax.text(x[-1] + 1.5, y, label, color=col, va="center", fontsize=6.2)
    ax.axhline(0, color=AXIS, lw=0.7, zorder=0)
    ax.set_xlim(1, len(total) + 30)
    ax.set_xlabel("trading day, 1 Apr - 30 Jun 2026")
    ax.set_ylabel("cumulative P&L, USD m")
    ax.set_title("b  Cumulative P&L")


def panel_c(ax, policies):
    pts = [(n, p["risk_1h"] * USD_K, p["total"] * USD_K) for n, p in policies.items()]
    names = {"back-to-back": "back-to-back", "warehouse to a limit": "warehouse to a limit",
             "single-currency optimal": "single currency", "multi-currency optimal": "multi-currency",
             "multi-currency + tier adverse selection": "+ tier adverse selection",
             "multi-currency + tier adverse selection, no last look": "+ tier adverse selection,\nno last look"}
    ys = [ry for _, _, ry in pts]
    span = max(ys) - min(ys)
    cluster = [i for i, (_, _, ry) in enumerate(pts) if ry > min(ys) + 0.5 * span]
    label_y = dict(zip(cluster, spread([pts[i][2] for i in cluster], 0.11 * span)))
    xmax = max(rx for _, rx, _ in pts)
    for i, (n, rx, ry) in enumerate(pts):
        col = BLUE if "multi" in n else (GOLD if "single" in n else MUTED)
        ax.plot(rx, ry, "o", color=col, ms=4, mec="white", mew=0.6, zorder=3)
        if i in label_y:                                  # the crowded group: labels to the left, with leader lines
            ax.annotate(names.get(n, n), (rx, ry), xytext=(0.0, label_y[i]), textcoords="data", ha="left",
                        va="center", fontsize=6.0, color=INK2,
                        arrowprops=dict(arrowstyle="-", color=AXIS, lw=0.5, shrinkA=2, shrinkB=2))
        else:
            ha, dx = ("right", -4) if rx > 0.5 * xmax else ("left", 4)
            ax.annotate(names.get(n, n), (rx, ry), xytext=(dx, 0), textcoords="offset points", ha=ha, va="center",
                        fontsize=6.0, color=INK2)
    ax.set_xlim(-0.05 * xmax, 1.08 * xmax)
    ax.set_xlabel("risk carried, 1-hour SD (thousand USD)")
    ax.set_ylabel("mean daily P&L, thousand USD")
    ax.set_title("c  Return and risk by policy")


def main():
    OUT.mkdir(parents=True, exist_ok=True)
    holm = load("holm.json") or {"comparisons": {}}
    base = load("apr-jun/comparisons.json")
    runs_path = FULL / "apr-jun" / "runs.parquet"
    fig, axes = plt.subplots(1, 3, figsize=(7.09, 2.0), gridspec_kw=dict(width_ratios=[1.15, 1.0, 1.0]))
    panel_a(axes[0], holm["comparisons"])
    if runs_path.exists():
        panel_b(axes[1], pd.read_parquet(runs_path))
    if base:
        panel_c(axes[2], base["policies"])
    fig.tight_layout(w_pad=1.2)
    fig.savefig(OUT / "note_figure.pdf")
    fig.savefig(OUT / "note_figure.png", dpi=220)
    plt.close(fig)
    print(OUT / "note_figure.pdf")


if __name__ == "__main__":
    sys.exit(main())
