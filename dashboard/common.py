"""Shared data and figures for the two dashboard mock-ups (Dash and Panel): one simulated client stream replayed through
the multi-currency desk on the prototype's real session. Both apps draw exactly these figures, so the comparison is of
the frameworks only. Client flow is simulated."""
import datetime as dt
import json
import sys
from pathlib import Path

import numpy as np
import plotly.graph_objects as go

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from g10desk import flow, theory                                       # noqa: E402
from g10desk.market import CCY, PAIR_BASE, PAIR_QUOTE                  # noqa: E402
from g10desk.universe import PAIRS                                     # noqa: E402

SERIES = ["#2a78d6", "#eb6834", "#1baf7a", "#eda100", "#e87ba4", "#008300", "#6250d6", "#e34948"]
INK, INK2, MUTED, GRID, SURFACE = "#0b0b0b", "#52514e", "#898781", "#e1e0d9", "#fcfcfb"
USD_K = 100 / 1e3                                    # money unit (bp x USD m) to USD thousands
SIZES = (1, 2, 5, 10, 25, 50)
COMPONENTS = ("spread capture", "inventory", "hedging: half-spread", "hedging: impact")


def _layout(fig, title, height=300):
    fig.update_layout(title=dict(text=title, x=0, font=dict(size=14, color=INK)), height=height,
                      margin=dict(l=50, r=10, t=40, b=95), paper_bgcolor=SURFACE, plot_bgcolor=SURFACE,
                      font=dict(family="system-ui, Segoe UI, sans-serif", size=11, color=INK2),
                      legend=dict(orientation="h", y=-0.32, yanchor="top", x=0), hovermode="x unified")
    fig.update_xaxes(gridcolor=GRID, zeroline=False)
    fig.update_yaxes(gridcolor=GRID, zerolinecolor="#c3c2b7")
    return fig


class Replay:
    def __init__(self, folder=ROOT / "results" / "replays" / "2026-06-17"):
        folder = Path(folder)
        r = np.load(folder / "replay.npz")
        self.r = {k: r[k] for k in r.files}
        self.summary = json.loads((folder / "summary.json").read_text())
        self.n = len(self.r["t_ms"])
        self.tiers = [t["name"] for t in flow.TIERS]
        self.hours = (self.r["t_ms"] - self.r["t_ms"][0]) / 3.6e6 + dt.datetime.fromtimestamp(
            self.r["t_ms"][0] / 1000, dt.timezone.utc).hour

    def label(self, i):
        return dt.datetime.fromtimestamp(self.r["t_ms"][i] / 1000, dt.timezone.utc).strftime("%H:%M:%S")

    def start_index(self, hhmm=None):
        """The snapshot the dashboards open on: the replay's focus time (summary 'focus'), else 18:30 UTC."""
        hhmm = hhmm or self.summary.get("focus", "18:30")
        labels = [self.label(i)[:5] for i in range(self.n)]
        return labels.index(hhmm) if hhmm in labels else self.n // 2

    def title(self, framework):
        t0 = dt.datetime.fromtimestamp(self.r["t_ms"][0] / 1000, dt.timezone.utc)
        t1 = dt.datetime.fromtimestamp((self.r["t_ms"][-1] + 10_000) / 1000, dt.timezone.utc)
        label = self.summary.get("label")
        return f"Desk replay: {t0:%d %b %Y}, {t0:%H:%M}-{t1:%H:%M} UTC{', ' + label if label else ''} ({framework})"

    def kpis(self, i):
        q, s = self.r["q"][i], self.r["sigma"]
        done = self.r["req_t_ms"] <= self.r["t_ms"][i]
        return {"time (UTC)": self.label(i),
                "P&L, USD k (simulated flow)": f"{self.r['pnl'][i].sum() * USD_K:,.1f}",
                "gross position, USD m": f"{np.abs(q).sum():,.0f}",
                "risk, 1-h SD, USD k": f"{np.sqrt(max(q @ s @ q, 0) * 3600) * USD_K:,.1f}",
                "fills": f"{int(np.sum(done & (self.r['status'] == 1)))}",
                "last-look rejects": f"{int(np.sum(done & (self.r['status'] == 2)))}"}

    def fig_positions(self, i):
        q, lim = self.r["q"][i], float(self.r["limit"])
        fig = go.Figure(go.Bar(x=list(CCY), y=q, marker_color=[SERIES[0] if v >= 0 else SERIES[7] for v in q],
                               hovertemplate="%{x}: %{y:,.1f} USD m<extra></extra>"))
        for y in (lim, -lim):
            fig.add_hline(y=y, line=dict(color=MUTED, dash="dot", width=1))
        fig.update_yaxes(title="USD m", range=[-1.3 * max(lim, np.abs(q).max()), 1.3 * max(lim, np.abs(q).max())])
        return _layout(fig, f"Positions by currency at {self.label(i)} (dotted: {lim:g}m reference limit)")

    def fig_pnl(self, i):
        fig = go.Figure()
        for k, name in enumerate(COMPONENTS):
            fig.add_trace(go.Scatter(x=self.hours, y=self.r["pnl"][:, k] * USD_K, name=name,
                                     line=dict(color=SERIES[k], width=1.5)))
        fig.add_trace(go.Scatter(x=self.hours, y=self.r["pnl"].sum(axis=1) * USD_K, name="total",
                                 line=dict(color=INK, width=2.5)))
        fig.add_vline(x=self.hours[i], line=dict(color=MUTED, width=1))
        for x, text in ((16, "16:00 fix"), (18, "18:00 FOMC")):
            fig.add_vline(x=x, line=dict(color=MUTED, dash="dot", width=1), annotation_text=text,
                          annotation_font_size=10)
        fig.update_xaxes(title="UTC hour")
        fig.update_yaxes(title="USD k")
        return _layout(fig, "Cumulative P&L by source (simulated flow)")

    def fig_ladder(self, i, pair="EURUSD"):
        j = PAIRS.index(pair)
        q, a, b = self.r["q"][i], self.r["a"], self.r["b"]
        fig = go.Figure()
        for t in range(len(self.tiers) - 1):
            ask, bid = [], []
            for z in SIZES:
                v = np.zeros(9)
                if PAIR_BASE[j] >= 0:
                    v[PAIR_BASE[j]] -= z
                if PAIR_QUOTE[j] >= 0:
                    v[PAIR_QUOTE[j]] += z
                for out, vv in ((ask, v), (bid, -v)):
                    p = theory.inventory_cost(q, vv, z, a, b) + self.r["mu"][t, j]
                    out.append(float(theory.optimal_markup(p, self.r["alpha"][t, j], self.r["beta"][t, j])))
            fig.add_trace(go.Scatter(x=SIZES, y=ask, name=self.tiers[t], legendgroup=self.tiers[t],
                                     line=dict(color=SERIES[t], width=2), mode="lines+markers",
                                     hovertemplate="offer %{y:.2f} bp at %{x}m<extra>" + self.tiers[t] + "</extra>"))
            fig.add_trace(go.Scatter(x=SIZES, y=[-x for x in bid], name=self.tiers[t], legendgroup=self.tiers[t],
                                     showlegend=False, line=dict(color=SERIES[t], width=2, dash="dash"),
                                     mode="lines+markers",
                                     hovertemplate="bid %{y:.2f} bp at %{x}m<extra>" + self.tiers[t] + "</extra>"))
        fig.add_hline(y=0, line=dict(color=MUTED, width=1))
        fig.update_xaxes(title="size, USD m", type="log", tickvals=SIZES)
        fig.update_yaxes(title="bp from mid (solid offer, dashed bid)")
        return _layout(fig, f"{pair} price ladders by tier at {self.label(i)}", height=340)

    def fig_markouts(self):
        s = self.summary
        mk = np.array(s["policies"]["multi-currency + tier adverse selection"]["markout_bp"])
        fig = go.Figure()
        for t, name in enumerate(s["tiers"]):
            fig.add_trace(go.Scatter(x=s["markout_s"], y=mk[:, t], name=name, mode="lines+markers",
                                     line=dict(color=SERIES[t], width=2)))
        fig.add_hline(y=0, line=dict(color=MUTED, width=1))
        fig.update_xaxes(title="seconds after the fill", type="log", tickvals=[0.1, 1, 10, 60, 300])
        fig.update_yaxes(title="bp per unit, spread included")
        return _layout(fig, f"Markouts by tier, all {s['n_seeds']} streams", height=340)

    def blotter(self, i, n=15):
        r = self.r
        idx = np.nonzero((r["req_t_ms"] <= r["t_ms"][i]) & (r["status"] > 0))[0][-n:][::-1]
        rows = []
        for k in idx:
            rows.append({"time": dt.datetime.fromtimestamp(r["req_t_ms"][k] / 1000, dt.timezone.utc)
                         .strftime("%H:%M:%S.%f")[:-5],
                         "tier": self.tiers[r["req_tier"][k]], "pair": PAIRS[r["req_pair"][k]],
                         "client": "buys" if r["req_side"][k] > 0 else "sells",
                         "size, USD m": f"{r['req_z'][k]:g}", "markup, bp": f"{r['delta'][k]:.2f}",
                         "status": "filled" if r["status"][k] == 1 else "rejected at last look",
                         "spread P&L, USD": f"{r['pnl_fill'][k] * 100:,.0f}" if r["status"][k] == 1 else ""})
        return rows
