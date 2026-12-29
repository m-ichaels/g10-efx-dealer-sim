"""Desk replay, Panel version (mock-up for the framework choice).

    python dashboard/panel_app.py            ->  http://127.0.0.1:5006 (live)
    python dashboard/panel_app.py --static   ->  results/replays/<day>/replay_panel.html (self-contained, 10-minute steps)
"""
import sys
from pathlib import Path

import pandas as pd
import panel as pn

sys.path.insert(0, str(Path(__file__).resolve().parent))
from common import INK2, PAIRS, Replay                                # noqa: E402

pn.extension("plotly", "tabulator")
STATIC = "--static" in sys.argv
RESULTS = Path(__file__).resolve().parents[1] / "results"
DAY = sys.argv[sys.argv.index("--day") + 1] if "--day" in sys.argv else None
OUT = RESULTS / "replays" / DAY if DAY else RESULTS / "replays" / "2026-06-17"
rp = Replay(OUT)
STEP = 60 if STATIC else 6                                             # 10 minutes or 1 minute of snapshots

if STATIC:
    t = pn.widgets.DiscreteSlider(name="replay time (UTC)",
                                  options={rp.label(i)[:5]: i for i in range(0, rp.n, STEP)},
                                  value=rp.start_index() // STEP * STEP)
    pair = pn.widgets.Select(name="pair", options=["EURUSD"], value="EURUSD")
else:
    t = pn.widgets.Player(name="replay", start=0, end=rp.n - 1, step=STEP, value=rp.start_index(), interval=600,
                          loop_policy="once", width=700)
    pair = pn.widgets.Select(name="pair", options=list(PAIRS), value="EURUSD", width=130)


def tiles(i):
    cells = "".join(f"<div style='background:#fcfcfb;border:1px solid #e1e0d9;border-radius:8px;padding:8px'>"
                    f"<div style='color:{INK2};font-size:12px'>{k}</div><div style='font-size:22px'>{v}</div></div>"
                    for k, v in rp.kpis(i).items())
    return pn.pane.HTML(f"<div style='display:grid;grid-template-columns:repeat(6,1fr);gap:8px'>{cells}</div>",
                        sizing_mode="stretch_width")


def blotter(i):
    return pn.widgets.Tabulator(pd.DataFrame(rp.blotter(i)), show_index=False, disabled=True,
                                sizing_mode="stretch_width", height=420)


plot = dict(sizing_mode="stretch_width")
layout = pn.Column(
    pn.pane.Markdown(f"## {rp.title('Panel')}\nReal Dukascopy mids; simulated client flow (one stream); "
                     "multi-currency rule with adverse selection priced in and last look. No P&L figure here is a "
                     "measurement."),
    pn.Row(t, pair),
    pn.bind(tiles, t),
    pn.GridBox(pn.pane.Plotly(pn.bind(rp.fig_positions, t), **plot), pn.pane.Plotly(pn.bind(rp.fig_pnl, t), **plot),
               pn.pane.Plotly(pn.bind(rp.fig_ladder, t, pair), **plot), pn.pane.Plotly(rp.fig_markouts(), **plot),
               ncols=2, sizing_mode="stretch_width"),
    pn.pane.Markdown("#### Blotter (latest 15 up to the replay time)"),
    pn.bind(blotter, t),
    sizing_mode="stretch_width", styles={"background": "#f9f9f7", "padding": "16px"})

if __name__ == "__main__":
    if STATIC:
        layout.save(OUT / "replay_panel.html", embed=True, max_states=100, title="Desk replay (Panel, static)")
        print(OUT / "replay_panel.html")
    else:
        pn.serve(layout, port=5006, show=False, title="Desk replay (Panel)")
