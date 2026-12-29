"""Desk replay, Dash version (mock-up for the framework choice).  python dashboard/dash_app.py  ->  http://127.0.0.1:8050"""
import sys
from pathlib import Path

from dash import Dash, Input, Output, State, dash_table, dcc, html

sys.path.insert(0, str(Path(__file__).resolve().parent))
from common import INK2, PAIRS, Replay                                # noqa: E402

RESULTS = Path(__file__).resolve().parents[1] / "results"
rp = Replay(RESULTS / "replays" / sys.argv[sys.argv.index("--day") + 1] if "--day" in sys.argv else RESULTS / "replays" / "2026-06-17")
STEP = 6                                                               # one minute of 10-second snapshots
app = Dash(__name__, title="Desk replay (Dash)")
card = {"background": "#fcfcfb", "border": "1px solid #e1e0d9", "borderRadius": "8px", "padding": "8px"}
app.layout = html.Div(style={"fontFamily": "system-ui, Segoe UI, sans-serif", "background": "#f9f9f7",
                             "padding": "16px", "maxWidth": "1400px", "margin": "0 auto"}, children=[
    html.H2(rp.title("Dash"), style={"margin": "0 0 4px"}),
    html.Div("Real Dukascopy mids; simulated client flow (one stream); multi-currency rule with adverse selection "
             "priced in and last look. No P&L figure here is a measurement.", style={"color": INK2}),
    html.Div(style={"display": "flex", "gap": "12px", "alignItems": "center", "margin": "12px 0"}, children=[
        html.Button("Play", id="play", n_clicks=0),
        html.Div(dcc.Slider(id="t", min=0, max=rp.n - 1, step=STEP, value=rp.start_index(), updatemode="mouseup",
                            marks={i: rp.label(i)[:5] for i in range(0, rp.n, 360)}), style={"flex": "1"}),
        dcc.Dropdown(id="pair", options=list(PAIRS), value="EURUSD", clearable=False, style={"width": "130px"}),
        dcc.Interval(id="tick", interval=600, disabled=True)]),
    html.Div(id="kpis", style={"display": "grid", "gridTemplateColumns": "repeat(6, 1fr)", "gap": "8px"}),
    html.Div(style={"display": "grid", "gridTemplateColumns": "1fr 1fr", "gap": "12px", "marginTop": "12px"},
             children=[html.Div(dcc.Graph(id="pos"), style=card), html.Div(dcc.Graph(id="pnl"), style=card),
                       html.Div(dcc.Graph(id="ladder"), style=card),
                       html.Div(dcc.Graph(id="marks", figure=rp.fig_markouts()), style=card)]),
    html.H4("Blotter (latest 15 up to the replay time)"),
    dash_table.DataTable(id="blotter", style_cell={"fontFamily": "system-ui", "fontSize": 12, "padding": "4px"},
                         style_header={"fontWeight": "600"}),
])


@app.callback(Output("tick", "disabled"), Output("play", "children"), Input("play", "n_clicks"))
def toggle(n):
    playing = n % 2 == 1
    return not playing, "Pause" if playing else "Play"


@app.callback(Output("t", "value"), Input("tick", "n_intervals"), State("t", "value"), prevent_initial_call=True)
def advance(_, i):
    return min(i + STEP, rp.n - 1)


@app.callback(Output("kpis", "children"), Output("pos", "figure"), Output("pnl", "figure"),
              Output("ladder", "figure"), Output("blotter", "data"), Input("t", "value"), Input("pair", "value"))
def update(i, pair):
    tiles = [html.Div([html.Div(k, style={"color": INK2, "fontSize": 12}), html.Div(v, style={"fontSize": 22})],
                      style=card) for k, v in rp.kpis(i).items()]
    return tiles, rp.fig_positions(i), rp.fig_pnl(i), rp.fig_ladder(i, pair), rp.blotter(i)


if __name__ == "__main__":
    app.run(port=8050, debug=False)
