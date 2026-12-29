"""The risk-return frontier's interpolation (scripts/frontier.py)."""
import importlib.util
from pathlib import Path

import numpy as np

spec = importlib.util.spec_from_file_location("frontier", Path(__file__).resolve().parents[1] / "scripts" / "frontier.py")
frontier = importlib.util.module_from_spec(spec)
spec.loader.exec_module(frontier)


def test_the_pnl_at_a_risk_is_linear_between_the_bracketing_points_and_undefined_outside_the_curve():
    risk = np.array([400.0, 300.0, 200.0, 100.0])                    # falls with gamma
    tot = np.array([10.0, 8.0, 5.0, 1.0])
    assert frontier.at_risk(250.0, tot, risk) == 6.5
    assert frontier.at_risk(300.0, tot, risk) == 8.0
    assert frontier.at_risk(400.0, tot, risk) == 10.0
    assert frontier.at_risk(100.0, tot, risk) == 1.0
    assert np.isnan(frontier.at_risk(450.0, tot, risk)) and np.isnan(frontier.at_risk(50.0, tot, risk))
