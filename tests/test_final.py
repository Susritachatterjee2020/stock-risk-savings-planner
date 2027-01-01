import json

import numpy as np
import pandas as pd
import pytest

from pipeline import final_test as ft
from pipeline import risk_model as risk
from pipeline.price_features import add_features
from pipeline.economic_data import COLUMNS as MACRO


def fake_prices(include_holdout=False):
    """Made-up prices to the end of 2026, in which calm stocks stay calm."""
    days = pd.bdate_range("2017-01-02", "2026-12-31")
    parts = []
    for i, t in enumerate(["SPY"] + [f"S{k}" for k in range(9)]):
        r = np.random.default_rng(i).normal(0, 0.004 * (i + 1), len(days))
        parts.append(pd.DataFrame({"ticker": t, "name": t, "sector": "x", "date": days, "in_index": t != "SPY",
                                   "kind": "benchmark" if t == "SPY" else "stock",
                                   "adj_close": 100 * np.exp(r.cumsum())}))
    panel = add_features(pd.concat(parts)).assign(**{c: 1.0 for c in MACRO})
    return panel if include_holdout else panel[panel["date"] < "2025-01-01"]


def test_runs_once_on_the_planned_months(tmp_path):
    path = tmp_path / "final.json"
    r = ft.run_once(path, fake_prices)
    assert r["train"][1] == "2024-10-31" and r["test"][:2] == ["2025-01-31", "2026-10-30"]
    assert r["test"][2] == 22 * 9 and set(r["error_by_year"]) == {"2025", "2026"}
    assert json.loads(path.read_text())["verdict"] == r["verdict"]
    assert r["risk_groups"]["Low"]["Low"] > 0.8  # the planted pattern
    before = path.read_bytes()
    with pytest.raises(SystemExit, match="already"):
        ft.run_once(path, fake_prices)
    assert path.read_bytes() == before


def test_rehearsal_cannot_touch_the_locked_period():
    with pytest.raises(ValueError, match="locked"):
        ft.evaluate(fake_prices(include_holdout=True), 2021)
    assert ft.evaluate(fake_prices(), 2021)["test"][1] == "2024-10-31"


@pytest.mark.parametrize("gain, low, text", [(.1, .05, "holds up"), (.1, -.01, "not proven"), (-.01, -.1, "does not")])
def test_verdict_follows_the_plan(gain, low, text):
    assert text in ft.verdict(gain, low)
