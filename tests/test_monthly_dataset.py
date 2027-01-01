import numpy as np
import pandas as pd
import pytest

from pipeline.monthly_dataset import FEATURES, build_dataset, check_dataset
from pipeline.price_features import add_features
from pipeline.economic_data import COLUMNS as MACRO


def make_panel(end="2024-12-31"):
    days = pd.bdate_range("2018-01-01", end)
    parts = []
    for i, t in enumerate(["SPY", "AA", "BB", "CC", "GOOG"]):
        r = np.random.default_rng(i).normal(0, 0.01, len(days))
        parts.append(pd.DataFrame({"ticker": t, "name": t, "sector": "x", "date": days,
                                   "kind": "benchmark" if t == "SPY" else "stock",
                                   "adj_close": 100 * np.exp(r.cumsum()),
                                   "in_index": (t != "SPY") & (days >= ("2020-06-01" if t == "CC" else "2000"))}))
    return add_features(pd.concat(parts)).assign(**{c: 1.0 for c in MACRO})


def test_clean_and_split():
    df = build_dataset(make_panel())
    assert all(check_dataset(df).values())
    assert set(df["ticker"]) == {"AA", "BB", "CC"}
    assert df.loc[df["ticker"] == "CC", "date"].min() == pd.Timestamp("2020-06-30")
    train, valid = (df[df["split"] == s] for s in ("train", "validation"))
    # November's result is known on 1 January 2021, so October is the last clean month
    assert train["date"].max() == pd.Timestamp("2020-10-30")
    assert valid["date"].min() == pd.Timestamp("2021-01-29")
    assert valid["date"].max() == pd.Timestamp("2024-10-31")


def test_target_is_next_month_bought_a_day_later():
    panel = make_panel()
    row = build_dataset(panel).set_index(["ticker", "date"]).loc[("AA", pd.Timestamp("2022-03-31"))]
    p = panel.pivot(index="date", columns="ticker", values="adj_close")
    ret = p.loc["2022-05-02"] / p.loc["2022-04-01"] - 1
    assert row["target_return"] == pytest.approx(ret["AA"])
    assert row["target_vs_index"] == pytest.approx(ret["AA"] - ret["SPY"])
    assert row["beat_index"] == int(ret["AA"] > ret["SPY"])


def test_features_do_not_depend_on_later_prices():
    full, cut = make_panel(), pd.Timestamp("2022-06-30")
    changed = full.copy()
    changed.loc[changed["date"] > cut, "adj_close"] *= 3
    changed = add_features(changed.drop(columns=[c for c in FEATURES if c in changed and c not in MACRO]))
    a, b = (build_dataset(x)[["date", "ticker", *FEATURES]] for x in (full, changed))
    a, b = a[a["date"] <= cut], b[b["date"] <= cut]
    assert len(a) > 50
    pd.testing.assert_frame_equal(a, b)
