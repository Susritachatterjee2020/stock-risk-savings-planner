import numpy as np
import pandas as pd
import pytest

from pipeline import risk_model as risk
from pipeline.price_features import add_features

DAYS = pd.bdate_range("2017-01-02", "2024-12-31")


def make_panel(seed=0):
    parts = []
    for i, t in enumerate(["SPY", "AA", "BB", "CC"]):
        r = np.random.default_rng(seed + i).normal(0, 0.01 * (i + 1), len(DAYS))
        parts.append(pd.DataFrame({"ticker": t, "date": DAYS, "adj_close": 100 * np.exp(r.cumsum())}))
    return add_features(pd.concat(parts))


def monthly(panel):
    last = panel.groupby(panel["date"].dt.to_period("M"))["date"].max()
    df = panel[panel["date"].isin(last) & (panel["ticker"] != "SPY") & (panel["date"] < "2024-11-01")].dropna()
    df = df[(df["date"] < "2020-11-01") | (df["date"] >= "2021-01-01")]
    return df.assign(name="n", sector="s", split=np.where(df["date"] < "2021-01-01", "train", "validation"))


def test_target_is_the_following_calendar_month():
    panel = make_panel()
    row = risk.build_risk_data(monthly(panel), panel).set_index(["ticker", "date"]).loc[("BB", pd.Timestamp("2022-04-29"))]
    p = panel[panel["ticker"] == "BB"].set_index("date")["adj_close"]
    ret = p.pct_change()
    assert row[risk.TARGET] == pytest.approx(ret["2022-05"].std() * 252 ** 0.5)
    assert row["volatility_12m"] == pytest.approx(ret[:"2022-04-29"].iloc[-251:].std() * 252 ** 0.5)
    spy = panel[panel["ticker"] == "SPY"].set_index("date")["volatility_1m"]
    assert row["market_volatility_1m"] == pytest.approx(spy["2022-04-29"])


def test_inputs_ignore_the_future():
    panel, cut = make_panel(), pd.Timestamp("2022-06-30")
    other = panel[["ticker", "date", "adj_close"]].copy()
    late = other["date"] > cut
    other.loc[late, "adj_close"] *= np.random.default_rng(9).uniform(.5, 2, late.sum())
    other = add_features(other)
    a, b = (risk.build_risk_data(monthly(x), x) for x in (panel, other))
    a, b = a[a["date"] <= cut], b[b["date"] <= cut]
    pd.testing.assert_frame_equal(a[risk.INPUTS], b[risk.INPUTS])
    last = a["date"] == cut
    assert not np.allclose(a.loc[last, risk.TARGET], b.loc[last, risk.TARGET])


def test_models_learn_a_real_pattern():
    rng = np.random.default_rng(0)
    n = 6000
    df = pd.DataFrame({"date": np.repeat(pd.date_range("2018-01-31", periods=60, freq="ME"), 100)})
    for c in risk.INPUTS:
        df[c] = rng.normal(size=n)
    df["volatility_1m"], df["volatility_3m"] = (np.exp(df[f"log_volatility_{k}"] * .3 - 1.5) for k in ("1m", "3m"))
    df[risk.TARGET] = np.exp(-1.5 + .3 * df["drop_from_peak"] + rng.normal(0, .1, n))  # not in the formula
    train, test = df[df["date"] < "2022-01-01"], df[df["date"] >= "2022-01-01"]
    s = risk.score(test, risk.predict_all(train, test)[0]).set_index("method")
    assert s.loc[risk.LAST_MONTH, "improvement"] == 0
    assert (s.loc[[risk.LINEAR, risk.TREES], "r2"] > 0.7).all()
    assert s.loc[risk.FORMULA, "r2"] < 0.1


def test_score_by_hand():
    test = pd.DataFrame({"date": pd.to_datetime(["2022-01-31"] * 2 + ["2022-02-28"] * 2), risk.TARGET: [.2, .4, .2, .4]})
    pred = pd.DataFrame({risk.LAST_MONTH: [.3, .5, .3, .5], "x": [.25, .45, .25, .45]})
    s = risk.score(test, pred).set_index("method")
    assert s["error"].tolist() == pytest.approx([10, 5])
    assert s.loc["x", ["improvement", "low", "high"]].tolist() == pytest.approx([.5] * 3)
    assert s.loc["x", "bias"] == pytest.approx(5)


def test_groups_and_guards():
    test = pd.DataFrame({"date": pd.Timestamp("2022-01-31"), risk.TARGET: [.1, .2, .3]})
    g = risk.risk_groups(test, pd.Series([.3, .2, .1]))
    assert g["predicted"].tolist() == ["High", "Medium", "Low"] and g["actual"].tolist() == ["Low", "Medium", "High"]
    panel = make_panel()
    with pytest.raises(ValueError, match="locked"):
        risk.build_risk_data(monthly(panel), panel.assign(date=panel["date"] + pd.DateOffset(years=1)))
    d = risk.build_risk_data(monthly(panel), panel)
    with pytest.raises(ValueError, match="before"):
        risk.predict_all(d[d["split"] == "validation"], d[d["split"] == "train"])
