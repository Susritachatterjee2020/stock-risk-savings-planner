"""The main risk here is look-ahead, so the tests cut off the future and compare."""
import numpy as np
import pandas as pd
import pytest

from pipeline.price_features import COLUMNS, add_features
from pipeline.economic_data import available_from, build_macro, download_macro

DATES = pd.bdate_range("2012-01-02", periods=600)


def panel():
    parts = []
    for i, t in enumerate(["AA", "BB"]):
        r = np.random.default_rng(i).normal(0, 0.02, len(DATES))
        parts.append(pd.DataFrame({"ticker": t, "date": DATES, "adj_close": 100 * np.exp(r.cumsum())}))
    return pd.concat(parts).sort_values(["date", "ticker"], ignore_index=True)


def raw_macro():
    days = pd.bdate_range("2010-01-01", "2014-12-31")
    months = pd.date_range("2010-01-01", "2014-12-01", freq="MS")
    d = lambda k: pd.Series(np.arange(len(days)) / 100 + k, index=days)
    return {"fed_funds_rate": d(0), "treasury_10y": d(3), "treasury_2y": d(1),
            "cpi": pd.Series(100 * 1.002 ** np.arange(len(months)), index=months),
            "unemployment": pd.Series(np.arange(len(months), dtype=float), index=months)}


def test_features_match_direct_calculation():
    out = add_features(panel())
    for t in ("AA", "BB"):
        x = out[out["ticker"] == t].reset_index(drop=True)
        p, i = x["adj_close"].to_numpy(), 500
        ret = p[1:] / p[:-1] - 1
        want = {"return_1m": p[i] / p[i - 21] - 1, "momentum_3m": p[i] / p[i - 63] - 1,
                "momentum_6m": p[i] / p[i - 126] - 1, "momentum_12m": p[i - 21] / p[i - 252] - 1,
                "volatility_1m": ret[i - 21:i].std(ddof=1) * 252 ** 0.5,
                "volatility_3m": ret[i - 63:i].std(ddof=1) * 252 ** 0.5,
                "drop_from_peak": p[i] / p[i - 251:i + 1].max() - 1}
        for k, v in want.items():
            assert x.loc[i, k] == pytest.approx(v), (t, k)
        assert x.loc[:20, COLUMNS].isna().all().all()  # no borrowing from the other ticker


def test_features_ignore_the_future():
    full, cut = panel(), DATES[450]
    a = add_features(full)
    b = add_features(full[full["date"] <= cut])
    pd.testing.assert_frame_equal(a[a["date"] <= cut].reset_index(drop=True), b)


def test_macro_ignores_unpublished_figures():
    raw, cal, day = raw_macro(), DATES, pd.Timestamp("2013-06-14")
    a = build_macro(raw, cal).set_index("date")
    changed = {k: s.where(available_from(k, s.index) <= day, 999.0) for k, s in raw.items()}
    b = build_macro(changed, cal).set_index("date")
    pd.testing.assert_frame_equal(a[:day], b[:day])
    assert not a[day:].equals(b[day:])


def test_monthly_figures_wait_until_second_month():
    u = build_macro(raw_macro(), DATES).set_index("date")["unemployment"]
    assert u["2013-02-28"] == 35  # December 2012
    assert u["2013-03-01"] == 36  # January 2013


def test_shutdown_delay():
    ref = pd.DatetimeIndex(["2025-08-01", "2025-09-01"])
    assert available_from("unemployment", ref).tolist() == [
        pd.Timestamp("2025-10-01"), pd.Timestamp("2025-11-21")]


def test_missing_cpi_month_is_not_bridged():
    raw = raw_macro()
    raw["cpi"] = raw["cpi"].drop(pd.Timestamp("2012-10-01"))
    got = build_macro(raw, DATES)["inflation_yoy"]
    assert got.to_numpy() == pytest.approx((1.002 ** 12 - 1) * 100, abs=1e-3)


def test_stale_data_is_rejected():
    raw = raw_macro()
    raw["unemployment"] = raw["unemployment"][:"2012-06-01"]
    with pytest.raises(ValueError, match="unemployment"):
        build_macro(raw, DATES)


def test_macro_cache(tmp_path):
    calls = []

    def fetch(s):
        calls.append(s)
        return pd.Series([1.0, np.nan], index=pd.DatetimeIndex(["2020-01-01", "2020-02-01"]))

    assert len(download_macro(tmp_path, fetch=fetch)["cpi"]) == 1
    download_macro(tmp_path, fetch=fetch)
    assert len(calls) == 5
    download_macro(tmp_path, refresh=True, fetch=fetch)
    assert len(calls) == 10
