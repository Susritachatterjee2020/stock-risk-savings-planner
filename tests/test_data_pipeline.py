"""Offline tests on made-up data: each check must catch the fault it is for."""
import numpy as np
import pandas as pd
import pytest

from pipeline import config
from pipeline.quality_checks import check_all, check_calendar, check_ticker, trim_illiquid
from pipeline.company_details import save_details
from pipeline.price_download import clean, download, read_raw
from pipeline.price_table import build_panel, load_prices
from pipeline.stock_list import parse_sp500

CAL = pd.bdate_range("2024-01-01", periods=300, name="date")


def make(seed=0):
    close = 100 * np.exp(np.cumsum(np.random.default_rng(seed).normal(0, 0.01, len(CAL))))
    return pd.DataFrame({"open": close, "high": close * 1.01, "low": close * 0.99,
                         "close": close, "adj_close": close, "volume": 1e6,
                         "dividend": 0.0, "split": 0.0}, index=CAL)


def found(df):
    return {(s, c) for s, c, _ in check_ticker(df, CAL)}


def scale_from(df, i, k):
    df.iloc[i:, :5] *= k
    return df


def test_clean_data_has_no_issues():
    assert found(make()) == set()


def _set(col, value, rows=slice(50, 51)):
    def f(df):
        df.iloc[rows, df.columns.get_loc(col)] = value
        return df
    return f


def _split(df):
    df = scale_from(df, 100, 0.5)
    df.iloc[100, df.columns.get_loc("split")] = 2.0
    return df


def _double_counted_spinoff(df):
    """The DHR 2016 fault: close already adjusted, but a dividend is recorded as well."""
    df.iloc[100, df.columns.get_loc("split")] = 1.319
    df.iloc[100, df.columns.get_loc("dividend")] = 0.25 * df["close"].iloc[99]
    df.iloc[:100, df.columns.get_loc("adj_close")] *= 0.75
    return df


def _dividend_price_ignored(df):
    df = _double_counted_spinoff(df)
    df["split"] = 0.0
    return df


@pytest.mark.parametrize("fault, expected", [
    (_double_counted_spinoff, ("error", "unreliable_spinoff")),
    (_dividend_price_ignored, ("warning", "big_dividend_move")),
    (_set("close", np.nan), ("error", "null_price")),
    (_set("low", -1.0), ("error", "non_positive_price")),
    (_set("volume", np.nan), ("error", "bad_volume")),
    (_set("high", 1.0), ("warning", "ohlc_inconsistent")),
    (_set("volume", 0.0), ("warning", "zero_volume")),
    (_set("close", 100.0, slice(50, 56)), ("warning", "flat_prices")),
    (_set("dividend", 5.0), ("warning", "adjustment_mismatch")),
    (lambda d: d.drop(d.index[50]), ("warning", "missing_days")),
    (lambda d: d.drop(d.index[50:60]), ("error", "missing_days")),
    (lambda d: d.iloc[:-3], ("error", "stale")),
    (lambda d: d.iloc[::-1], ("error", "bad_dates")),
    (lambda d: pd.concat([d, d.iloc[-1:]]), ("error", "bad_dates")),
    (lambda d: d.iloc[:0], ("error", "empty")),
    (lambda d: scale_from(d, 100, 1.6), ("warning", "big_move")),
    (_split, ("error", "unapplied_split")),
    (lambda d: scale_from(d, 100, 0.5 * d.close.iloc[99] / d.close.iloc[100]),
     ("warning", "possible_missed_split")),
])
def test_fault_is_caught(fault, expected):
    assert expected in found(fault(make()))


def test_ordinary_split_with_real_move_passes():
    df = scale_from(make(), 100, 1.15)  # like TSLA in August 2020
    df.iloc[100, df.columns.get_loc("split")] = 5.0
    assert found(df) == set()


def test_illiquid_history_is_trimmed():
    df = make()
    df.iloc[:100, df.columns.get_loc("volume")] = 0
    out = trim_illiquid(df)
    assert (out["volume"] > 0).all() and 100 <= len(df) - len(out) <= 160
    one = make()
    one.iloc[200, one.columns.get_loc("volume")] = 0
    assert len(trim_illiquid(one)) == len(one)  # a single odd day is not a reason to trim


def test_late_listing_is_not_missing_data():
    assert found(make().iloc[100:]) == set()


def test_correct_dividend_passes():
    df = make()
    df.iloc[100, df.columns.get_loc("dividend")] = 1.0
    df.iloc[:100, df.columns.get_loc("adj_close")] *= 1 - 1.0 / df["close"].iloc[99]
    assert found(df) == set()


def test_calendar_rejects_gaps_and_weekends():
    good = pd.bdate_range("2024-01-01", "2024-12-31")[:252]
    check_calendar(good)
    with pytest.raises(ValueError):
        check_calendar(good[:200])
    with pytest.raises(ValueError):
        check_calendar(pd.date_range("2024-01-01", periods=252))


def test_cache_retry_and_refresh(tmp_path):
    calls = []

    def fetch(batch, start, end):
        calls.append(list(batch))
        if len(calls) == 1:
            return {"A": make()}  # B fails the first time
        return {t: make() for t in batch if t != "GONE"}

    def run(tickers, **kw):
        return download(tickers, tmp_path, "2024-01-01", "2025-01-01", fetch=fetch, **kw)

    assert run(["A", "B"]) == []
    assert calls == [["A", "B"], ["B"]]
    assert run(["A", "B"]) == []
    assert len(calls) == 2                      # served from cache
    assert run(["GONE"]) == ["GONE"]            # failure is reported
    n = len(calls)
    run(["A"], refresh=True)
    assert len(calls) == n + 1
    download(["A"], tmp_path, "2024-01-01", "2026-01-01", fetch=fetch)
    assert len(calls) == n + 2                  # a new date range downloads again
    pd.testing.assert_frame_equal(read_raw("A", tmp_path), make(), check_freq=False)
    assert not list(tmp_path.rglob("*.tmp"))


def test_clean_drops_padding_but_keeps_partial_rows():
    raw = make().rename(columns={"open": "Open", "high": "High", "low": "Low", "close": "Close",
                                 "adj_close": "Adj Close", "volume": "Volume",
                                 "dividend": "Dividends", "split": "Stock Splits"})
    raw.iloc[:10] = np.nan
    raw.iloc[20, raw.columns.get_loc("Close")] = np.nan
    out = clean(raw)
    assert len(out) == len(CAL) - 10
    assert out["close"].isna().sum() == 1


def test_panel_membership_exclusion_and_holdout(tmp_path):
    universe = pd.DataFrame({"ticker": ["A", "BAD", "SPY"], "name": ["Aa", "Bb", "S"], "sector": "x",
                             "kind": ["stock", "stock", "benchmark"],
                             "date_added": [CAL[150], CAL[0], pd.NaT]})
    frames = {"A": make(), "BAD": make().iloc[:-3], "SPY": make(1)}
    issues = pd.DataFrame([("BAD", "error", "stale", "")],
                          columns=["ticker", "severity", "check", "detail"])
    panel = build_panel(frames, universe, issues)
    assert set(panel["ticker"]) == {"A", "SPY"}
    assert (panel.loc[panel["ticker"] == "A", "name"] == "Aa").all()
    a = panel[panel["ticker"] == "A"].set_index("date")["in_index"]
    assert not a[CAL[149]] and a[CAL[150]]
    assert not panel.loc[panel["ticker"] == "SPY", "in_index"].any()

    panel.to_parquet(tmp_path / "prices.parquet")
    assert panel["date"].max() >= pd.Timestamp(config.HOLDOUT_START)
    assert load_prices(tmp_path)["date"].max() < pd.Timestamp(config.HOLDOUT_START)
    assert len(load_prices(tmp_path, include_holdout=True)) == len(panel)


def test_details_holdings_and_retry(tmp_path):
    universe = pd.DataFrame({
        "ticker": ["SPY", "XLE", "XOM", "JPM"], "name": ["S&P 500 ETF", "Energy ETF", "Exxon", "JPMorgan"],
        "sector": ["Broad market", "Energy", "Energy", "Financials"],
        "kind": ["benchmark", "sector_etf", "stock", "stock"], "date_added": pd.NaT})
    calls, broken = [], {"JPM"}

    def fetch(t, is_etf):
        calls.append(t)
        if t in broken:
            raise ValueError("down")
        out = {"longName": t + " full", "longBusinessSummary": "about " + t, "city": "X", "country": "Y"}
        return out | ({"top_holdings": {"XOM": 0.25}} if is_etf else {})

    d = save_details(universe, tmp_path, fetch=fetch).set_index("ticker")
    assert d.loc["XOM", "description"] == "about XOM" and d.loc["XOM", "headquarters"] == "X, Y"
    assert "Exxon 25.0%" in d.loc["XLE", "description"]
    assert pd.isna(d.loc["JPM", "full_name"]) and d.loc["JPM", "name"] == "JPMorgan"
    h = pd.read_csv(tmp_path / "etf_holdings.csv")
    assert h[h["etf"] == "XLE"]["ticker"].tolist() == ["XOM"]
    assert set(h[h["etf"] == "SPY"]["ticker"]) == {"XOM", "JPM"}

    calls.clear()
    broken.clear()
    d = save_details(universe, tmp_path, fetch=fetch).set_index("ticker")
    assert calls == ["JPM"] and d["full_name"].notna().all()  # only the failure is retried


def test_failed_download_is_an_error():
    cal = pd.bdate_range("2024-01-01", "2024-12-31", name="date")[:252]
    issues = check_all({}, cal, ["GONE"])
    assert issues.iloc[0][["ticker", "severity"]].tolist() == ["GONE", "error"]


def test_parse_sp500():
    html = ("<table><tr><th>Symbol</th><th>Security</th><th>GICS Sector</th><th>Date added</th></tr>"
            "<tr><td>BRK.B</td><td>Berkshire</td><td>Financials</td><td>2010-02-16</td></tr></table>")
    row = parse_sp500(html).iloc[0]
    assert row["ticker"] == "BRK-B" and row["date_added"] == pd.Timestamp("2010-02-16")
    with pytest.raises(ValueError):
        parse_sp500("<table><tr><th>Other</th></tr><tr><td>1</td></tr></table>")
