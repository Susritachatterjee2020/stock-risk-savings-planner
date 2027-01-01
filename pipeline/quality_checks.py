"""Quality checks. They never alter a price: a ticker is kept, trimmed or left out.

error   = the ticker is left out of the panel
warning = the ticker is kept, but a person should look
"""
import numpy as np
import pandas as pd

from .price_download import PRICES

MAX_MISSING = 0.01     # share of trading days; above this is an error
BIG_MOVE = 0.40        # one-day adjusted move worth a look
FLAT_DAYS = 5          # identical closes in a row
EVENT_MOVE = 0.10      # adjusted move that is suspicious on a split or big-dividend day
BIG_DIVIDEND = 0.04    # share of the previous close
ILLIQUID_SHARE = 0.10  # zero-volume days within ILLIQUID_WINDOW
ILLIQUID_WINDOW = 60
SPLIT_RATIOS = np.array([1.5, 2, 3, 4, 5, 7, 8, 10, 15, 20, 25, 30, 50])


def trim_illiquid(df: pd.DataFrame) -> pd.DataFrame:
    """Drop history up to the last stretch with many zero-volume days.

    Some companies moved their listing to the US (e.g. Ferguson, Smurfit Westrock). Yahoo
    fills the earlier years with stale over-the-counter quotes nobody could trade on.
    """
    share = (df["volume"] == 0).rolling(ILLIQUID_WINDOW, min_periods=1).mean()
    bad = np.flatnonzero(share > ILLIQUID_SHARE)
    return df.iloc[bad[-1] + 1:] if len(bad) else df


def _odd_ratio(split: pd.Series) -> pd.Series:
    """True for ratios like 1.319, which are spin-offs recorded as splits."""
    k = split.where(split >= 1, 1 / split)
    return ((2 * k - (2 * k).round()).abs() > 0.01) & split.notna()


def check_ticker(df: pd.DataFrame, calendar: pd.DatetimeIndex) -> list[tuple[str, str, str]]:
    """Return (severity, check, detail) for each problem found."""
    out: list[tuple[str, str, str]] = []

    def add(severity, check, mask_or_dates, note=""):
        dates = mask_or_dates
        if isinstance(mask_or_dates, pd.Series):
            dates = mask_or_dates.index[mask_or_dates.to_numpy()]
        if len(dates):
            shown = ", ".join(str(d.date()) for d in dates[:3])
            out.append((severity, check, f"{len(dates)} day(s): {shown}{note}"))

    if df.empty:
        return [("error", "empty", "no rows")]
    if not df.index.is_monotonic_increasing or df.index.has_duplicates:
        return [("error", "bad_dates", "dates are duplicated or out of order")]

    add("error", "null_price", df[PRICES].isna().any(axis=1))
    add("error", "non_positive_price", (df[PRICES] <= 0).any(axis=1))
    add("error", "bad_volume", df["volume"].isna() | (df["volume"] < 0))

    # 0.1% tolerance: Yahoo's split adjustment leaves rounding noise
    top, bottom = df[["open", "close"]].max(axis=1), df[["open", "close"]].min(axis=1)
    add("warning", "ohlc_inconsistent",
        (df["high"] < top * 0.999) | (df["low"] > bottom * 1.001))

    expected = calendar[calendar >= df.index[0]]
    missing = expected.difference(df.index)
    share = len(missing) / max(len(expected), 1)
    add("error" if share > MAX_MISSING else "warning", "missing_days", missing, f" ({share:.2%})")
    add("warning", "non_trading_days", df.index.difference(calendar))
    if df.index[-1] < calendar[-1]:
        out.append(("error", "stale", f"last row {df.index[-1].date()}"))

    ret = df["adj_close"].pct_change(fill_method=None)
    add("warning", "big_move", ret.abs() > BIG_MOVE,
        f" (largest {ret.loc[ret.abs().idxmax()]:+.0%})" if ret.notna().any() else "")

    # A split that Yahoo recorded but did not apply shows up as a jump of that ratio
    # in close, which should already be split-adjusted.
    move = df["close"] / df["close"].shift()
    split = df["split"].where(df["split"] > 0)
    add("error", "unapplied_split",
        ((move * split - 1).abs() < 0.1) & ((split - 1).abs() > 0.3))
    # Yahoo sometimes counts a spin-off twice (as a split and as a dividend) or adjusts
    # it the wrong way, which creates a false return. Smaller errors are not detectable.
    big_div = df["dividend"] / df["close"].shift() > BIG_DIVIDEND
    jump = ret.abs() > EVENT_MOVE
    add("error", "unreliable_spinoff", jump & split.notna() & (_odd_ratio(split) | big_div))
    add("warning", "big_dividend_move", jump & split.isna() & big_div)

    # The same jump with no recorded split, when volume is unremarkable
    factor = move.where(move >= 1, 1 / move)
    near = pd.Series(np.abs(factor.to_numpy()[:, None] / SPLIT_RATIOS - 1).min(axis=1) < 0.02,
                     index=df.index)
    calm = df["volume"] < 2 * df["volume"].rolling(20, min_periods=5).median().shift()
    add("warning", "possible_missed_split", near & calm & (factor > 1.45) & split.isna())

    # adj_close must agree with close plus dividends
    implied = df["close"] / (df["close"].shift() - df["dividend"]) - 1
    add("warning", "adjustment_mismatch", (ret - implied).abs() > 0.01)

    add("warning", "zero_volume", df["volume"] == 0)
    run = df["close"].groupby((df["close"] != df["close"].shift()).cumsum()).transform("size")
    add("warning", "flat_prices", run >= FLAT_DAYS)
    return out


def check_calendar(calendar: pd.DatetimeIndex) -> None:
    """The benchmark's dates are the reference, so check them on their own."""
    if calendar.has_duplicates or not calendar.is_monotonic_increasing:
        raise ValueError("benchmark dates are duplicated or out of order")
    if (calendar.day_of_week > 4).any():
        raise ValueError("benchmark has weekend dates")
    per_year = pd.Series(1, index=calendar).groupby(calendar.year).sum()
    odd = per_year[(per_year < 249) | (per_year > 253)]
    if len(odd):
        raise ValueError(f"unexpected number of trading days: {odd.to_dict()}")


def check_all(frames: dict[str, pd.DataFrame], calendar: pd.DatetimeIndex,
              failed: list[str] = ()) -> pd.DataFrame:
    check_calendar(calendar)
    rows = [(t, "error", "download_failed", "no data returned") for t in failed]
    for t, raw in frames.items():
        df = trim_illiquid(raw)
        if len(df) < len(raw):
            rows.append((t, "warning", "illiquid_history_trimmed",
                         f"{len(raw) - len(df)} of {len(raw)} rows dropped"))
        rows += [(t, *issue) for issue in check_ticker(df, calendar)]
    return pd.DataFrame(rows, columns=["ticker", "severity", "check", "detail"])
