"""Turn the daily panel into a clean table for models: one row per stock per month.

Question each row asks: knowing only what was public at this month's end, will the stock
beat the S&P 500 over the next month?
"""
from pathlib import Path

import numpy as np
import pandas as pd

from . import config
from .price_download import _replace
from .price_features import COLUMNS as PRICE_FEATURES
from .economic_data import COLUMNS as MACRO_FEATURES
from .price_table import load_prices

VALIDATION_START = "2021-01-01"
# A second share class of a company already in the list, so almost a copy of its rows
DUPLICATE_SHARES = ["FOX", "GOOG", "NWS"]

RANK_FEATURES = [f"{c}_rank" for c in PRICE_FEATURES]
FEATURES = PRICE_FEATURES + RANK_FEATURES + MACRO_FEATURES
TARGETS = ["target_return", "target_vs_index", "target_rank", "beat_index"]
IDS = ["date", "ticker", "name", "sector", "split"]


def add_targets(monthly: pd.DataFrame, panel: pd.DataFrame) -> pd.DataFrame:
    """Return over the next month, bought one trading day AFTER the features are known."""
    days = pd.DatetimeIndex(np.sort(panel["date"].unique()))
    ends = pd.DatetimeIndex(np.sort(monthly["date"].unique()))
    after = days.searchsorted(ends) + 1          # first trading day of the next month
    buy = pd.Series(pd.NaT, index=ends, dtype="datetime64[ns]")
    ok = after < len(days)
    buy[ok] = days[after[ok]]
    out = monthly.assign(buy_date=monthly["date"].map(buy), sell_date=monthly["date"].map(buy.shift(-1)))

    price = panel.set_index(["date", "ticker"])["adj_close"]

    def at(column: str, ticker) -> np.ndarray:
        return price.reindex(pd.MultiIndex.from_arrays([out[column], ticker])).to_numpy()

    spy = np.full(len(out), config.BENCHMARK)
    out["target_return"] = at("sell_date", out["ticker"]) / at("buy_date", out["ticker"]) - 1
    out["target_vs_index"] = out["target_return"] - (at("sell_date", spy) / at("buy_date", spy) - 1)
    return out


def build_dataset(panel: pd.DataFrame, log: list | None = None) -> pd.DataFrame:
    """Each cleaning step is recorded in `log` as (step, rows left)."""
    def note(step, df):
        if log is not None:
            log.append((step, len(df)))
        return df

    note("All daily rows", panel)
    last_days = panel.groupby(panel["date"].dt.to_period("M"))["date"].max()
    df = note("Keep the last trading day of each month", panel[panel["date"].isin(last_days)])
    df = note("Keep stocks that were in the S&P 500 that day",
              df[(df["kind"] == "stock") & df["in_index"]])
    df = note("Drop second share classes (FOX, GOOG, NWS)", df[~df["ticker"].isin(DUPLICATE_SHARES)])
    df = note("Drop rows without a full year of history", df.dropna(subset=PRICE_FEATURES))
    df = add_targets(df, panel)
    df = note("Drop months whose result is not known yet", df.dropna(subset=["target_vs_index"]))

    # Training rows whose result falls in the validation period would leak it
    train = df["sell_date"] < VALIDATION_START
    valid = df["date"] >= VALIDATION_START
    df = df.assign(split=np.select([train, valid], ["train", "validation"], ""))
    df = note("Drop months that overlap train and validation", df[df["split"] != ""])

    # 0 = lowest that month, 1 = highest. Puts all months on the same scale.
    by_month = df.groupby("date")
    for col, rank in zip(PRICE_FEATURES, RANK_FEATURES):
        df[rank] = by_month[col].rank(pct=True)
    df["target_rank"] = by_month["target_return"].rank(pct=True)
    df["beat_index"] = (df["target_vs_index"] > 0).astype("int8")
    return df[IDS + FEATURES + TARGETS].sort_values(["date", "ticker"], ignore_index=True)


def check_dataset(df: pd.DataFrame) -> dict[str, bool]:
    numbers = df[FEATURES + TARGETS]
    return {
        "No missing values": not df.isna().any().any(),
        "No infinite values": bool(np.isfinite(numbers.to_numpy(dtype=float)).all()),
        "One row per stock per month": not df.duplicated(["date", "ticker"]).any(),
        "Training ends before validation starts":
            df.loc[df["split"] == "train", "date"].max() < df.loc[df["split"] == "validation", "date"].min(),
        "No rows from the locked period (2025-2026)": df["date"].max() < pd.Timestamp(config.HOLDOUT_START),
    }


def save_dataset(data: Path = config.DATA) -> pd.DataFrame:
    df = build_dataset(load_prices(data))
    failed = [k for k, ok in check_dataset(df).items() if not ok]
    if failed:
        raise ValueError(f"dataset checks failed: {failed}")
    _replace(data / "model_data.parquet", lambda p: df.to_parquet(p, index=False))
    _replace(data / "model_data.csv", lambda p: df.to_csv(
        p, index=False, encoding="utf-8-sig", date_format="%Y-%m-%d", float_format="%.6g"))
    return df


if __name__ == "__main__":
    print(save_dataset().groupby("split").agg(rows=("ticker", "size"), stocks=("ticker", "nunique"),
                                              first=("date", "min"), last=("date", "max")).to_string())
