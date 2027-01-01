"""Combine the tickers that passed into one table, and load it safely."""
from pathlib import Path

import pandas as pd

from . import config
from .quality_checks import trim_illiquid


def build_panel(frames: dict[str, pd.DataFrame], universe: pd.DataFrame,
                issues: pd.DataFrame) -> pd.DataFrame:
    bad = set(issues.loc[issues["severity"] == "error", "ticker"])
    good = {t: trim_illiquid(f) for t, f in frames.items() if t not in bad}
    panel = pd.concat(good, names=["ticker", "date"]).reset_index()
    info = universe[["ticker", "name", "sector", "kind", "date_added"]]
    panel = panel.merge(info, on="ticker", how="left", validate="many_to_one")
    # True from the day a stock joined the S&P 500. Always False for ETFs.
    panel["in_index"] = panel["date"] >= panel["date_added"]
    panel.insert(1, "name", panel.pop("name"))
    return panel.drop(columns="date_added").sort_values(["date", "ticker"], ignore_index=True)


def load_prices(data: Path = config.DATA, include_holdout: bool = False) -> pd.DataFrame:
    """Load the panel. The locked test period is left out unless asked for."""
    panel = pd.read_parquet(data / "prices.parquet")
    if include_holdout:
        print(f"WARNING: loading the locked test period ({config.HOLDOUT_START} onward)")
        return panel
    return panel[panel["date"] < config.HOLDOUT_START].reset_index(drop=True)
