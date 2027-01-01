"""Columns calculated from prices. Each uses only that day and earlier days."""
import numpy as np
import pandas as pd

MONTH, YEAR = 21, 252  # trading days
COLUMNS = ["return_1m", "momentum_3m", "momentum_6m", "momentum_12m",
           "volatility_1m", "volatility_3m", "drop_from_peak"]


def add_features(panel: pd.DataFrame) -> pd.DataFrame:
    """All values are fractions: 0.05 means 5%. Empty until a stock has enough history."""
    df = panel.sort_values(["ticker", "date"], ignore_index=True)
    price = df.groupby("ticker", sort=False)["adj_close"]

    def change(newer: int, older: int) -> pd.Series:
        return price.shift(newer) / price.shift(older) - 1

    df["return_1m"] = change(0, MONTH)
    df["momentum_3m"] = change(0, 3 * MONTH)
    df["momentum_6m"] = change(0, 6 * MONTH)
    # The usual definition skips the latest month, which tends to reverse
    df["momentum_12m"] = change(MONTH, YEAR)

    daily = (df["adj_close"] / price.shift(1) - 1).groupby(df["ticker"], sort=False)
    for name, days in (("volatility_1m", MONTH), ("volatility_3m", 3 * MONTH)):
        df[name] = daily.rolling(days).std().to_numpy() * np.sqrt(YEAR)  # per year

    peak = price.rolling(YEAR).max().to_numpy()
    df["drop_from_peak"] = df["adj_close"] / peak - 1
    return df.sort_values(["date", "ticker"], ignore_index=True)
