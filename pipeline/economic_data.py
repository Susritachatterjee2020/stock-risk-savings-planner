"""Economic data from FRED, shown only from the day it could have been known."""
import io
import urllib.request
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
from typing import Callable

import pandas as pd

from . import config
from .price_download import _replace

DAILY = {"DFF": "fed_funds_rate", "DGS10": "treasury_10y", "DGS2": "treasury_2y"}
# Unadjusted CPI, because the seasonally adjusted series is revised years later
MONTHLY = {"CPIAUCNS": "cpi", "UNRATE": "unemployment"}
COLUMNS = ["fed_funds_rate", "treasury_10y", "treasury_2y", "yield_curve",
           "inflation_yoy", "unemployment"]

MACRO_START = "2009-01-01"  # early enough for year-on-year inflation in 2011
# Releases so late (government shutdown) that the usual monthly rule would leak them
LATE_RELEASES = {("unemployment", "2025-09-01"): "2025-11-21"}
MAX_AGE_DAYS = {"daily": 10, "monthly": 130}


def fetch_fred(series: str) -> pd.Series:
    url = (f"https://fred.stlouisfed.org/graph/fredgraph.csv?id={series}"
           f"&cosd={MACRO_START}&coed={config.END}")
    for attempt in range(3):
        try:
            # FRED does not answer clients that pretend to be a browser
            with urllib.request.urlopen(url, timeout=20) as r:
                df = pd.read_csv(io.StringIO(r.read().decode("utf-8")), index_col=0,
                                 parse_dates=True, na_values=["."])
            return df[series].astype("float64")
        except (OSError, KeyError):
            if attempt == 2:
                raise


def download_macro(data: Path = config.DATA, refresh: bool = False,
                   fetch: Callable = fetch_fred) -> dict[str, pd.Series]:
    """Observations by reference date (the day or month they describe), gaps removed."""
    path = data / "macro_raw.csv"
    if refresh or not path.exists():
        names = DAILY | MONTHLY
        with ThreadPoolExecutor(len(names)) as pool:
            got = dict(zip(names.values(), pool.map(fetch, names)))
        long = pd.concat(got, names=["series", "date"]).rename("value").reset_index()
        data.mkdir(parents=True, exist_ok=True)
        _replace(path, lambda p: long.dropna().to_csv(p, index=False))
    long = pd.read_csv(path, parse_dates=["date"])
    return {k: g.set_index("date")["value"].sort_index() for k, g in long.groupby("series")}


def available_from(name: str, dates: pd.DatetimeIndex) -> pd.DatetimeIndex:
    """First day each observation may be used. Later than the true release, never earlier.

    Daily rates: two business days later. Monthly figures: the first day of the second
    month after, e.g. January's inflation (released mid-February) from 1 March.
    """
    if name in DAILY.values():
        return dates + pd.offsets.BDay(2)
    out = pd.Series(dates + pd.DateOffset(months=2), index=dates)
    for (series, ref), day in LATE_RELEASES.items():
        if series == name and pd.Timestamp(ref) in out.index:
            out[pd.Timestamp(ref)] = pd.Timestamp(day)
    return pd.DatetimeIndex(out)


def build_macro(raw: dict[str, pd.Series], calendar: pd.DatetimeIndex) -> pd.DataFrame:
    """One row per trading day with the latest figures already published by then."""
    series = dict(raw)
    cpi = series.pop("cpi").asfreq("MS")  # a month with no release stays empty
    series["inflation_yoy"] = (cpi.pct_change(12, fill_method=None) * 100).dropna()

    out = pd.DataFrame({"date": calendar.as_unit("ns")})
    for name, s in series.items():
        kind = "daily" if name in DAILY.values() else "monthly"
        key = name if kind == "daily" or name == "unemployment" else "cpi"
        known = pd.DataFrame({"date": available_from(key, s.index).as_unit("ns"),
                              "ref": s.index.as_unit("ns"), name: s.to_numpy()})
        known = known.sort_values(["date", "ref"]).drop_duplicates("date", keep="last")
        out = pd.merge_asof(out, known, on="date")
        if out[name].isna().any():
            raise ValueError(f"{name}: no value for the first trading days")
        age = (out["date"] - out.pop("ref")).dt.days.max()
        if age > MAX_AGE_DAYS[kind]:
            raise ValueError(f"{name}: a value is {age} days old; try --refresh-macro")
    out["yield_curve"] = out["treasury_10y"] - out["treasury_2y"]
    out[COLUMNS] = out[COLUMNS].round(3)
    return out[["date", *COLUMNS]]
