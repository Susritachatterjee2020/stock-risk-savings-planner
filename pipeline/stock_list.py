"""Which tickers to use. The S&P 500 list is saved once, then reused."""
import io
import urllib.request
from pathlib import Path

import pandas as pd

from . import config

COLUMNS = ["ticker", "name", "sector", "kind", "date_added"]


def parse_sp500(html: str) -> pd.DataFrame:
    for table in pd.read_html(io.StringIO(html)):
        if {"Symbol", "Security", "GICS Sector", "Date added"} <= set(map(str, table.columns)):
            break
    else:
        raise ValueError("S&P 500 table not found; the page layout may have changed")
    out = pd.DataFrame({
        # Yahoo writes share classes with a dash: BRK.B -> BRK-B
        "ticker": table["Symbol"].astype(str).str.strip().str.replace(".", "-", regex=False),
        "name": table["Security"],
        "sector": table["GICS Sector"],
        "kind": "stock",
        "date_added": pd.to_datetime(table["Date added"], errors="coerce"),
    })
    if out["ticker"].duplicated().any():
        raise ValueError("duplicate tickers in the S&P 500 table")
    return out


def etf_rows() -> pd.DataFrame:
    rows = [(config.BENCHMARK, "S&P 500 ETF", "Broad market", "benchmark", pd.NaT)]
    rows += [(t, f"{s} sector ETF", s, "sector_etf", pd.NaT)
             for t, s in config.SECTOR_ETFS.items()]
    return pd.DataFrame(rows, columns=COLUMNS).astype({"date_added": "datetime64[ns]"})


def get_universe(data: Path = config.DATA, refresh: bool = False) -> pd.DataFrame:
    path = data / "universe.csv"
    if path.exists() and not refresh:
        return pd.read_csv(path, parse_dates=["date_added"], keep_default_na=False,
                           na_values={"date_added": [""]})
    req = urllib.request.Request(config.SP500_URL, headers={"User-Agent": "Mozilla/5.0"})
    with urllib.request.urlopen(req, timeout=30) as r:
        stocks = parse_sp500(r.read().decode("utf-8"))
    if not 490 <= len(stocks) <= 515:
        raise ValueError(f"expected about 500 stocks, found {len(stocks)}")
    out = pd.concat([etf_rows(), stocks], ignore_index=True)
    path.parent.mkdir(parents=True, exist_ok=True)
    out.to_csv(path, index=False)
    return out
