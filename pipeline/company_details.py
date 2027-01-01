"""Describe each ticker: company details, and the stocks inside each ETF.

These are today's facts, for reading and display. Do not use them as model inputs for past
dates: nobody in 2012 knew today's employee count or ETF weights.
"""
import json
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
from typing import Callable

import pandas as pd

from . import config
from .price_download import _replace

FIELDS = ["longName", "industry", "city", "state", "country", "fullTimeEmployees",
          "website", "longBusinessSummary"]


def fetch_info(ticker: str, is_etf: bool) -> dict:
    import yfinance as yf

    t = yf.Ticker(ticker)
    info = t.info or {}
    if not info.get("longName"):
        raise ValueError("no details returned")
    out = {k: info.get(k) for k in FIELDS}
    if is_etf:
        top = t.funds_data.top_holdings["Holding Percent"]
        out["top_holdings"] = {str(s).replace(".", "-"): float(w) for s, w in top.items()}
    return out


def download_details(universe: pd.DataFrame, data: Path = config.DATA, refresh: bool = False,
                     fetch: Callable = fetch_info) -> dict[str, dict]:
    """Fetch details once per ticker and cache them. Failures are retried on the next run."""
    path = data / "details_raw.json"
    cache = json.loads(path.read_text(encoding="utf-8")) if path.exists() and not refresh else {}
    todo = [(t, k != "stock") for t, k in zip(universe["ticker"], universe["kind"])
            if t not in cache]
    if todo:
        def one(job):
            for _ in range(2):
                try:
                    return fetch(*job)
                except Exception as e:
                    error = f"{type(e).__name__}: {e}"
            print(f"  no details for {job[0]}: {error}")
            return None

        print(f"fetching details for {len(todo)} tickers")
        with ThreadPoolExecutor(config.THREADS) as pool:
            for (t, _), got in zip(todo, pool.map(one, todo)):
                if got:
                    cache[t] = got
        _replace(path, lambda p: p.write_text(json.dumps(cache, indent=1), encoding="utf-8"))
    return cache


def build_holdings(universe: pd.DataFrame, info: dict[str, dict]) -> pd.DataFrame:
    """One row per ETF and stock. Sector ETFs hold the S&P 500 stocks of their sector.

    Yahoo publishes weights for the top 10 only, so weight_pct is blank for the rest.
    """
    stocks = universe[universe["kind"] == "stock"]
    parts = []
    for etf in universe[universe["kind"] != "stock"].itertuples():
        members = stocks if etf.kind == "benchmark" else stocks[stocks["sector"] == etf.sector]
        weights = info.get(etf.ticker, {}).get("top_holdings", {})
        unknown = set(weights) - set(members["ticker"])
        if unknown:
            print(f"  {etf.ticker}: top holdings not in our member list: {sorted(unknown)}")
        part = pd.DataFrame({"etf": etf.ticker, "etf_name": etf.name, "ticker": members["ticker"],
                             "company_name": members["name"], "sector": members["sector"]})
        part["weight_pct"] = (part["ticker"].map(weights).astype("float64") * 100).round(2)
        parts.append(part.sort_values(["weight_pct", "ticker"], ascending=[False, True]))
    return pd.concat(parts, ignore_index=True)


def build_details(universe: pd.DataFrame, info: dict[str, dict],
                  holdings: pd.DataFrame) -> pd.DataFrame:
    """One row per ticker, in plain language."""
    rows = []
    for u in universe.itertuples():
        i = info.get(u.ticker, {})
        row = {"ticker": u.ticker, "name": u.name, "full_name": i.get("longName"),
               "type": "Company stock" if u.kind == "stock" else "ETF (a basket of stocks)",
               "sector": u.sector, "industry": i.get("industry"),
               "headquarters": ", ".join(i[k] for k in ("city", "state", "country") if i.get(k)),
               "employees": i.get("fullTimeEmployees"), "website": i.get("website"),
               "joined_sp500": u.date_added}
        if u.kind == "stock":
            row["description"] = i.get("longBusinessSummary")
        else:
            mine = holdings[holdings["etf"] == u.ticker]
            what = "all the S&P 500 companies" if u.kind == "benchmark" else \
                f"the S&P 500 companies in the {u.sector} sector"
            top = mine[mine["weight_pct"].notna()].head(5)
            row["stocks_held"] = len(mine)
            row["description"] = f"A fund that holds {what} ({len(mine)} stocks)."
            if len(top):
                row["description"] += " Largest: " + ", ".join(
                    f"{h.company_name} {h.weight_pct:.1f}%" for h in top.itertuples()) + "."
        rows.append(row)
    out = pd.DataFrame(rows).astype({"employees": "Int64", "stocks_held": "Int64"})
    return out[[c for c in out if c != "description"] + ["description"]]


def save_details(universe: pd.DataFrame, data: Path = config.DATA, refresh: bool = False,
                 fetch: Callable = fetch_info) -> pd.DataFrame:
    info = download_details(universe, data, refresh, fetch)
    holdings = build_holdings(universe, info)
    details = build_details(universe, info, holdings)
    # utf-8-sig so that Excel shows accented names correctly
    holdings.to_csv(data / "etf_holdings.csv", index=False, encoding="utf-8-sig")
    details.to_csv(data / "details.csv", index=False, encoding="utf-8-sig")
    return details
