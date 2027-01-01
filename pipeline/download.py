"""Download daily prices from Yahoo and cache one parquet file per ticker."""
import json
import os
from datetime import datetime, timezone
from pathlib import Path
from typing import Callable

import pandas as pd

from . import config

RENAME = {"Open": "open", "High": "high", "Low": "low", "Close": "close",
          "Adj Close": "adj_close", "Volume": "volume", "Dividends": "dividend",
          "Stock Splits": "split"}
PRICES = ["open", "high", "low", "close", "adj_close"]


def fetch_yahoo(tickers: list[str], start: str, end: str) -> dict[str, pd.DataFrame]:
    import yfinance as yf

    raw = yf.download(
        tickers, start=start,
        end=str((pd.Timestamp(end) + pd.Timedelta(days=1)).date()),  # Yahoo's end is exclusive
        auto_adjust=False, actions=True, group_by="ticker",
        threads=config.THREADS, progress=False, timeout=30,
    )
    if raw is None or raw.empty:
        return {}
    have = set(raw.columns.get_level_values(0))
    frames = {t: clean(raw[t]) for t in tickers if t in have}
    return {t: f for t, f in frames.items() if not f.empty}


def clean(raw: pd.DataFrame) -> pd.DataFrame:
    """Rename columns and drop batch padding. Never fills or repairs prices."""
    df = raw.rename(columns=RENAME).reindex(columns=list(RENAME.values())).astype("float64")
    df = df[df[PRICES].notna().any(axis=1)].copy()
    df[["dividend", "split"]] = df[["dividend", "split"]].fillna(0.0)
    df.index = pd.DatetimeIndex(df.index).tz_localize(None).as_unit("ns")
    df.index.name = "date"
    df.columns.name = None
    return df


def _replace(path: Path, write: Callable[[Path], object]) -> None:
    """Write beside the target and then swap, so a crash never leaves half a file."""
    tmp = path.with_name(path.name + ".tmp")
    write(tmp)
    os.replace(tmp, path)


def download(tickers: list[str], data: Path = config.DATA, start: str = config.START,
             end: str = config.END, refresh: bool = False,
             fetch: Callable = fetch_yahoo) -> list[str]:
    """Fill the cache; return the tickers that could not be downloaded."""
    raw = data / "raw"
    raw.mkdir(parents=True, exist_ok=True)
    mpath = data / "manifest.json"
    manifest = json.loads(mpath.read_text()) if mpath.exists() else {}

    def cached(t: str) -> bool:
        m = manifest.get(t)
        return bool(m and m["start"] == start and m["end"] == end
                    and (raw / f"{t}.parquet").exists())

    todo = [t for t in tickers if refresh or not cached(t)]
    print(f"{len(tickers) - len(todo)} cached, {len(todo)} to download")
    # second pass retries failures in smaller groups
    for size in (config.BATCH_SIZE, 5):
        failed: list[str] = []
        for i in range(0, len(todo), size):
            batch = todo[i:i + size]
            try:
                got = fetch(batch, start, end)
            except Exception as e:  # network trouble: retry, then report
                print(f"  batch failed: {type(e).__name__}: {e}")
                got = {}
            for t, df in got.items():
                _replace(raw / f"{t}.parquet", df.to_parquet)
                manifest[t] = {
                    "start": start, "end": end, "rows": len(df),
                    "first": str(df.index[0].date()), "last": str(df.index[-1].date()),
                    "downloaded_at": datetime.now(timezone.utc).isoformat(timespec="seconds"),
                }
            _replace(mpath, lambda p: p.write_text(json.dumps(manifest, indent=1, sort_keys=True)))
            failed += [t for t in batch if t not in got]
            print(f"  {min(i + size, len(todo))}/{len(todo)}", flush=True)
        todo = failed
        if not todo:
            break
    return todo


def read_raw(ticker: str, data: Path = config.DATA) -> pd.DataFrame:
    return pd.read_parquet(data / "raw" / f"{ticker}.parquet")
