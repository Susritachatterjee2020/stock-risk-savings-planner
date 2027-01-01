import argparse

from . import config
from .quality_checks import check_all
from .company_details import save_details
from .price_download import _replace, download, read_raw
from .price_features import add_features
from .economic_data import build_macro, download_macro
from .price_table import build_panel
from .stock_list import get_universe


def main() -> int:
    p = argparse.ArgumentParser(prog="python -m pipeline", description="Download, cache and check prices")
    p.add_argument("--refresh", action="store_true", help="download prices again")
    p.add_argument("--refresh-details", action="store_true", help="fetch company and ETF details again")
    p.add_argument("--refresh-macro", action="store_true", help="download economic data again")
    p.add_argument("--refresh-universe", action="store_true", help="fetch the S&P 500 list again")
    a = p.parse_args()

    universe = get_universe(refresh=a.refresh_universe)
    tickers = universe["ticker"].tolist()
    failed = download(tickers, refresh=a.refresh)
    if config.BENCHMARK in failed:
        raise SystemExit("benchmark download failed; cannot check anything without it")
    frames = {t: read_raw(t) for t in tickers if t not in failed}

    issues = check_all(frames, frames[config.BENCHMARK].index, failed)
    issues.to_csv(config.DATA / "quality_report.csv", index=False)
    panel = add_features(build_panel(frames, universe, issues))
    macro = build_macro(download_macro(refresh=a.refresh_macro), frames[config.BENCHMARK].index)
    rows = len(panel)
    panel = panel.merge(macro, on="date", how="inner", validate="many_to_one")
    if len(panel) != rows:
        raise ValueError("some price dates have no economic data")
    _replace(config.DATA / "prices.parquet", lambda f: panel.to_parquet(f, index=False))

    details = save_details(universe, refresh=a.refresh_details)

    print("\nIssues (number of tickers):")
    print(issues.groupby(["severity", "check"])["ticker"].nunique().to_string() if len(issues) else "none")
    excluded = sorted(issues.loc[issues["severity"] == "error", "ticker"].unique())
    print(f"\nExcluded: {', '.join(excluded) or 'none'}")
    print(f"Panel: {len(panel):,} rows, {panel['ticker'].nunique()} tickers, {panel.shape[1]} columns, "
          f"{panel['date'].min().date()} to {panel['date'].max().date()}")
    print(f"Details: {details['full_name'].notna().sum()} of {len(details)} tickers described")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
