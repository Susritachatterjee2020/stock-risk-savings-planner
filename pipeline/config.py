from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
DATA = ROOT / "data"

START = "2011-01-01"
END = "2026-12-31"            # inclusive; fixed so that runs are repeatable
HOLDOUT_START = "2025-01-01"  # locked test period: see panel.load_prices

BENCHMARK = "SPY"  # also supplies the trading calendar
SECTOR_ETFS = {
    "XLB": "Materials", "XLC": "Communication Services", "XLE": "Energy",
    "XLF": "Financials", "XLI": "Industrials", "XLK": "Information Technology",
    "XLP": "Consumer Staples", "XLRE": "Real Estate", "XLU": "Utilities",
    "XLV": "Health Care", "XLY": "Consumer Discretionary",
}
SP500_URL = "https://en.wikipedia.org/wiki/List_of_S%26P_500_companies"

BATCH_SIZE = 50  # tickers per Yahoo request group
THREADS = 8      # modest, to stay polite to a free service
