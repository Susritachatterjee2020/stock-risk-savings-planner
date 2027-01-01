# The dataset

[Back to the README](../README.md)

Daily prices, economic data and company details, and the clean monthly table built from them.
To build it, run `python prepare_data.py`. The data itself is not in this repository, because Yahoo Finance's
prices and descriptions are not ours to redistribute.

## What the words mean

- **Ticker:** the short code that identifies a stock or fund on an exchange. `AAPL` is Apple,
  `JPM` is JPMorgan Chase. It is the key that links all the files here.
- **Stock:** a share of one company.
- **ETF:** a fund that trades like a stock but holds many stocks. `XLE` holds the energy
  companies of the S&P 500; `SPY` holds the whole index.

| Price column | Meaning |
|---|---|
| `ticker`, `name`, `date` | Which stock or ETF, and which trading day |
| `open`, `high`, `low`, `close` | First, highest, lowest and last price of the day, in US dollars |
| `adj_close` | Close adjusted for dividends and splits; use this for returns |
| `volume` | Shares traded that day |
| `dividend`, `split` | Cash paid per share, and split ratio, on that day (0 if none) |
| `sector` | Type of business |
| `kind` | `stock`, `sector_etf` or `benchmark` (SPY) |
| `in_index` | Whether the stock was in the S&P 500 that day; always False for ETFs |

**Calculated columns** use only that day and earlier days. They are fractions (0.05 means 5%)
and are empty until a stock has enough history. A month is 21 trading days, a year is 252.

| Column | Meaning |
|---|---|
| `return_1m` | Change over the last month |
| `momentum_3m`, `momentum_6m` | Change over the last 3 and 6 months |
| `momentum_12m` | Change from a year ago to a month ago (skips the latest month, the usual definition) |
| `volatility_1m`, `volatility_3m` | How much the price jumps around, as a yearly rate; higher is riskier |
| `drop_from_peak` | How far below its highest close of the past year; 0 means at the peak |

**Economic columns** are in percent (4.5 means 4.5%) and are the same for every ticker on a day.

| Column | Meaning | FRED series | Shown from |
|---|---|---|---|
| `fed_funds_rate` | Short-term rate steered by the US central bank | DFF | 2 business days later |
| `treasury_10y`, `treasury_2y` | Cost of US government borrowing for 10 and 2 years | DGS10, DGS2 | 2 business days later |
| `yield_curve` | 10-year minus 2-year; below 0 is often read as a recession warning | | |
| `inflation_yoy` | Rise in consumer prices over a year | CPIAUCNS | First day of the second month after |
| `unemployment` | Share of the workforce without a job | UNRATE | First day of the second month after |

The delay stops the data from showing figures before they were published.

## Output (in `data/`, not committed)

| File | Contents |
|---|---|
| `universe.csv` | Tickers, sectors and the date each stock joined the index |
| `details.csv` | One row per ticker: full name, sector, industry, headquarters, employees, description |
| `etf_holdings.csv` | One row per ETF and stock it holds, with weights for the top 10 |
| `details_raw.json` | Cached details as downloaded |
| `macro_raw.csv` | Economic data as downloaded |
| `raw/*.parquet` | Prices as downloaded, one file per ticker |
| `manifest.json` | Date range and download time per ticker |
| `quality_report.csv` | Every problem found |
| `prices.parquet` | The combined table with all columns above, without tickers that failed |

```python
from pipeline.price_table import load_prices
prices = load_prices()                       # ends 2024-12-31
stocks = prices[prices["in_index"]]          # only dates when the stock was in the S&P 500
```

- Use `adj_close` for returns: it includes splits and dividends. Use it only as a ratio
  between dates, because its level is revised whenever a later dividend is paid.
- 2025-2026 is the locked test period. `load_prices(include_holdout=True)` loads it, and
  should be used once, at the end.

## The model-ready dataset

**Start with [the notebook](../notebooks/01_dataset_preparation.ipynb)**, which shows each step with code and a preview. `python -m pipeline.monthly_dataset` builds
`data/model_data.parquet` and `data/model_data.csv`: 54,762 rows, one per stock per month.

- **Kept:** S&P 500 members with a full year of history, on the last trading day of each month.
- **Inputs (20):** the 7 calculated columns, their rank within the month (`_rank`, 0 to 1), and the
  6 economic columns. The list is `FEATURES` in `pipeline/monthly_dataset.py`.
- **Targets, never inputs:** `target_return` (next month's return), `target_vs_index` (minus SPY),
  `target_rank`, and `beat_index` (1 if it beat SPY). Buying happens one trading day after the
  features are known.
- **Split:** `train` is January 2012 to October 2020 and `validation` is January 2021 to October 2024.
  The months in between are dropped because their results overlap. 2025-2026 is not in the file.
- **Score to compare with:** always giving the more common answer is right 50.9% of the time in training and
  51.0% in validation.

## Quality rules

Prices are never altered. An **error** leaves the ticker out; a **warning** keeps it.

- **Errors:** failed download, bad dates, missing or non-positive prices, over 1% of trading
  days missing, stale data, unapplied splits, unreliable spin-off days.
- **Warnings:** moves over 40%, flat prices, zero volume, inconsistent high/low, and others.
- **Trimmed:** history before a stock traded properly, such as Ferguson's years of stale
  over-the-counter quotes before its US listing.

Seven tickers are excluded for spin-off days that Yahoo appears to record badly: DD, DHR, EXPE,
HPQ, LDOS, TMUS, VTR. For example, Danaher's 2016 spin-off is counted twice, which creates
a false +61% return. HPQ may be a false alarm; the rule is applied uniformly, with no exceptions.

## Sources

- Prices, company descriptions and ETF weights: Yahoo Finance, through `yfinance` (unofficial).
- Economic data: FRED, Federal Reserve Bank of St. Louis (from the Federal Reserve Board and
  the Bureau of Labor Statistics).
- S&P 500 list, sectors and join dates: Wikipedia, "List of S&P 500 companies", CC BY-SA.

## Known limitations

- **Details are today's facts.** Use `details.csv` and `etf_holdings.csv` for display, never as
  model inputs for past dates.
- ETF members are worked out from each stock's sector, not taken from the fund's own holdings
  file. Yahoo's top 10 for every ETF agrees with them. Weights beyond the top 10 are blank.
- **Survivorship bias.** The list is today's S&P 500. Of about 500 members at the end of each
  year, the data covers 277 in 2011, 404 in 2020 and 456 in 2024. The missing companies were
  acquired, shrank or failed, so **backtests will look better than reality**, most of all in
  early years. `in_index` stops a stock being used before it joined, but cannot restore
  the missing ones. Compare with an equal-weight portfolio of the same stocks, and repeat
  the test on the sector ETFs.
- Spin-off errors that cause a move under 10% are not detected.
- Unemployment uses the latest revised figures, which can differ by about 0.1 points from what
  was first published. The other economic series are rarely revised.
- There is no second price source to compare against.
- Yahoo data is unofficial, may change, and is for personal use. Do not redistribute it.
- Sectors are today's classification, not the historical one.
- XLRE starts in 2015 and XLC in 2018.
