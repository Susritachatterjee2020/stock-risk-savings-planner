# Stock risk model and savings planner

Can machine learning pick winning stocks? I tested it carefully, and with these inputs **it could not**. So the project
turned to what can be done: sorting stocks by risk, and a savings planner that explains its advice.

*A learning project with made-up people. Not financial advice.*

![The savings planner app](docs/images/app.jpg)

## Results

| Question | Answer |
|---|---|
| Can a model pick stocks that beat the S&P 500 next month? | **No.** The best scored 50.9%, and always answering "no" scores 51.0% |
| Can next month's volatility be predicted? | **Partly.** On unseen 2025-2026 data, a two-number formula cut the error by 17% |
| Did the best-looking risk model survive the final test? | **No.** One stock rose 4,584% in a year and its numbers exploded |
| Can stocks be sorted by risk? | **Yes.** 68% of those called low risk were in the calmest third, against 33% by chance |

The final test was planned in writing, run once, and reported as it came out: [the plan](FINAL_TEST_PLAN.md) and
[the result](notebooks/05_final_test.ipynb).

![Final test: the linear model's average volatility exploded in summer 2026](docs/images/final_test.png)

## Quick start

Needs Python 3.11 or later and an internet connection for the data.

```powershell
git clone https://github.com/Susritachatterjee2020/stock-risk-savings-planner.git
cd stock-risk-savings-planner
python -m venv .venv
.venv\Scripts\Activate.ps1
pip install -r requirements.txt
python prepare_data.py
python -m streamlit run app.py
```

On Mac or Linux, activate with `source .venv/bin/activate`. If Windows reports a path that is too long, clone into a
short folder such as `C:\code`.

- `prepare_data.py` downloads and builds the dataset in about two minutes.
- The app opens at http://localhost:8501. It runs only on your computer, saves nothing you type, and also works without
  the dataset, minus one table.
- `python -m pytest` runs the tests, which need neither the internet nor the dataset.

## The notebooks, in order

| Notebook | What it shows |
|---|---|
| [1. Clean dataset](notebooks/01_clean_dataset.ipynb) | From 1.6 million daily rows to a clean monthly table |
| [2. First models](notebooks/02_first_models.ipynb) | Logistic regression and LightGBM fail to beat 51% |
| [3. Risk model](notebooks/03_risk_model.ipynb) | Predicting volatility, and how LightGBM memorised COVID |
| [4. Savings planner](notebooks/04_savings_planner.ipynb) | Budgets, emergency funds, goals and risk levels |
| [5. Final test](notebooks/05_final_test.ipynb) | The one-time test on 2025-2026, and what went wrong |

## How the test was kept fair

- **No peeking:** economic figures appear only after they were published, and stocks only after they joined the index.
- **Split by time:** models train on the past and are scored on the future, with a gap in between.
- **Simple baselines first:** every model is compared with something a person could do by hand.
- **Every experiment is kept:** see [experiments.csv](experiments.csv) and [experiments_risk.csv](experiments_risk.csv).
- **One final test:** the code refuses to run it twice.

The biggest remaining weakness is **survivorship bias**: the stock list is today's S&P 500, so companies that failed are
missing. [More on the limits](docs/DATA.md#known-limitations).

## What is where

| Path | Contents |
|---|---|
| [prepare_data.py](prepare_data.py) | Builds the whole dataset, step by step |
| [app.py](app.py) | The local Streamlit app |
| [pipeline/](pipeline) | The code, listed below |
| [notebooks/](notebooks) | The five notebooks above, with their results |
| [tests/](tests) | 80 automated tests |
| [docs/DATA.md](docs/DATA.md) | Every column explained, sources, quality rules and limits |
| [docs/MODELS.md](docs/MODELS.md) | All model results |
| [docs/PLANNER.md](docs/PLANNER.md) | The planner's rules and assumptions |

**Dataset preparation**, in the order it runs:

| Script | Job |
|---|---|
| [config.py](pipeline/config.py) | Dates, tickers and settings |
| [universe.py](pipeline/universe.py) | S&P 500 list from Wikipedia |
| [download.py](pipeline/download.py) | Daily prices from Yahoo Finance, cached |
| [checks.py](pipeline/checks.py) | Finds bad prices, splits and gaps |
| [panel.py](pipeline/panel.py) | Combines the stocks that passed, and locks 2025-2026 |
| [features.py](pipeline/features.py) | Momentum, volatility and drop from peak |
| [macro.py](pipeline/macro.py) | Interest rates, inflation and unemployment from FRED |
| [details.py](pipeline/details.py) | Company descriptions and ETF holdings |
| [dataset.py](pipeline/dataset.py) | The clean monthly table with targets |

**Models and planner:** [models.py](pipeline/models.py), [risk.py](pipeline/risk.py),
[final_test.py](pipeline/final_test.py) and [planner.py](pipeline/planner.py).

## Data and credits

Prices and company details come from Yahoo Finance through `yfinance`, which is unofficial and for personal use, so **the
data is not included here**. The S&P 500 list is from Wikipedia (CC BY-SA), and economic data is from FRED, Federal
Reserve Bank of St. Louis. Built with the help of Claude Code.
