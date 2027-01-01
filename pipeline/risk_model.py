"""Predict how much each stock will swing next month (its volatility).

Settings, inputs and the main score were fixed before seeing any validation result.
Main score: average error in volatility points, against "same as last month".
"""
from pathlib import Path

import numpy as np
import pandas as pd
from lightgbm import LGBMRegressor
from sklearn.linear_model import LinearRegression
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler

from . import config

YEAR = 252
MIN_DAYS = 15
TARGET = "next_volatility"

VOLS = ["volatility_1m", "volatility_3m", "volatility_12m", "market_volatility_1m"]
INPUTS = [f"log_{v}" for v in VOLS] + [
    "return_1m", "momentum_3m", "momentum_6m", "momentum_12m", "drop_from_peak"]

LAST_MONTH, LAST_3_MONTHS = "Same as last month", "Same as last 3 months"
FORMULA, LINEAR, TREES = "Two-number formula", "Linear model", "LightGBM"
BASELINES = {LAST_MONTH: "volatility_1m", LAST_3_MONTHS: "volatility_3m"}
FITTED = {FORMULA: INPUTS[:2], LINEAR: INPUTS, TREES: INPUTS}
METHODS = [*BASELINES, *FITTED]


def build_risk_data(model_data: pd.DataFrame, panel: pd.DataFrame, unlocked: bool = False) -> pd.DataFrame:
    """Add the target and two more inputs to the clean monthly table.

    Target: volatility of the daily returns in the calendar month AFTER the row's date.
    """
    if not unlocked and panel["date"].max() >= pd.Timestamp(config.HOLDOUT_START):
        raise ValueError("2025-2026 is locked")
    p = panel[["ticker", "date", "adj_close", "volatility_1m"]].sort_values(["ticker", "date"], ignore_index=True)
    p["ret"] = p.groupby("ticker")["adj_close"].pct_change(fill_method=None)
    p["volatility_12m"] = p.groupby("ticker")["ret"].rolling(YEAR - 1).std().to_numpy() * YEAR ** 0.5
    p["month"] = p["date"].dt.to_period("M")

    after = p.groupby(["ticker", "month"])["ret"].agg(["std", "count"]).reset_index()
    after[TARGET] = after["std"].where(after["count"] >= MIN_DAYS) * YEAR ** 0.5
    after["month"] -= 1  # so that October's row receives November's volatility
    market = p.loc[p["ticker"] == config.BENCHMARK, ["date", "volatility_1m"]].rename(
        columns={"volatility_1m": "market_volatility_1m"})

    keep = ["date", "ticker", "name", "sector", "split", "volatility_1m", "volatility_3m", *INPUTS[4:]]
    df = model_data[keep].assign(month=model_data["date"].dt.to_period("M"))
    df = (df.merge(p[["date", "ticker", "volatility_12m"]], on=["date", "ticker"], how="left", validate="one_to_one")
            .merge(market, on="date", how="left", validate="many_to_one")
            .merge(after[["ticker", "month", TARGET]], on=["ticker", "month"], how="left", validate="one_to_one")
            .drop(columns="month"))
    for v in VOLS:
        df[f"log_{v}"] = np.log(df[v])
    bad = df[[*INPUTS, TARGET]].isna().any(axis=1) | (df[TARGET] <= 0)
    if bad.mean() > 0.01:
        raise ValueError(f"{bad.mean():.1%} of rows are unusable")
    return df[~bad].reset_index(drop=True)


def make_model(name: str):
    if name in (FORMULA, LINEAR):
        return make_pipeline(StandardScaler(), LinearRegression())
    if name == TREES:
        return LGBMRegressor(
            n_estimators=200, learning_rate=0.03, num_leaves=15, min_child_samples=500,
            subsample=0.8, subsample_freq=1, colsample_bytree=0.8, reg_lambda=10,
            random_state=0, deterministic=True, force_row_wise=True, n_jobs=4, verbose=-1)
    raise ValueError(name)


def predict_all(train: pd.DataFrame, test: pd.DataFrame, unlocked: bool = False) -> tuple[pd.DataFrame, dict]:
    """Volatility predicted by every method, one column each."""
    if not unlocked and max(train["date"].max(), test["date"].max()) >= pd.Timestamp(config.HOLDOUT_START):
        raise ValueError("2025-2026 is locked")
    if train["date"].max() >= test["date"].min():
        raise ValueError("training data must come before test data")
    out = {name: test[col] for name, col in BASELINES.items()}
    fitted = {}
    for name, inputs in FITTED.items():
        # Learn the logarithm: volatility is skewed, and 10% to 20% matters as much as 20% to 40%
        fitted[name] = make_model(name).fit(train[inputs], np.log(train[TARGET]))
        out[name] = np.exp(fitted[name].predict(test[inputs]))
    return pd.DataFrame(out, index=test.index), fitted


def score(test: pd.DataFrame, pred: pd.DataFrame, against: str = LAST_MONTH, n_boot: int = 5000) -> pd.DataFrame:
    """Errors in volatility points (1 = one percentage point a year).

    The range for the improvement resamples whole months, since stocks move together.
    """
    actual, month = test[TARGET], test["date"]
    err = pred.sub(actual, axis=0).abs() * 100
    sums, n = err.groupby(month).sum().to_numpy(), err.groupby(month).size().to_numpy()
    pick = np.random.default_rng(0).integers(0, len(n), (n_boot, len(n)))
    boot = sums[pick].sum(axis=1) / n[pick].sum(axis=1)[:, None]
    gain = 1 - boot / boot[:, [pred.columns.get_loc(against)]]

    log_a = np.log(actual)
    rows = []
    for i, name in enumerate(pred):
        log_p = np.log(pred[name])
        ranks = pd.DataFrame({"a": actual, "p": pred[name]}).groupby(month)
        rows.append({"method": name, "error": err[name].mean(),
                     "improvement": 1 - err[name].mean() / err[against].mean(),
                     "low": np.quantile(gain[:, i], .025), "high": np.quantile(gain[:, i], .975),
                     "r2": 1 - ((log_a - log_p) ** 2).sum() / ((log_a - log_a.mean()) ** 2).sum(),
                     "rank_corr": ranks.apply(lambda g: g["a"].corr(g["p"], method="spearman")).mean(),
                     "bias": (pred[name] - actual).mean() * 100})
    return pd.DataFrame(rows)


def walk_forward(data: pd.DataFrame, first_year: int = 2016) -> pd.DataFrame:
    """Retrain before each year and score that year."""
    rows = []
    for year in range(first_year, data["date"].max().year + 1):
        test = data[data["date"].dt.year == year]
        train = data[data["date"] < pd.Timestamp(year - 1, 11, 1)]
        rows.append(score(test, predict_all(train, test)[0], n_boot=10).assign(year=year))
    return pd.concat(rows, ignore_index=True)


def risk_groups(test: pd.DataFrame, pred: pd.Series) -> pd.DataFrame:
    """Sort stocks into thirds each month by predicted and by actual volatility."""
    def thirds(s):
        r = s.groupby(test["date"]).rank(pct=True, method="first")
        return pd.cut(r, [0, 1 / 3, 2 / 3, 1], labels=["Low", "Medium", "High"])

    return pd.DataFrame({"predicted": thirds(pred), "actual": thirds(test[TARGET]),
                         "volatility": test[TARGET]})


def log_experiments(results: pd.DataFrame, path: Path = config.ROOT / "results/risk_model_experiments.csv") -> pd.DataFrame:
    """Keep every experiment. Re-running one replaces its row."""
    new = results.assign(
        inputs=[" ".join(FITTED.get(m, [BASELINES.get(m, "")])) for m in results["method"]],
        settings=[" ".join(repr(make_model(m)).split()) if m in FITTED else "none" for m in results["method"]],
        validation="2021-01 to 2024-10", run_on=pd.Timestamp.now().strftime("%Y-%m-%d"))
    if path.exists():
        new = pd.concat([pd.read_csv(path), new], ignore_index=True)
    new = new.drop_duplicates(["method", "inputs", "settings", "validation"], keep="last")
    new.round(5).to_csv(path, index=False)
    return new


def group_summary(data: pd.DataFrame) -> pd.DataFrame:
    """Size and predicted volatility of each risk group in October 2024.

    The linear model only sorts the stocks. The volatility comes from the two-number formula,
    because the linear model's numbers failed the final test.
    """
    now = data[data["date"] == data["date"].max()].reset_index(drop=True)
    predicted = predict_all(data[data["split"] == "train"], now)[0]
    out = pd.DataFrame({"group": risk_groups(now, predicted[LINEAR])["predicted"], "v": predicted[FORMULA]})
    out = out.groupby("group", observed=True)["v"].agg(stocks="size", volatility="mean").reset_index()
    return out.assign(as_of=now["date"][0].date())


if __name__ == "__main__":
    from .price_table import load_prices

    table = group_summary(build_risk_data(pd.read_parquet(config.DATA / "model_data.parquet"), load_prices()))
    table.to_csv(config.DATA / "risk_groups.csv", index=False)
    print(table.to_string(index=False))
