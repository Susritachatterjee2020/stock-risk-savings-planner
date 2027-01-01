"""The one-time test on 2025-2026. Its rules were set before any result was seen.

python -m pipeline.final_test --rehearse   same code on 2021-2024, as often as you like
python -m pipeline.final_test              the real test; refuses to run twice
python -m pipeline.final_test --explain    why it went wrong; does not change the result
"""
import argparse
import json
from pathlib import Path

import pandas as pd

from . import config
from . import risk_model as risk
from .monthly_dataset import build_dataset
from .price_table import load_prices

RESULT = config.ROOT / "results/final_test_scores.json"
METHODS = [risk.LAST_MONTH, risk.LAST_3_MONTHS, risk.FORMULA, risk.LINEAR]


def verdict(improvement: float, low: float) -> str:
    if improvement <= 0:
        return "The model does not hold up"
    return "The model holds up" if low > 0 else "Promising, not proven"


def evaluate(panel: pd.DataFrame, first_year: int, unlocked: bool = False) -> dict:
    """Train on everything known before `first_year`, score on every month from then on."""
    data = risk.build_risk_data(build_dataset(panel), panel, unlocked)
    # November's row is left out because the plan follows the same rule as the yearly retraining
    train = data[data["date"] < pd.Timestamp(first_year - 1, 11, 1)]
    test = data[data["date"] >= pd.Timestamp(first_year, 1, 1)]
    pred = risk.predict_all(train, test, unlocked)[0][METHODS]

    main = risk.score(test, pred)
    linear = main.set_index("method").loc[risk.LINEAR]
    vs_formula = risk.score(test, pred, against=risk.FORMULA).set_index("method").loc[risk.LINEAR]
    years = {str(y): risk.score(test.loc[i], pred.loc[i], n_boot=10).set_index("method")["error"].to_dict()
             for y, i in test.groupby(test["date"].dt.year).groups.items()}
    groups = risk.risk_groups(test, pred[risk.LINEAR])
    monthly = pd.concat([test[["date"]], test[risk.TARGET].rename("actual"), pred], axis=1).groupby("date").mean()
    monthly.index = monthly.index.strftime("%Y-%m-%d")
    return {
        "verdict": verdict(linear["improvement"], linear["low"]),
        "train": [str(train["date"].min().date()), str(train["date"].max().date()), len(train)],
        "test": [str(test["date"].min().date()), str(test["date"].max().date()), len(test)],
        "scores": main.to_dict("records"),
        "linear_vs_formula": vs_formula[["improvement", "low", "high"]].to_dict(),
        "error_by_year": years,
        "risk_groups": pd.crosstab(groups["predicted"], groups["actual"], normalize="index").to_dict("index"),
        "volatility_by_group": groups.groupby("predicted", observed=True)["volatility"].mean().to_dict(),
        "monthly": monthly.round(5).to_dict("index"),
    }


def run_once(path: Path = RESULT, load=load_prices) -> dict:
    if path.exists():
        raise SystemExit(f"The final test has already been run. Its result is in {path.name}.")
    result = evaluate(load(include_holdout=True), pd.Timestamp(config.HOLDOUT_START).year, unlocked=True)
    path.write_text(json.dumps({"run_on": str(pd.Timestamp.now().date()), **result}, indent=1), encoding="utf-8")
    return result


def explain(panel: pd.DataFrame) -> dict:
    """Written AFTER the result was seen, to understand it. It is not a new score."""
    data = risk.build_risk_data(build_dataset(panel), panel, unlocked=True)
    train, test = data[data["date"] < "2024-11-01"], data[data["date"] >= config.HOLDOUT_START]
    pred = risk.predict_all(train, test, unlocked=True)[0][METHODS]
    miss = pred.sub(test[risk.TARGET], axis=0).abs()
    worst = test[["date", "ticker", "name", "momentum_12m"]].assign(
        predicted=pred[risk.LINEAR], actual=test[risk.TARGET], miss=miss[risk.LINEAR]).nlargest(10, "miss")
    by_stock = miss[risk.LINEAR].groupby(test["ticker"]).sum()
    return {"largest_momentum_in_training": train["momentum_12m"].max(),
            "largest_momentum_in_test": test["momentum_12m"].max(),
            "worst_stock": by_stock.idxmax(), "worst_stock_share_of_error": by_stock.max() / by_stock.sum(),
            "middle_error": (miss.median() * 100).to_dict(),
            "linear_closer_than_last_month": (miss[risk.LINEAR] < miss[risk.LAST_MONTH]).mean(),
            "worst_rows": worst.assign(date=worst["date"].astype(str).str[:10]).to_dict("records")}


def show(r: dict) -> None:
    print(f"\n{r['verdict'].upper()}\n\nTrain {r['train']}\nTest  {r['test']}\n")
    print(pd.DataFrame(r["scores"]).round(4).to_string(index=False))
    print("\nLinear vs formula:", {k: round(v, 4) for k, v in r["linear_vs_formula"].items()})
    print("\nError by year\n", pd.DataFrame(r["error_by_year"]).round(2).to_string())
    print("\nPredicted group -> actual group\n", pd.DataFrame(r["risk_groups"]).T.round(3).to_string())
    print("\nActual volatility by predicted group:", {k: round(v, 3) for k, v in r["volatility_by_group"].items()})


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("--rehearse", action="store_true")
    p.add_argument("--explain", action="store_true")
    a = p.parse_args()
    if a.explain:
        text = json.dumps(explain(load_prices(include_holdout=True)), indent=1)
        (config.ROOT / "results/final_test_diagnosis.json").write_text(text, encoding="utf-8")
        print(text)
    else:
        show(evaluate(load_prices(), 2021) if a.rehearse else run_once())
