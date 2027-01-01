"""First models, and a fair way to score them.

Settings were chosen before seeing any validation score and are not tuned on it.
"""
from pathlib import Path

import numpy as np
import pandas as pd
from lightgbm import LGBMClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import roc_auc_score
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler

from . import config
from .monthly_dataset import FEATURES, MACRO_FEATURES

TARGET = "beat_index"
FEATURE_SETS = {
    "all 20": FEATURES,
    "no economic data": [f for f in FEATURES if f not in MACRO_FEATURES],
}


def make_model(name: str):
    if name == "Logistic regression":
        return make_pipeline(StandardScaler(), LogisticRegression(C=0.1, max_iter=2000))
    if name == "LightGBM":
        # Small, slow-learning trees with big leaves: the signal is weak and easy to overfit
        return LGBMClassifier(
            n_estimators=200, learning_rate=0.03, num_leaves=15, min_child_samples=500,
            subsample=0.8, subsample_freq=1, colsample_bytree=0.8, reg_lambda=10,
            random_state=0, deterministic=True, force_row_wise=True, n_jobs=4, verbose=-1)
    raise ValueError(name)


MODELS = ["Logistic regression", "LightGBM"]


def fit_predict(name: str, train: pd.DataFrame, test: pd.DataFrame, features: list[str]):
    """Return the fitted model and its probability that each test row beats the index."""
    if max(train["date"].max(), test["date"].max()) >= pd.Timestamp(config.HOLDOUT_START):
        raise ValueError("2025-2026 is locked")
    if train["date"].max() >= test["date"].min():
        raise ValueError("training data must come before test data")
    model = make_model(name).fit(train[features], train[TARGET])
    return model, model.predict_proba(test[features])[:, 1]


def score(test: pd.DataFrame, prob: np.ndarray, n_boot: int = 5000) -> dict[str, float]:
    """Accuracy against the constant answer, with a range that treats a MONTH as one sample.

    Stocks in a month rise and fall together, so counting rows would overstate certainty.
    """
    said_yes = prob > 0.5
    y = test[TARGET].to_numpy() == 1
    constant = max(y.mean(), 1 - y.mean())
    month = pd.DataFrame({"right": said_yes == y, "no": ~y, "n": 1}).groupby(test["date"].to_numpy()).sum()

    m = month.to_numpy(float)
    pick = np.random.default_rng(0).integers(0, len(m), (n_boot, len(m)))
    right, no, n = m[pick].sum(axis=1).T
    acc = right / n
    edge = acc - np.maximum(no / n, 1 - no / n)  # the constant answer is re-chosen each time

    ic = pd.DataFrame({"p": prob, "t": test["target_vs_index"].to_numpy()}).groupby(
        test["date"].to_numpy()).apply(lambda g: g["p"].corr(g["t"], method="spearman"))
    return {"accuracy": (said_yes == y).mean(), "constant_answer": constant,
            "edge": (said_yes == y).mean() - constant,
            "acc_low": np.quantile(acc, .025), "acc_high": np.quantile(acc, .975),
            "edge_low": np.quantile(edge, .025), "edge_high": np.quantile(edge, .975),
            "auc": roc_auc_score(y, prob), "said_yes": said_yes.mean(),
            "rank_corr": ic.mean(), "rank_corr_t": ic.mean() / ic.std() * len(ic) ** 0.5}


def compare(data: pd.DataFrame) -> tuple[pd.DataFrame, dict]:
    """Every model with every feature set: train on `train`, score on `validation`."""
    train, valid = (data[data["split"] == s] for s in ("train", "validation"))
    rows, fitted = [], {}
    for name in MODELS:
        for label, features in FEATURE_SETS.items():
            model, prob = fit_predict(name, train, valid, features)
            train_acc = ((model.predict_proba(train[features])[:, 1] > .5) == (train[TARGET] == 1)).mean()
            rows.append({"model": name, "features": label, "train_accuracy": train_acc, **score(valid, prob)})
            fitted[name, label] = model
    return pd.DataFrame(rows), fitted


def walk_forward(data: pd.DataFrame, features: list[str], first_year: int = 2016) -> pd.DataFrame:
    """Retrain before each year on everything known by then, and score that year.

    Training stops at the previous October: November's result is only known in January.
    """
    rows = []
    for year in range(first_year, data["date"].max().year + 1):
        test = data[data["date"].dt.year == year]
        train = data[data["date"] < pd.Timestamp(year - 1, 11, 1)]
        for name in MODELS:
            s = score(test, fit_predict(name, train, test, features)[1], n_boot=10)
            rows.append({"year": year, "model": name,
                         **{k: s[k] for k in ("accuracy", "constant_answer", "edge", "rank_corr")}})
    return pd.DataFrame(rows)


def log_experiments(results: pd.DataFrame, path: Path = config.ROOT / "results/stock_picking_experiments.csv") -> pd.DataFrame:
    """Keep every experiment, good or bad. Re-running one replaces its row."""
    new = results.assign(settings=[" ".join(repr(make_model(m)).split()) for m in results["model"]],
                         validation="2021-01 to 2024-10", run_on=pd.Timestamp.now().strftime("%Y-%m-%d"))
    if path.exists():
        new = pd.concat([pd.read_csv(path), new], ignore_index=True)
    new = new.drop_duplicates(["model", "features", "settings", "validation"], keep="last")
    new.round(5).to_csv(path, index=False)
    return new
