import numpy as np
import pandas as pd
import pytest

from pipeline.monthly_dataset import FEATURES
from pipeline.stock_picking_models import MODELS, compare, fit_predict, log_experiments, score, walk_forward


def make_data(signal, seed=0):
    rng = np.random.default_rng(seed)
    months = pd.date_range("2012-01-31", "2024-10-31", freq="ME")
    months = months[(months < "2020-11-01") | (months >= "2021-01-01")]
    df = pd.DataFrame({"date": np.repeat(months, 100)})
    df[FEATURES] = rng.normal(size=(len(df), len(FEATURES)))
    df["target_vs_index"] = signal * df["momentum_6m"] + rng.normal(size=len(df))
    df["beat_index"] = (df["target_vs_index"] > 0).astype(int)
    df["split"] = np.where(df["date"] < "2021-01-01", "train", "validation")
    return df


@pytest.mark.parametrize("signal, low, high", [(1.0, 0.68, 0.80), (0.0, 0.47, 0.53)])
def test_finds_real_signal_and_not_noise(signal, low, high):
    results, _ = compare(make_data(signal))
    assert len(results) == 4
    assert results["accuracy"].between(low, high).all()
    assert (results["edge_low"] > 0).all() == (signal > 0)


def test_score_by_hand():
    test = pd.DataFrame({"date": pd.to_datetime(["2022-01-31"] * 3 + ["2022-02-28"] * 2),
                         "beat_index": [1, 0, 0, 1, 0], "target_vs_index": [.3, -.1, -.2, .1, -.1]})
    s = score(test, np.array([.9, .2, .6, .4, .3]))
    assert s["accuracy"] == pytest.approx(3 / 5)
    assert s["constant_answer"] == pytest.approx(3 / 5)
    assert s["edge"] == pytest.approx(0)
    assert s["rank_corr"] == pytest.approx((0.5 + 1) / 2)


def test_guards():
    data = make_data(0)
    train, valid = data[data["split"] == "train"], data[data["split"] == "validation"]
    with pytest.raises(ValueError, match="before"):
        fit_predict(MODELS[0], valid, train, FEATURES)
    locked = valid.assign(date=pd.Timestamp("2025-01-31"))
    with pytest.raises(ValueError, match="locked"):
        fit_predict(MODELS[0], train, locked, FEATURES)


def test_walk_forward_trains_only_on_known_results(monkeypatch):
    seen = []

    def spy(name, train, test, features):
        seen.append((train["date"].max(), test["date"].min()))
        return None, np.linspace(0, 1, len(test))

    monkeypatch.setattr("pipeline.stock_picking_models.fit_predict", spy)
    out = walk_forward(make_data(0), FEATURES, first_year=2018)
    assert sorted(out["year"].unique()) == list(range(2018, 2025))
    assert all(tr.month == 10 and tr.year == te.year - 1 for tr, te in seen)


def test_log_keeps_one_row_per_experiment(tmp_path):
    r = pd.DataFrame({"model": MODELS, "features": "all 20", "accuracy": [.5, .51]})
    log_experiments(r, tmp_path / "e.csv")
    assert len(log_experiments(r, tmp_path / "e.csv")) == 2
    assert len(log_experiments(r.assign(features="other"), tmp_path / "e.csv")) == 4
