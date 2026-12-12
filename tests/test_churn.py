"""Synthetic tests; no network access or real data in CI."""
import numpy as np
import pandas as pd
import pytest

from churn import CATEGORIES, NUMERIC, candidates, load_data, pipeline, risk_scores
from train import folds, threshold_metrics, tune_threshold

def sample_frame():
    return pd.DataFrame([
        {**dict.fromkeys(NUMERIC, i // 2),
         **dict.fromkeys(CATEGORIES, "a" if i % 4 < 2 else "b"),
         "gender": "Female" if i % 2 else "Male",
         "customerID": f"id-{i}", "Churn": "Yes" if i % 2 else "No"}
        for i in range(100)
    ])

def test_duplicate_inputs_never_cross_folds(tmp_path):
    path = tmp_path / "sample.csv"
    sample_frame().to_csv(path, index=False)
    X, y, groups = load_data(path)
    assert groups.nunique() == 50
    assert "gender" not in X and "customerID" not in X
    validation = []
    for tr, va in folds(X, y, groups, 1729):
        assert set(groups.iloc[tr]).isdisjoint(groups.iloc[va])
        validation.extend(va)
    assert sorted(validation) == list(range(100))

def test_invalid_customer_ids_fail_at_load(tmp_path):
    data = sample_frame()
    data["customerID"] = "duplicate"
    path = tmp_path / "sample.csv"
    data.to_csv(path, index=False)
    with pytest.raises(ValueError, match="single row per customer"):
        load_data(path)

def test_pipeline_handles_blank_and_unseen_values(tmp_path):
    data = sample_frame()
    data["TotalCharges"] = data["TotalCharges"].astype(str)
    data.loc[0, "TotalCharges"] = " "
    path = tmp_path / "sample.csv"
    data.to_csv(path, index=False)
    X, y, _ = load_data(path)
    assert np.isnan(X.loc[0, "TotalCharges"])
    m = pipeline(candidates()["logistic"]).fit(X.iloc[:80], y.iloc[:80])
    X.loc[80, "PaymentMethod"] = "unseen"
    assert np.isfinite(risk_scores(m, X.iloc[80:])).all()

def test_threshold_raises_recall_with_precision_constraint():
    y = np.array([1, 1, 1, 0, 0, 0])
    s = np.array([.7, .43, .33, .28, .18, .10])
    t = tune_threshold(y, s)
    tuned = threshold_metrics(y, s, t)
    assert tuned["precision"] >= .45
    assert tuned["recall"] > threshold_metrics(y, s, .5)["recall"]
    assert sum(tuned[key] for key in ("tp", "tn", "fp", "fn")) == len(y)
