"""Schema, fold-local preprocessing and an artifact-independent prediction helper."""
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.compose import ColumnTransformer
from sklearn.dummy import DummyClassifier
from sklearn.ensemble import RandomForestClassifier
from sklearn.impute import SimpleImputer
from sklearn.linear_model import LogisticRegression
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder, StandardScaler
from sklearn.tree import DecisionTreeClassifier

SEED = 1729
# No customer identifier or demographic fields (gender and senior status).
NUMERIC = ["tenure", "MonthlyCharges", "TotalCharges"]
CATEGORIES = [
    "Partner", "Dependents", "PhoneService", "MultipleLines", "InternetService",
    "OnlineSecurity", "OnlineBackup", "DeviceProtection", "TechSupport",
    "StreamingTV", "StreamingMovies", "Contract", "PaperlessBilling", "PaymentMethod",
]
FEATURES = NUMERIC + CATEGORIES
DATA_URL = (
    "https://raw.githubusercontent.com/IBM/telco-customer-churn-on-icp4d/"
    "d5371f5d83a446ad5673cbcca3b814b926491f8a/data/Telco-Customer-Churn.csv"
)

def load_data(path: Path):
    """Return normalized features, labels and groups of identical model inputs."""
    raw = pd.read_csv(path)
    required = set(FEATURES + ["customerID", "Churn"])
    if missing := required.difference(raw.columns):
        raise ValueError(f"Missing required columns: {sorted(missing)}")
    if raw["customerID"].isna().any() or raw["customerID"].duplicated().any():
        raise ValueError("Expected a single row per customer and no missing IDs.")
    y = raw["Churn"].map({"No": 0, "Yes": 1})
    if y.isna().any() or y.nunique() != 2:
        raise ValueError("Churn must contain only 'Yes' and 'No' and include both classes.")
    X = raw[FEATURES].copy()
    for col in NUMERIC:
        X[col] = pd.to_numeric(X[col], errors="coerce")
    # Group exact duplicate feature vectors after dropping excluded columns. The
    # label is NOT part of the group key, even if labels differ for the same vector.
    groups = pd.util.hash_pandas_object(X, index=False)
    return X, y.astype("int8"), groups

def candidates():
    return {
        "prior_baseline": DummyClassifier(strategy="prior"),
        "logistic": LogisticRegression(max_iter=2000, random_state=SEED),
        "logistic_balanced": LogisticRegression(
            class_weight="balanced", max_iter=2000, random_state=SEED
        ),
        "decision_tree": DecisionTreeClassifier(
            max_depth=5, min_samples_leaf=20, random_state=SEED
        ),
        "random_forest": RandomForestClassifier(
            n_estimators=200, max_depth=9, min_samples_leaf=5,
            n_jobs=1, random_state=SEED
        ),
    }

def pipeline(model):
    # A new preprocessor per fit prevents one pipeline from mutating another.
    return Pipeline([
        ("preprocessing", ColumnTransformer([
            ("num", Pipeline([
                ("impute", SimpleImputer(strategy="median")),
                ("scale", StandardScaler())
            ]), NUMERIC),
            ("cat", Pipeline([
                ("impute", SimpleImputer(strategy="most_frequent")),
                ("encode", OneHotEncoder(handle_unknown="ignore"))
            ]), CATEGORIES)
        ])),
        ("model", model)
    ])

def risk_scores(model, X):
    """Return the positive class score using the fitted class order."""
    pos = np.flatnonzero(model.classes_ == 1)
    if len(pos) != 1:
        raise ValueError("Missing trained positive class.")
    return model.predict_proba(X)[:, int(pos[0])]
