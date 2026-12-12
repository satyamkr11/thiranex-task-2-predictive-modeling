"""Reproducible churn benchmark. Never fits or selects using the holdout."""
import argparse
import hashlib
import json
import platform
from pathlib import Path
from urllib.request import urlretrieve

import joblib
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import sklearn
from sklearn.base import clone
from sklearn.metrics import (
    accuracy_score, average_precision_score, confusion_matrix,
    f1_score, fbeta_score, precision_recall_curve, precision_score,
    recall_score, roc_auc_score, roc_curve,
)
from sklearn.model_selection import StratifiedGroupKFold

from churn import CATEGORIES, DATA_URL, SEED, candidates, load_data, pipeline, risk_scores

def folds(X, y, groups, seed):
    splitter = StratifiedGroupKFold(n_splits=5, shuffle=True, random_state=seed)
    for train, valid in splitter.split(X, y, groups):
        if set(groups.iloc[train]).intersection(groups.iloc[valid]):
            raise RuntimeError("Group leaked across split.")
        if y.iloc[train].nunique() != 2 or y.iloc[valid].nunique() != 2:
            raise ValueError("Both classes must occur in each partition.")
        yield train, valid

def tune_threshold(y, scores):
    """Maximize F2 on training OOF scores, with a 45% precision floor."""
    best = None
    for t in np.arange(0.05, 0.951, 0.005):
        pred = scores >= t
        precision = precision_score(y, pred, zero_division=0)
        if precision < 0.45:
            continue
        rank = (fbeta_score(y, pred, beta=2, zero_division=0), precision, float(t))
        if best is None or rank > best:
            best = rank
    return round(best[2], 3) if best else 0.5

def threshold_metrics(y, scores, threshold):
    labels = scores >= threshold
    tn, fp, fn, tp = confusion_matrix(y, labels, labels=[0, 1]).ravel()
    return {
        "threshold": threshold, "accuracy": accuracy_score(y, labels),
        "precision": precision_score(y, labels, zero_division=0),
        "recall": recall_score(y, labels, zero_division=0),
        "f1": f1_score(y, labels, zero_division=0),
        "f2": fbeta_score(y, labels, beta=2, zero_division=0),
        "tn": int(tn), "fp": int(fp), "fn": int(fn), "tp": int(tp),
    }

def plot_holdout(y, scores, out):
    fig, axes = plt.subplots(1, 2, figsize=(10, 4), layout="constrained")
    fpr, tpr, _ = roc_curve(y, scores)
    axes[0].plot(fpr, tpr, label=f"AUROC {roc_auc_score(y, scores):.3f}")
    axes[0].plot([0, 1], [0, 1], ":", color="gray", label="chance")
    axes[0].set(xlabel="False positive rate", ylabel="True positive rate", title="ROC")
    p, r, _ = precision_recall_curve(y, scores)
    axes[1].plot(r, p, label=f"AP {average_precision_score(y, scores):.3f}")
    axes[1].axhline(y.mean(), ls=":", color="gray", label="test prevalence")
    axes[1].set(xlabel="Recall", ylabel="Precision", title="Precision–recall")
    for ax in axes:
        ax.set(xlim=(0, 1), ylim=(0, 1.02))
        ax.legend()
    fig.suptitle("Selected model | locked holdout")
    fig.savefig(out / "holdout-curves.png", dpi=160)
    plt.close(fig)

def run(data, out):
    X, y, groups = load_data(data)
    train, test = next(folds(X, y, groups, SEED))
    Xt, yt, gt = X.iloc[train], y.iloc[train], groups.iloc[train]
    inner = list(folds(Xt, yt, gt, SEED + 1))
    models = candidates()
    comparisons = []
    all_scores = {}
    for name, model in models.items():
        oof = np.full(len(Xt), np.nan)
        fold_aps, fold_aucs = [], []
        for tr, va in inner:
            p = pipeline(clone(model)).fit(Xt.iloc[tr], yt.iloc[tr])
            s = risk_scores(p, Xt.iloc[va])
            oof[va] = s
            fold_aps.append(average_precision_score(yt.iloc[va], s))
            fold_aucs.append(roc_auc_score(yt.iloc[va], s))
        if not np.isfinite(oof).all():
            raise RuntimeError("Missing OOF scores.")
        comparisons.append({
            "model": name, "mean_ap": float(np.mean(fold_aps)),
            "sd_ap": float(np.std(fold_aps, ddof=1)),
            "mean_roc_auc": float(np.mean(fold_aucs))
        })
        all_scores[name] = oof

    winner = max(comparisons, key=lambda m: (m["mean_ap"], m["mean_roc_auc"]))["model"]
    tuned = tune_threshold(yt, all_scores[winner])
    best = pipeline(clone(models[winner])).fit(Xt, yt)
    y_final = y.iloc[test]
    final = risk_scores(best, X.iloc[test])
    pre = best.named_steps["preprocessing"]
    categories = pre.named_transformers_["cat"].named_steps["encode"].categories_
    report = {
        "data_sha256": hashlib.sha256(data.read_bytes()).hexdigest(),
        "source_reference": DATA_URL,
        "seed": SEED, "inner_folds": 5, "rows": len(X),
        "group_count": int(groups.nunique()),
        "train_rows": len(train), "holdout_rows": len(test),
        "train_churn": int(yt.sum()), "holdout_churn": int(y_final.sum()),
        "versions": {"python": platform.python_version(), "pandas": pd.__version__,
                     "sklearn": sklearn.__version__, "numpy": np.__version__},
        "comparison": sorted(comparisons, key=lambda m: -m["mean_ap"]),
        "selection": winner,
        "validation_threshold": threshold_metrics(yt, all_scores[winner], tuned),
        "holdout": {
            "roc_auc": roc_auc_score(y_final, final),
            "average_precision": average_precision_score(y_final, final),
            "default": threshold_metrics(y_final, final, 0.5),
            "selected": threshold_metrics(y_final, final, tuned),
        },
    }
    out.mkdir(parents=True, exist_ok=True)
    plot_holdout(y_final, final, out)
    (out / "metrics.json").write_text(json.dumps(report, indent=2) + "\n", encoding="utf-8")
    joblib.dump({"model": best, "threshold": tuned, "model_name": winner,
                 "categories": dict(zip(CATEGORIES, [c.tolist() for c in categories])),
                 "sklearn": sklearn.__version__}, out / "churn.joblib", compress=3)
    return report

def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--data", type=Path, default=Path("data/telco.csv"))
    p.add_argument("--out", type=Path, default=Path("artifacts"))
    p.add_argument("--download", action="store_true", help="Fetch pinned IBM sample if absent")
    a = p.parse_args()
    if a.download and not a.data.exists():
        a.data.parent.mkdir(parents=True, exist_ok=True)
        partial = a.data.with_suffix(".part")
        urlretrieve(DATA_URL, partial)
        partial.replace(a.data)
    print(json.dumps(run(a.data, a.out), indent=2))

if __name__ == "__main__":
    main()
