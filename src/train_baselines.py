"""Step 3 - baseline models on TwiBot-22 with the official train / val / test split.

Models: majority class (sanity floor), Logistic Regression, Decision Tree, Random Forest.

Design choices (explained in the report):
  * Counts are heavy-tailed (followers: median ~900, max 130M) -> log1p before LR.
    Tree models do not care about monotone transforms, so they get the same input.
  * Train has 7.8% bots but val/test have ~28-29% -> class_weight="balanced",
    and the decision threshold is chosen on val to maximise F1 (never on test).
  * Hyper-parameters (DT depth, RF leaf size) are picked on val as well.

Usage: python src/train_baselines.py
Writes results/baselines_twibot22.csv and results/figures/baselines_twibot22_*.png
"""
import time
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from sklearn.dummy import DummyClassifier
from sklearn.ensemble import RandomForestClassifier
from sklearn.impute import SimpleImputer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import (ConfusionMatrixDisplay, accuracy_score, f1_score,
                             precision_score, recall_score, roc_auc_score)
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import FunctionTransformer, StandardScaler
from sklearn.tree import DecisionTreeClassifier

from build_features import ALL_FEATURES

ROOT = Path(__file__).resolve().parents[1]
SEED = 42

# Non-negative, heavy-tailed columns that get log1p.
LOG_COLS = [
    "followers_count", "following_count", "tweet_count", "listed_count",
    "account_age_days", "tweets_per_day", "followers_per_day",
    "follower_following_ratio", "listed_per_follower", "description_len",
]


def log_transform(X: pd.DataFrame) -> pd.DataFrame:
    X = X.copy()
    X[LOG_COLS] = np.log1p(X[LOG_COLS])
    return X


def make_models():
    log = FunctionTransformer(log_transform, feature_names_out="one-to-one")
    return {
        "Majority class": [DummyClassifier(strategy="most_frequent")],
        "Logistic Regression": [
            make_pipeline(log, SimpleImputer(strategy="median"), StandardScaler(),
                          LogisticRegression(C=c, class_weight="balanced", max_iter=2000))
            for c in (0.01, 0.1, 1.0)
        ],
        "Decision Tree": [
            make_pipeline(SimpleImputer(strategy="median"),
                          DecisionTreeClassifier(max_depth=d, min_samples_leaf=50,
                                                 class_weight="balanced", random_state=SEED))
            for d in (5, 10, 15, 20)
        ],
        "Random Forest": [
            make_pipeline(SimpleImputer(strategy="median"),
                          RandomForestClassifier(n_estimators=200, min_samples_leaf=leaf,
                                                 class_weight="balanced", n_jobs=-1,
                                                 random_state=SEED))
            for leaf in (5, 20)
        ],
    }


def best_threshold(y, p):
    grid = np.linspace(0.05, 0.95, 91)
    f1s = [f1_score(y, p >= t, zero_division=0) for t in grid]
    i = int(np.argmax(f1s))
    return grid[i], f1s[i]


def evaluate(y, p, thr):
    yhat = (p >= thr).astype(int)
    return {
        "accuracy": accuracy_score(y, yhat),
        "precision": precision_score(y, yhat, zero_division=0),
        "recall": recall_score(y, yhat),
        "f1": f1_score(y, yhat),
        "roc_auc": roc_auc_score(y, p) if len(np.unique(p)) > 1 else 0.5,
    }


def main():
    df = pd.read_csv(ROOT / "data" / "processed" / "TwiBot-22_features.csv")
    parts = {s: df[df["split"] == s] for s in ("train", "val", "test")}
    X = {s: d[ALL_FEATURES] for s, d in parts.items()}
    y = {s: d["label"].to_numpy() for s, d in parts.items()}

    rows, fitted = [], {}
    for name, candidates in make_models().items():
        best = None
        for model in candidates:
            t0 = time.time()
            model.fit(X["train"], y["train"])
            p_val = model.predict_proba(X["val"])[:, 1]
            thr, f1_val = best_threshold(y["val"], p_val)
            print(f"  {name:20s} {model.steps[-1][1] if hasattr(model, 'steps') else model}"
                  f"  val F1={f1_val:.3f} thr={thr:.2f}  ({time.time() - t0:.0f}s)")
            if best is None or f1_val > best[1]:
                best = (model, f1_val, thr)
        model, f1_val, thr = best
        if name == "Majority class":
            thr = 0.5  # threshold search is meaningless for a constant predictor
        p_test = model.predict_proba(X["test"])[:, 1]
        res = evaluate(y["test"], p_test, thr)
        rows.append({"model": name, "threshold": round(thr, 2), "val_f1": round(f1_val, 4),
                     **{f"test_{k}": round(v, 4) for k, v in res.items()}})
        fitted[name] = (model, thr, p_test)
        print(f"-> {name}: test F1={res['f1']:.3f}  AUC={res['roc_auc']:.3f}\n")

    out = pd.DataFrame(rows)
    (ROOT / "results" / "figures").mkdir(parents=True, exist_ok=True)
    out.to_csv(ROOT / "results" / "baselines_twibot22.csv", index=False)
    print(out.to_string(index=False))

    # Confusion matrices on test
    names = [n for n in fitted if n != "Majority class"]
    fig, axes = plt.subplots(1, len(names), figsize=(4.2 * len(names), 4))
    for ax, n in zip(axes, names):
        _, thr, p = fitted[n]
        ConfusionMatrixDisplay.from_predictions(
            y["test"], (p >= thr).astype(int), display_labels=["human", "bot"],
            values_format=",", colorbar=False, ax=ax)
        ax.set_title(n)
    fig.tight_layout()
    fig.savefig(ROOT / "results" / "figures" / "baselines_twibot22_confusion.png", dpi=150)

    # Random Forest feature importance
    rf = fitted["Random Forest"][0].steps[-1][1]
    imp = pd.Series(rf.feature_importances_, index=ALL_FEATURES).sort_values()
    imp.to_csv(ROOT / "results" / "rf_feature_importance_twibot22.csv", header=["importance"])
    fig, ax = plt.subplots(figsize=(6, 6))
    imp.plot.barh(ax=ax)
    ax.set_title("Random Forest feature importance (TwiBot-22)")
    fig.tight_layout()
    fig.savefig(ROOT / "results" / "figures" / "baselines_twibot22_rf_importance.png", dpi=150)
    print("\nTop features:\n" + imp.sort_values(ascending=False).head(8).round(3).to_string())


if __name__ == "__main__":
    main()
