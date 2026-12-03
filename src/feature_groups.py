"""Step 4 - do behaviour-derived and profile features help beyond raw counts?

Same TwiBot-22 official split and same recipe as Step 3 (class_weight="balanced",
threshold chosen on val). Only the set of input columns changes:

    Basic                 raw API counts and flags
    Basic + Derived       + account age, tweets/day, follower ratios ...
    Basic + Profile       + description / url / location / name features
    All                   all three groups

Random Forest is run with 3 seeds so we can tell real gains from noise.

Usage: python src/feature_groups.py
Writes results/feature_groups_twibot22.csv and results/figures/feature_groups_twibot22.png
"""
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from sklearn.ensemble import RandomForestClassifier
from sklearn.impute import SimpleImputer
from sklearn.linear_model import LogisticRegression
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import FunctionTransformer, StandardScaler

from build_features import BASIC_FEATURES, DERIVED_FEATURES, PROFILE_FEATURES
from train_baselines import LOG_COLS, best_threshold, evaluate

ROOT = Path(__file__).resolve().parents[1]

GROUPS = {
    "Basic": BASIC_FEATURES,
    "Basic + Derived": BASIC_FEATURES + DERIVED_FEATURES,
    "Basic + Profile": BASIC_FEATURES + PROFILE_FEATURES,
    "All": BASIC_FEATURES + DERIVED_FEATURES + PROFILE_FEATURES,
}


def lr(cols):
    log_cols = [c for c in LOG_COLS if c in cols]

    def f(X):
        X = X.copy()
        X[log_cols] = np.log1p(X[log_cols])
        return X

    return make_pipeline(FunctionTransformer(f), SimpleImputer(strategy="median"), StandardScaler(),
                         LogisticRegression(C=1.0, class_weight="balanced", max_iter=2000))


def rf(seed):
    return make_pipeline(SimpleImputer(strategy="median"),
                         RandomForestClassifier(n_estimators=200, min_samples_leaf=5,
                                                class_weight="balanced", n_jobs=-1, random_state=seed))


def run(model, cols, d):
    model.fit(d["train"][cols], d["train"]["label"])
    p_val = model.predict_proba(d["val"][cols])[:, 1]
    thr, _ = best_threshold(d["val"]["label"].to_numpy(), p_val)
    p_test = model.predict_proba(d["test"][cols])[:, 1]
    return evaluate(d["test"]["label"].to_numpy(), p_test, thr)


def main():
    df = pd.read_csv(ROOT / "data" / "processed" / "TwiBot-22_features.csv")
    d = {s: df[df["split"] == s] for s in ("train", "val", "test")}

    rows = []
    for g, cols in GROUPS.items():
        r = run(lr(cols), cols, d)
        rows.append({"group": g, "n_features": len(cols), "model": "Logistic Regression", "seed": 0, **r})
        print(f"{g:16s} LR  F1={r['f1']:.3f} AUC={r['roc_auc']:.3f}")
        for seed in (0, 1, 2):
            r = run(rf(seed), cols, d)
            rows.append({"group": g, "n_features": len(cols), "model": "Random Forest", "seed": seed, **r})
            print(f"{g:16s} RF  seed={seed} F1={r['f1']:.3f} AUC={r['roc_auc']:.3f}")

    raw = pd.DataFrame(rows)
    summary = (raw.groupby(["model", "group"], sort=False)
               .agg(n_features=("n_features", "first"),
                    f1_mean=("f1", "mean"), f1_std=("f1", "std"),
                    auc_mean=("roc_auc", "mean"), auc_std=("roc_auc", "std"),
                    precision=("precision", "mean"), recall=("recall", "mean"))
               .round(4).reset_index())
    summary.to_csv(ROOT / "results" / "feature_groups_twibot22.csv", index=False)
    print("\n" + summary.to_string(index=False))

    fig, axes = plt.subplots(1, 2, figsize=(11, 4))
    for ax, metric in zip(axes, ["f1", "auc"]):
        for i, m in enumerate(["Logistic Regression", "Random Forest"]):
            s = summary[summary["model"] == m]
            x = np.arange(len(s)) + (i - 0.5) * 0.38
            ax.bar(x, s[f"{metric}_mean"], 0.38, yerr=s[f"{metric}_std"].fillna(0), label=m, capsize=3)
        ax.set_xticks(np.arange(len(GROUPS)), GROUPS.keys(), rotation=15)
        ax.set_ylim(0.4 if metric == "f1" else 0.6, None)
        ax.set_title(f"Test {metric.upper()} by feature group (TwiBot-22)")
        ax.legend()
    fig.tight_layout()
    fig.savefig(ROOT / "results" / "figures" / "feature_groups_twibot22.png", dpi=150)


if __name__ == "__main__":
    main()
