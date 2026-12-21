"""Step 6 - analysis of the best in-era model (Random Forest, all features, TwiBot-22).

1. Permutation importance on the TEST set. Unlike the impurity importance from Step 3,
   it measures how much test AUC drops when one feature is shuffled, so features that
   are redundant with others get low scores (connects to the Step 4 finding).
2. Error analysis: who are the false positives (humans flagged as bots) and the
   false negatives (bots we miss)? Compare their medians with correctly classified
   accounts.

Usage: python src/error_analysis.py   (~2 min)
Writes results/permutation_importance_twibot22.csv, results/error_analysis_twibot22.csv,
       results/figures/permutation_importance_twibot22.png, results/figures/error_analysis_twibot22.png
"""
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from sklearn.inspection import permutation_importance

from build_features import ALL_FEATURES
from train_baselines import best_threshold, evaluate, make_models

ROOT = Path(__file__).resolve().parents[1]
SHOW = ["followers_count", "following_count", "tweet_count", "listed_count",
        "account_age_days", "tweets_per_day", "description_len", "has_url",
        "has_location", "verified"]


def main():
    df = pd.read_csv(ROOT / "data" / "processed" / "TwiBot-22_features.csv")
    tr, va, te = (df[df["split"] == s] for s in ("train", "val", "test"))

    # Same candidates, seed and selection rule as train_baselines.py, so this is the model
    # reported in results/baselines_twibot22.csv.
    best = None
    for cand in make_models()["Random Forest"]:
        cand.fit(tr[ALL_FEATURES], tr["label"])
        t, f1 = best_threshold(va["label"].to_numpy(), cand.predict_proba(va[ALL_FEATURES])[:, 1])
        if best is None or f1 > best[1]:
            best = (cand, f1, t)
    model, _, thr = best
    res = evaluate(te["label"].to_numpy(), model.predict_proba(te[ALL_FEATURES])[:, 1], thr)
    ref = pd.read_csv(ROOT / "results" / "baselines_twibot22.csv", index_col="model").loc["Random Forest"]
    print("min_samples_leaf:", model.steps[-1][1].min_samples_leaf, "threshold:", round(thr, 2), res)
    for k, v in res.items():
        assert abs(v - ref[f"test_{k}"]) < 1e-3, f"{k} does not match baselines_twibot22.csv"

    # 1. permutation importance on a 20k test sample (full test set is slow and gives the same ranking)
    sample = te.sample(n=20000, random_state=0)
    pi = permutation_importance(model, sample[ALL_FEATURES], sample["label"], scoring="roc_auc",
                                n_repeats=5, random_state=0, n_jobs=1)
    perm = (pd.DataFrame({"feature": ALL_FEATURES, "auc_drop_mean": pi.importances_mean,
                          "auc_drop_std": pi.importances_std})
            .sort_values("auc_drop_mean", ascending=False).round(4))
    perm.to_csv(ROOT / "results" / "permutation_importance_twibot22.csv", index=False)
    print("Permutation importance (test AUC drop when shuffled):\n" + perm.to_string(index=False))

    fig, ax = plt.subplots(figsize=(6, 6))
    p = perm.iloc[::-1]
    ax.barh(p["feature"], p["auc_drop_mean"], xerr=p["auc_drop_std"], capsize=2)
    ax.set_xlabel("Drop in test ROC-AUC when the feature is shuffled")
    ax.set_title("Permutation importance (RF, TwiBot-22 test)")
    fig.tight_layout()
    fig.savefig(ROOT / "results" / "figures" / "permutation_importance_twibot22.png", dpi=150)

    # 2. error analysis
    te = te.copy()
    te["p_bot"] = model.predict_proba(te[ALL_FEATURES])[:, 1]
    pred = te["p_bot"] >= thr
    te["outcome"] = np.select(
        [(te["label"] == 1) & pred, (te["label"] == 0) & ~pred, (te["label"] == 0) & pred, (te["label"] == 1) & ~pred],
        ["TP: bot caught", "TN: human passed", "FP: human flagged", "FN: bot missed"], default="")
    order = ["TN: human passed", "FP: human flagged", "TP: bot caught", "FN: bot missed"]
    table = te.groupby("outcome")[SHOW].median().reindex(order)
    table.insert(0, "count", te["outcome"].value_counts().reindex(order))
    table = table.round(2)
    table.to_csv(ROOT / "results" / "error_analysis_twibot22.csv")
    print(f"\nthreshold={thr:.2f}\nMedians per outcome:\n" + table.T.to_string())

    fig, axes = plt.subplots(1, 4, figsize=(14, 3.6))
    for ax, f in zip(axes, ["followers_count", "tweet_count", "account_age_days", "description_len"]):
        vals = [np.log10(te.loc[te["outcome"] == o, f].dropna() + 1) for o in order]
        ax.boxplot(vals, showfliers=False)
        ax.set_xticks(range(1, 5), ["TN", "FP", "TP", "FN"])
        ax.set_title(f"log10({f} + 1)", fontsize=10)
    fig.suptitle("Humans flagged as bots (FP) look like bots; bots we miss (FN) look like humans", fontsize=11)
    fig.tight_layout()
    fig.savefig(ROOT / "results" / "figures" / "error_analysis_twibot22.png", dpi=150)


if __name__ == "__main__":
    main()
