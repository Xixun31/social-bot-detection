"""Step 5 - cross-era generalization: do detectors trained on older data still work in 2022?

Every model is tested on the SAME set: the TwiBot-22 official test split, minus any
account that also appears in one of the training datasets (avoids leakage).

Training sources (year of collection):
    TwiBot-22        2022  in-era upper bound (700k train accounts)
    TwiBot-22 (small) 2022  same, subsampled to the size of TwiBot-20 -> separates
                            "older data" from "less data"
    TwiBot-20        2020
    Cresci-2017      2017
    Cresci-2015      2015

Protocol (no target labels are used for training or tuning):
  * features: the 20 Step-2 features minus has_pinned_tweet and protected, which are
    always 0 in the older datasets (collection artifact, not bot behaviour)
  * threshold chosen on the SOURCE validation split
  * we also report "in-source" val AUC (how good the model looks on its own data) and
    F1 at the best possible target threshold (shows how much is lost to calibration)

Usage: python src/cross_era.py
Writes results/cross_era.csv, results/cross_era_importance.csv, results/figures/cross_era_*.png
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
from sklearn.metrics import roc_auc_score
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import FunctionTransformer, StandardScaler

from build_features import ALL_FEATURES
from train_baselines import best_threshold, evaluate, log_transform

ROOT = Path(__file__).resolve().parents[1]
PROC = ROOT / "data" / "processed"
FEATURES = [f for f in ALL_FEATURES if f not in ("has_pinned_tweet", "protected")]
SEEDS = (0, 1, 2)

SOURCES = [  # (name, file, year)
    ("TwiBot-22", "TwiBot-22", 2022),
    ("TwiBot-22 (small)", "TwiBot-22", 2022),
    ("TwiBot-20", "TwiBot-20", 2020),
    ("Cresci-2017", "cresci-2017", 2017),
    ("Cresci-2015", "cresci-2015", 2015),
]


def lr():
    return make_pipeline(FunctionTransformer(log_transform), SimpleImputer(strategy="median"),
                         StandardScaler(),
                         LogisticRegression(C=1.0, class_weight="balanced", max_iter=2000))


def rf(seed):
    return make_pipeline(SimpleImputer(strategy="median"),
                         RandomForestClassifier(n_estimators=200, min_samples_leaf=5,
                                                class_weight="balanced", n_jobs=-1, random_state=seed))


def load_sources():
    tw22 = pd.read_csv(PROC / "TwiBot-22_features.csv")
    data = {}
    for name, file, _ in SOURCES:
        df = tw22 if file == "TwiBot-22" else pd.read_csv(PROC / f"{file}_features.csv")
        data[name] = {"train": df[df["split"] == "train"], "val": df[df["split"] == "val"]}
    # Same number of training accounts as TwiBot-20, keeping TwiBot-22's own bot ratio.
    n = len(data["TwiBot-20"]["train"])
    data["TwiBot-22 (small)"]["train"] = (data["TwiBot-22"]["train"]
                                          .sample(n=n, random_state=0))

    used = set().union(*(set(pd.read_csv(PROC / f"{f}_features.csv", usecols=["id"])["id"])
                         for _, f, _ in SOURCES if f != "TwiBot-22"))
    test = tw22[tw22["split"] == "test"]
    print(f"TwiBot-22 test: removed {test['id'].isin(used).sum()} accounts seen in older datasets")
    return data, test[~test["id"].isin(used)]


def main():
    data, test = load_sources()
    y_test = test["label"].to_numpy()
    rows, importances = [], {}

    for name, _, year in SOURCES:
        tr, va = data[name]["train"], data[name]["val"]
        models = [("Logistic Regression", 0, lr())] + [("Random Forest", s, rf(s)) for s in SEEDS]
        for mname, seed, model in models:
            model.fit(tr[FEATURES], tr["label"])
            p_val = model.predict_proba(va[FEATURES])[:, 1]
            thr, _ = best_threshold(va["label"].to_numpy(), p_val)
            p_test = model.predict_proba(test[FEATURES])[:, 1]
            res = evaluate(y_test, p_test, thr)
            _, f1_oracle = best_threshold(y_test, p_test)
            rows.append({"source": name, "year": year, "n_train": len(tr),
                         "train_bot_ratio": round(tr["label"].mean(), 3),
                         "model": mname, "seed": seed, "threshold": thr,
                         "source_val_auc": roc_auc_score(va["label"], p_val),
                         **{f"test_{k}": v for k, v in res.items()},
                         "test_f1_best_threshold": f1_oracle})
            if mname == "Random Forest":
                importances.setdefault(name, []).append(model.steps[-1][1].feature_importances_)
            print(f"{name:18s} {mname:20s} seed={seed}  val AUC={rows[-1]['source_val_auc']:.3f}"
                  f"  -> 2022 test AUC={res['roc_auc']:.3f} F1={res['f1']:.3f}")

    raw = pd.DataFrame(rows)
    summary = (raw.groupby(["model", "source"], sort=False)
               .agg(year=("year", "first"), n_train=("n_train", "first"),
                    train_bot_ratio=("train_bot_ratio", "first"),
                    source_val_auc=("source_val_auc", "mean"),
                    test_auc=("test_roc_auc", "mean"), test_auc_std=("test_roc_auc", "std"),
                    test_f1=("test_f1", "mean"), test_f1_std=("test_f1", "std"),
                    test_precision=("test_precision", "mean"), test_recall=("test_recall", "mean"),
                    test_f1_best_threshold=("test_f1_best_threshold", "mean"))
               .round(4).reset_index())
    summary.to_csv(ROOT / "results" / "cross_era.csv", index=False)
    print("\n" + summary.to_string(index=False))

    imp = pd.DataFrame({k: np.mean(v, axis=0) for k, v in importances.items()}, index=FEATURES).round(4)
    imp.to_csv(ROOT / "results" / "cross_era_importance.csv")
    print("\nRF feature importance by training source:\n" + imp.to_string())

    # Figure 1: in-source AUC vs 2022 test AUC
    s = summary[summary["model"] == "Random Forest"]
    x = np.arange(len(s))
    fig, ax = plt.subplots(figsize=(8, 4.2))
    ax.bar(x - 0.2, s["source_val_auc"], 0.4, label="AUC on its own validation set")
    ax.bar(x + 0.2, s["test_auc"], 0.4, yerr=s["test_auc_std"], capsize=3, label="AUC on TwiBot-22 test (2022)")
    ax.axhline(0.5, color="grey", ls="--", lw=1)
    ax.text(len(s) - 0.5, 0.51, "random guess", ha="right", color="grey", fontsize=8)
    ax.set_xticks(x, [f"{a}\n({y})" for a, y in zip(s["source"], s["year"])])
    ax.set_ylim(0.3, 1.02)
    ax.set_ylabel("ROC-AUC")
    ax.set_title("Random Forest: trained on older data, tested on 2022 bots")
    ax.legend(loc="lower left")
    fig.tight_layout()
    fig.savefig(ROOT / "results" / "figures" / "cross_era_auc.png", dpi=150)

    # Figure 2: importance heatmap
    top = imp.max(axis=1).sort_values(ascending=False).index[:12]
    fig, ax = plt.subplots(figsize=(7, 5))
    im = ax.imshow(imp.loc[top].to_numpy(), cmap="Blues", aspect="auto")
    ax.set_xticks(range(imp.shape[1]), imp.columns, rotation=20)
    ax.set_yticks(range(len(top)), top)
    for i in range(len(top)):
        for j in range(imp.shape[1]):
            ax.text(j, i, f"{imp.loc[top].iat[i, j]:.2f}", ha="center", va="center", fontsize=7)
    fig.colorbar(im, ax=ax, label="RF importance")
    ax.set_title("Which features each training set relies on")
    fig.tight_layout()
    fig.savefig(ROOT / "results" / "figures" / "cross_era_importance.png", dpi=150)


if __name__ == "__main__":
    main()
