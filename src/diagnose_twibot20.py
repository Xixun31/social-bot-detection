"""Step 5b - why does a model trained on TwiBot-20 score BELOW random on TwiBot-22 test?

Checks:
  1. per-feature AUC in each dataset (does the feature point the same way?)
  2. how 'verified' and follower counts differ between the two human populations
  3. retrain without the suspected shortcut features

Usage: python src/diagnose_twibot20.py   (run after cross_era.py; ~1 min)
Writes results/cross_era_twibot20_diagnosis.csv
"""
from pathlib import Path

import pandas as pd
from sklearn.metrics import roc_auc_score

from cross_era import FEATURES, load_sources, rf

ROOT = Path(__file__).resolve().parents[1]


def main():
    data, test = load_sources()
    tw20 = pd.concat([data["TwiBot-20"]["train"], data["TwiBot-20"]["val"]])
    rows = []

    for name, d in (("TwiBot-20", tw20), ("TwiBot-22 test", test)):
        g = d.groupby("label")
        rows.append({"check": "verified rate (human / bot)", "dataset": name,
                     "value": f"{g.verified.mean()[0]:.3f} / {g.verified.mean()[1]:.3f}"})
        rows.append({"check": "median followers (human / bot)", "dataset": name,
                     "value": f"{g.followers_count.median()[0]:.0f} / {g.followers_count.median()[1]:.0f}"})
        for f in ("followers_count", "tweet_count", "listed_count", "description_len",
                  "account_age_days", "verified"):
            rows.append({"check": f"single-feature AUC: {f}", "dataset": name,
                         "value": round(roc_auc_score(d["label"], d[f].fillna(0)), 3)})

    variants = {
        "all cross-era features": [],
        "without verified": ["verified"],
        "without verified + follower-based": ["verified", "followers_count", "listed_count",
                                              "followers_per_day", "follower_following_ratio",
                                              "listed_per_follower"],
    }
    tr = data["TwiBot-20"]["train"]
    for v, drop in variants.items():
        cols = [c for c in FEATURES if c not in drop]
        m = rf(0).fit(tr[cols], tr["label"])
        auc = roc_auc_score(test["label"], m.predict_proba(test[cols])[:, 1])
        rows.append({"check": f"TwiBot-20 RF -> 2022 test AUC ({v})", "dataset": "TwiBot-22 test",
                     "value": round(auc, 3)})

    out = pd.DataFrame(rows)
    out.to_csv(ROOT / "results" / "cross_era_twibot20_diagnosis.csv", index=False)
    print(out.to_string(index=False))


if __name__ == "__main__":
    main()
