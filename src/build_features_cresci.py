"""Build the same 20 features for the raw Cresci-2015 / Cresci-2017 CSVs
(Bot Repository versions), so they can be used as "old" training data in Step 5.

Cresci stores one users.csv per sub-dataset. We rename its columns to the TwiBot
"Format22" schema and reuse build_features() unchanged.

Usage:
    python src/build_features_cresci.py cresci-2015
    python src/build_features_cresci.py cresci-2017
Writes data/processed/<name>_features.csv  (split = train 80% / val 20%, stratified)
"""
import sys
from pathlib import Path

import pandas as pd
from sklearn.model_selection import train_test_split

from build_features import ALL_FEATURES, build_features

ROOT = Path(__file__).resolve().parents[1]

GROUPS = {
    # sub-folder: label   (see the READ.ME of each dataset)
    "cresci-2015": {"E13": "human", "TFP": "human",
                    "FSF": "bot", "INT": "bot", "TWT": "bot"},
    "cresci-2017": {"genuine_accounts": "human",
                    "fake_followers": "bot",
                    "social_spambots_1": "bot", "social_spambots_2": "bot", "social_spambots_3": "bot",
                    "traditional_spambots_1": "bot", "traditional_spambots_2": "bot",
                    "traditional_spambots_3": "bot", "traditional_spambots_4": "bot"},
}

RENAME = {
    "followers_count": "public_metrics.followers_count",
    "friends_count": "public_metrics.following_count",
    "statuses_count": "public_metrics.tweet_count",
    "listed_count": "public_metrics.listed_count",
    "screen_name": "username",
}


def load(name: str) -> pd.DataFrame:
    frames = []
    for sub, label in GROUPS[name].items():
        d = pd.read_csv(ROOT / "data" / "raw" / name / sub / "users.csv", dtype=str)
        d["label"], d["source"] = label, sub
        frames.append(d)
    df = pd.concat(frames, ignore_index=True).rename(columns=RENAME)
    df["id"] = "u" + df["id"].str.strip()  # same id format as TwiBot
    df = df.drop_duplicates("id")
    for c in RENAME.values():
        if c.startswith("public_metrics"):
            df[c] = pd.to_numeric(df[c], errors="coerce").fillna(0)
    # traditional_spambots_1 stores created_at as Java epoch milliseconds, e.g. "1183552203000L"
    ms = df["created_at"].str.fullmatch(r"\d+L?", na=False)
    df.loc[ms, "created_at"] = pd.to_datetime(
        df.loc[ms, "created_at"].str.rstrip("L").astype("int64"), unit="ms", utc=True
    ).dt.strftime("%a %b %d %H:%M:%S +0000 %Y")
    df["pinned_tweet_id"] = None  # field did not exist before 2017 -> always 0, dropped in Step 5
    df["split"] = ""
    return df


def main(name: str) -> None:
    df = load(name)
    tr, va = train_test_split(df.index, test_size=0.2, stratify=df["label"], random_state=42)
    df.loc[tr, "split"], df.loc[va, "split"] = "train", "val"
    feats = build_features(df)
    feats["source"] = df["source"].to_numpy()
    path = ROOT / "data" / "processed" / f"{name}_features.csv"
    feats.to_csv(path, index=False)
    print(f"{name}: {len(feats):,} users, {len(ALL_FEATURES)} features -> {path.relative_to(ROOT)}")
    print(feats.groupby("source")["label"].agg(["count", "mean"]).to_string())
    print(f"invalid created_at: {feats['account_age_days'].isna().sum()}")


if __name__ == "__main__":
    main(sys.argv[1])
