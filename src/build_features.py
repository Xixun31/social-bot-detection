"""Build an account-level feature table from a TwiBot "Format22" dataset.

Works for TwiBot-22 and TwiBot-20-Format22 (same schema: user.json, label.csv, split.csv).

Usage:
    python src/build_features.py TwiBot-22
    python src/build_features.py TwiBot-20

Reads  data/raw/<name>/{user.json,label.csv,split.csv}
Writes data/processed/<name>_features.csv
"""
import json
import re
import sys
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]

# Feature groups used in the experiments (see README, research question 2).
BASIC_FEATURES = [
    "followers_count", "following_count", "tweet_count", "listed_count",
    "verified", "protected",
]
DERIVED_FEATURES = [
    "account_age_days", "tweets_per_day", "followers_per_day",
    "follower_following_ratio", "listed_per_follower",
]
PROFILE_FEATURES = [
    "has_description", "description_len", "has_url", "has_location",
    "has_pinned_tweet", "default_profile_image",
    "name_len", "username_len", "username_digits",
]
ALL_FEATURES = BASIC_FEATURES + DERIVED_FEATURES + PROFILE_FEATURES


def load_raw(name: str) -> pd.DataFrame:
    raw = ROOT / "data" / "raw" / name
    with open(raw / "user.json") as f:
        users = pd.json_normalize(json.load(f))
    label = pd.read_csv(raw / "label.csv")
    split = pd.read_csv(raw / "split.csv")
    # Inner join keeps labelled users only (TwiBot-20 also has ~218k unlabelled "support" users).
    df = users.merge(label, on="id").merge(split, on="id")
    return df


def _text(s: pd.Series) -> pd.Series:
    # TwiBot-20 pads every string with a trailing space and writes missing values as "None".
    t = s.astype(object).fillna("").astype(str).str.strip()
    return t.mask(t == "None", "")


def _flag(s: pd.Series) -> pd.Series:
    # TwiBot-22 stores booleans as bool, TwiBot-20 as "True " / "False ", Cresci as "1" / empty.
    return _text(s).str.lower().isin(["true", "1"]).astype(int)


def build_features(df: pd.DataFrame) -> pd.DataFrame:
    out = pd.DataFrame({"id": df["id"]})

    # --- basic counts / flags (directly from the Twitter API profile) ---
    for c in ["followers_count", "following_count", "tweet_count", "listed_count"]:
        out[c] = df[f"public_metrics.{c}"].astype(float)
    out["verified"] = _flag(df["verified"])
    out["protected"] = _flag(df["protected"])

    # --- derived behaviour features ---
    # TwiBot-22: "2020-01-16 02:02:55+00:00"; TwiBot-20: "Tue Nov 18 10:27:25 +0000 2008"
    created = pd.to_datetime(_text(df["created_at"]), utc=True, errors="coerce", format="mixed")
    created = created.where(created.dt.year >= 2006)  # Twitter launched 2006; 1970 = bad value
    # Reference time = newest account in the dataset ~ when the data was collected.
    # Using "today" would make every account look years older than it was at labelling time.
    ref = created.max()
    age = (ref - created).dt.total_seconds() / 86400 + 1  # +1 day avoids divide-by-zero
    out["account_age_days"] = age
    out["tweets_per_day"] = out["tweet_count"] / age
    out["followers_per_day"] = out["followers_count"] / age
    out["follower_following_ratio"] = out["followers_count"] / (out["following_count"] + 1)
    out["listed_per_follower"] = out["listed_count"] / (out["followers_count"] + 1)

    # --- profile completeness ---
    desc = _text(df["description"])
    out["has_description"] = (desc != "").astype(int)
    out["description_len"] = desc.str.len()
    out["has_url"] = (_text(df["url"]) != "").astype(int)
    out["has_location"] = (_text(df["location"]) != "").astype(int)
    out["has_pinned_tweet"] = (_text(df["pinned_tweet_id"]) != "").astype(int)
    out["default_profile_image"] = _text(df["profile_image_url"]).str.contains("default_profile").astype(int)
    out["name_len"] = _text(df["name"]).str.len()
    username = _text(df["username"])
    out["username_len"] = username.str.len()
    out["username_digits"] = username.str.count(r"\d")

    # --- target and split ---
    out["label"] = (df["label"] == "bot").astype(int)  # bot = 1, human = 0
    out["split"] = df["split"].replace({"valid": "val"})
    return out


def main(name: str) -> None:
    df = load_raw(name)
    feats = build_features(df)
    dest = ROOT / "data" / "processed"
    dest.mkdir(parents=True, exist_ok=True)
    path = dest / f"{name}_features.csv"
    feats.to_csv(path, index=False)

    print(f"{name}: {len(feats):,} users, {len(ALL_FEATURES)} features -> {path.relative_to(ROOT)}")
    print("bot ratio by split:")
    print(feats.groupby("split")["label"].agg(["count", "mean"]).round(3).to_string())
    n_bad = feats["account_age_days"].isna().sum()
    print(f"accounts with invalid created_at (age = NaN): {n_bad}")


if __name__ == "__main__":
    main(sys.argv[1] if len(sys.argv) > 1 else "TwiBot-22")
