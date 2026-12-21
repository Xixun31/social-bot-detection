"""Redraw the three slide figures (count distributions, permutation importance,
importance heatmap) in the style of the final presentation."""
from pathlib import Path
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from matplotlib.colors import LinearSegmentedColormap
from matplotlib.patches import Patch, Rectangle

ROOT = Path(__file__).resolve().parents[1]
OUT = ROOT / "results" / "figures" / "slides"
OUT.mkdir(parents=True, exist_ok=True)
NAVY, MUTED, BLUE, ORANGE, GREY, RULE = "#16213A", "#5B6475", "#2E6AAE", "#E07B39", "#8A93A5", "#D8D2C4"
plt.rcParams.update({
    "font.family": "Arial", "font.size": 12, "text.color": NAVY, "axes.labelcolor": MUTED,
    "axes.edgecolor": RULE, "xtick.color": MUTED, "ytick.color": NAVY,
    "axes.spines.top": False, "axes.spines.right": False,
})
NAMES = {
    "has_description": "Has a bio", "followers_count": "Followers", "description_len": "Bio length",
    "following_count": "Following", "tweet_count": "Tweets", "follower_following_ratio": "Follower ratio",
    "tweets_per_day": "Tweets per day", "followers_per_day": "Followers per day", "name_len": "Name length",
    "protected": "Protected", "account_age_days": "Account age", "default_profile_image": "Default photo",
    "verified": "Blue check", "listed_count": "Lists", "listed_per_follower": "Lists per follower",
}
PROFILE = {"has_description", "description_len", "has_url", "has_location", "has_pinned_tweet",
           "default_profile_image", "name_len", "username_len", "username_digits"}


def save(fig, name):
    fig.savefig(OUT / name, dpi=250, transparent=True)
    plt.close(fig)


def distributions():
    cols = ["followers_count", "following_count", "tweet_count", "listed_count"]
    df = pd.read_csv(ROOT / "data/processed/TwiBot-22_features.csv", usecols=cols + ["label"])
    fig, axes = plt.subplots(1, 4, figsize=(11.55, 3.15))
    for ax, col in zip(axes, cols):
        x = np.log10(1 + df[col])
        bins = np.linspace(0, x.max(), 50)
        lines = []
        for lab, color, name in [(0, BLUE, "Human"), (1, ORANGE, "Bot")]:
            v = x[df["label"] == lab]
            ax.hist(v, bins=bins, density=True, histtype="stepfilled", color=color, alpha=.22)
            ax.hist(v, bins=bins, density=True, histtype="step", color=color, lw=1.8)
            med = df.loc[df["label"] == lab, col].median()
            ax.axvline(np.log10(1 + med), ymax=.75, color=color, ls="--", lw=1.3)
            lines.append((name, color, med))
            print(col, name, med)
        ax.set_title(NAMES[col], loc="left", fontsize=15, fontweight="bold", pad=8)
        for k, (name, color, med) in enumerate(lines):
            ax.text(.99, .97 - k * .11, f"{name} median {med:,.0f}", transform=ax.transAxes,
                    ha="right", va="top", fontsize=11, fontweight="bold",
                    color=BLUE if name == "Human" else "#B84E0E")
        ax.set_ylim(0, ax.get_ylim()[1] * 1.32)
        ax.set_yticks([])
        ax.spines["left"].set_visible(False)
        ax.set_xlim(0, 7)
        ax.set_xticks([0, 2, 4, 6], ["0", "100", "10K", "1M"])
    fig.supxlabel("Count per account (log scale). Height = share of accounts in each class. Dashed line = median.",
                  fontsize=11, color=MUTED, y=.02)
    fig.subplots_adjust(left=.005, right=.995, top=.88, bottom=.2, wspace=.1)
    save(fig, "distributions.png")


def permutation():
    d = pd.read_csv(ROOT / "results/permutation_importance_twibot22.csv")
    top, rest = d.iloc[:12], d.iloc[12:]
    print("largest drop among the rest:", rest["auc_drop_mean"].max())
    fig, ax = plt.subplots(figsize=(5.36, 5.35))
    y = np.arange(len(top))
    ax.barh(y, top["auc_drop_mean"], xerr=top["auc_drop_std"], height=.68,
            color=[ORANGE if f in PROFILE else GREY for f in top["feature"]],
            error_kw={"ecolor": NAVY, "lw": 1, "capsize": 2})
    for i, (m, s) in enumerate(zip(top["auc_drop_mean"], top["auc_drop_std"])):
        ax.text(m + s + .001, i, f"{m:.3f}", va="center", fontsize=12, fontweight="bold")
    ax.set_yticks(y, [NAMES[f] for f in top["feature"]], fontsize=13)
    ax.invert_yaxis()
    ax.set_xlim(0, .062)
    ax.set_xticks([])
    ax.spines["bottom"].set_visible(False)
    ax.tick_params(length=0)
    ax.legend(handles=[Patch(color=ORANGE, label="Profile"), Patch(color=GREY, label="Basic or derived")],
              loc="lower right", frameon=False, fontsize=12)
    fig.text(.0, .985, "What the 2022 model needs", fontsize=16, fontweight="bold", va="top")
    fig.text(.0, .925, "AUC lost when one feature is shuffled (Random Forest)", fontsize=12, color=MUTED, va="top")
    fig.text(.0, .01, "Top 12 of 20. Each of the other 8 costs less than 0.001.", fontsize=11, color=MUTED)
    fig.subplots_adjust(left=.32, right=.99, top=.87, bottom=.055)
    save(fig, "permutation_importance.png")


def heatmap():
    imp = pd.read_csv(ROOT / "results/cross_era_importance.csv", index_col=0)
    top = imp.max(axis=1).sort_values(ascending=False).index[:12]
    m = imp.loc[top].to_numpy()
    fig, ax = plt.subplots(figsize=(5.92, 5.35))
    ax.imshow(m, cmap=LinearSegmentedColormap.from_list("b", ["#FBFBF8", "#8FB3D9", BLUE, "#1B4475"]),
              aspect="auto", vmin=0, vmax=.35)
    for i in range(m.shape[0]):
        for j in range(m.shape[1]):
            ax.text(j, i, f"{m[i, j]:.2f}", ha="center", va="center", fontsize=12,
                    fontweight="bold" if m[i, j] >= .15 else "normal",
                    color="white" if m[i, j] >= .19 else NAVY)
    ax.set_xticks(np.arange(-.5, 5), minor=True)
    ax.set_yticks(np.arange(-.5, 12), minor=True)
    ax.grid(which="minor", color="#F4F1EA", lw=2)
    ax.tick_params(which="both", length=0)
    r = list(top).index("verified")
    c = list(imp.columns).index("TwiBot-20")
    ax.add_patch(Rectangle((c - .5, r - .5), 1, 1, fill=False, ec=ORANGE, lw=3, zorder=5))
    ax.xaxis.tick_top()
    ax.set_xticks(range(5), ["TwiBot\n2022", "2022\nsmall", "TwiBot\n2020", "Cresci\n2017", "Cresci\n2015"],
                  fontsize=12, fontweight="bold", color=NAVY)
    ax.set_yticks(range(12), [NAMES[f] for f in top], fontsize=13)
    for s in ax.spines.values():
        s.set_visible(False)
    fig.text(.0, .985, "What each training set relies on", fontsize=16, fontweight="bold", va="top")
    fig.text(.0, .925, "Random Forest importance, by training data", fontsize=12, color=MUTED, va="top")
    fig.text(.0, .01, "Orange box: the 2020 model leans on the blue check.", fontsize=11, color=MUTED)
    fig.subplots_adjust(left=.3, right=.995, top=.78, bottom=.055)
    save(fig, "importance_heatmap.png")


if __name__ == "__main__":
    distributions()
    permutation()
    heatmap()
