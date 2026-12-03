# Social Bot Detection: Do Bot Detectors Trained on Old Data Still Work?

Term project for **Introduction to Machine Learning (機器學習概論), NTHU, Fall 2026** — Regular Track.
Instructor: Prof. Po-Chih Kuo.

## What we are doing

Social bots are accounts run by software that post spam, amplify content, or inflate follower counts. Checking millions of accounts by hand is impossible, so we build **machine-learning classifiers that decide whether an account is a bot (1) or a human (0)** using only account-level information: follower/following counts, number of tweets, account age, profile fields, and features derived from them.

Our research questions:

1. **Baseline** — How well do classical models (Logistic Regression, Decision Tree, Random Forest) detect bots on a recent benchmark (TwiBot-22)?
2. **Feature groups** — Do behaviour-derived features (e.g. tweets per day, follower/following ratio) improve over raw profile counts alone?
3. **Cross-era generalization (main contribution)** — Bots change over time. If a model is trained on *older* data and tested on TwiBot-22 (2022), how much does performance drop as the time gap grows, and which features stop being useful?

   | Train on | Test on | Time gap |
   |---|---|---|
   | TwiBot-22 train | TwiBot-22 test | 0 years (upper bound) |
   | TwiBot-22 train, subsampled to TwiBot-20 size | TwiBot-22 test | 0 years (controls for training-set size) |
   | TwiBot-20 | TwiBot-22 test | ~2 years |
   | Cresci-2017 | TwiBot-22 test | ~5 years |
   | Cresci-2015 | TwiBot-22 test | ~7 years |

   Accounts that appear in both training and test datasets are removed from the test set to avoid leakage.

### Changes since the proposal
The proposal planned to use Cresci-2017. Following TA feedback that this data is outdated, we moved our main experiments to **TwiBot-22** (NeurIPS 2022 benchmark, ~1M users) and **MGTAB** (2022), and now use the older Cresci data to study how detectors age (question 3).

## Datasets

| Dataset | Year | Labelled users | Role |
|---|---|---|---|
| TwiBot-22 | 2022 | ~1,000,000 | main benchmark (official train/valid/test split) |
| TwiBot-20 | 2020 | ~230,000 | "2 years older" training data (same schema as TwiBot-22) |
| MGTAB | 2022 | 10,199 | second recent dataset |
| Cresci-2017 | 2017 | 14,368 | "old" data for the cross-era experiment (raw Bot Repository CSV) |
| Cresci-2015 | 2015 | 5,301 | "old" data for the cross-era experiment (raw Bot Repository CSV) |

Raw data is not in this repo — see [`data/README.md`](data/README.md) for download instructions.

## Method

1. **EDA** — label balance, split sizes, distributions of profile counts.
2. **Feature engineering** — align a common set of account features across datasets; log-transform heavy-tailed counts; derive account age, tweets/day, follower/following ratio, profile-completeness flags.
3. **Models** — Logistic Regression, Decision Tree, Random Forest (scikit-learn).
4. **Evaluation** — F1-score (main metric, because classes are imbalanced), ROC-AUC, confusion matrix.
5. **Analysis** — feature importance and inspection of misclassified humans (we detect *automated behaviour*, not make claims about real individuals).

## Repository structure

```
├── data/          dataset instructions (raw data git-ignored)
├── notebooks/     numbered notebooks, run in order (01_eda_..., 02_features_..., ...)
├── src/           reusable code (feature extraction, training, evaluation)
├── results/       metric tables and figures
├── docs/proposal/ proposal slides, scripts and subtitles
└── requirements.txt
```

## How to reproduce

```bash
git clone <this repo>
cd <repo>
python3 -m venv .venv
source .venv/bin/activate
pip install -r requirements.txt
# download datasets into data/raw/ (see data/README.md)
python src/build_features.py TwiBot-22   # -> data/processed/TwiBot-22_features.csv
python src/extract_twibot20_users.py      # TwiBot-20 only: pulls users out of the 5.8 GB node.json
python src/build_features.py TwiBot-20
python src/train_baselines.py             # Step 3 baselines, ~3 min on a laptop
python src/feature_groups.py              # Step 4 feature-group comparison, ~9 min
python src/build_features_cresci.py cresci-2015
python src/build_features_cresci.py cresci-2017
python src/cross_era.py                   # Step 5 cross-era experiment, ~11 min
python src/diagnose_twibot20.py           # Step 5b why TwiBot-20 transfers so badly
python src/error_analysis.py              # Step 6 permutation importance + error analysis, ~2 min
jupyter notebook   # run notebooks/ in numerical order
```

Everything runs on a laptop CPU; no GPU is required.

## Status

- [x] Proposal (2026-11-03)
- [x] Datasets obtained
- [ ] EDA
- [x] Feature extraction (`src/build_features.py`) for TwiBot-22 and TwiBot-20
- [x] Baselines on TwiBot-22 (`src/train_baselines.py`, results in `results/`)
- [x] Feature-group comparison (`src/feature_groups.py`)
- [x] Cross-era experiment (`src/cross_era.py`, `src/diagnose_twibot20.py`)
- [x] Analysis (`src/error_analysis.py`)
- [ ] Final presentation, report

## Team

| Member | Contribution |
|---|---|
| Shang Xun Lin | (to be filled) |
| | |

## References

- Feng et al., *TwiBot-22: Towards Graph-Based Twitter Bot Detection*, NeurIPS 2022 Datasets and Benchmarks.
- Shi et al., *MGTAB: A Multi-Relational Graph-Based Twitter Account Detection Benchmark*, 2023.
- Cresci et al., *Fame for sale: Efficient detection of fake Twitter followers*, Decision Support Systems, 2015.
- Cresci et al., *The paradigm-shift of social spambots*, WWW Companion 2017.
