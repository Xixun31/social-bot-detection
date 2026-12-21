# Data

Raw datasets are **not** included in this repository (their licenses and the Twitter Developer Policy do not allow redistribution). Download them yourself and place them as shown below.

```
data/raw/
├── TwiBot-22/        user.json, label.csv, split.csv, readme.md
├── TwiBot-20/        node.json, label.csv, split.csv   (from TwiBot-20-Format22.zip; run src/extract_twibot20_users.py to create user.json)
├── MGTAB/            features.pt, labels_bot.pt, ...   (downloaded, not used in the experiments)
├── Cresci-15/        num_properties_tensor.pt, label.pt, ...   (MGTAB version, not used: features are anonymous z-scores)
├── cresci-2015/      E13/ TFP/ FSF/ INT/ TWT/ — each with users.csv
└── cresci-2017/      genuine_accounts/ fake_followers/ social_spambots_1..3/ traditional_spambots_1..4/ — each with users.csv
```

| Dataset | Year | How to get it |
|---|---|---|
| TwiBot-22 | 2022 | Apply for access as described in the [TwiBot-22 repo](https://github.com/LuoUndergradXJTU/TwiBot-22) (email the authors from an institutional address). Only `user.json`, `label.csv`, `split.csv`, `readme.md` are needed — tweets and `edge.csv` are not used. |
| TwiBot-20 | 2020 | Apply via the [TwiBot-20 repo](https://github.com/BunsenFeng/TwiBot-20); download `TwiBot-20-Format22.zip` (same schema as TwiBot-22). |
| MGTAB | 2022 | Google Drive link in the [MGTAB repo](https://github.com/GraphDetec/MGTAB) ("Datasets download"). |
| Cresci-2015, Cresci-2017 | 2015, 2017 | Raw CSVs from the [Bot Repository](https://botometer.osome.iu.edu/bot-repository/datasets.html) (`cresci-2015.csv.tar.gz`, `cresci-2017.csv.zip`). Only each sub-dataset's `users.csv` is needed. |

`data/processed/` is created by our notebooks and is also git-ignored.
