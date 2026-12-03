# Final report — outline and key facts

> 這是**大綱和素材**，不是報告本文。課程規定報告文字要自己寫：每一節照「要寫什麼」用自己的話寫成段落，數字和圖直接引用下面的。
> 格式要求 eeclass 還沒公布（TBA），公布後再調整頁數與模板。建議用英文寫（跟簡報一致）。

建議篇幅：6–8 頁（不含參考文獻）。每節後面的 ✅ 是寫完自己檢查的問題。

---

## 0. Title / Authors / Abstract（約 150 字）

要寫什麼：一句問題、一句方法、兩到三句主要結果、一句結論。

素材：
- 問題：social bot detection from account-level features；舊資料訓練的模型對新 bot 還有沒有用
- 方法：20 features、LR / DT / RF、TwiBot-22 官方切分、4 個資料集（2015–2022）
- 結果：in-era RF F1 0.553 / AUC 0.757；舊資料在自己 val 上 AUC 0.85–0.998，到 2022 只剩 0.46–0.65；TwiBot-20 因 verified 捷徑低於隨機
- 結論：dataset sampling shift > time gap

✅ 只讀摘要的人，知道你們最重要的發現嗎？

---

## 1. Introduction（約 0.75 頁）

要寫什麼（四段）：
1. 背景：什麼是 social bot、為什麼要偵測（spam、輿論操縱、灌粉）
2. 缺口：很多研究在單一資料集上報很高準確率，但部署時面對的是不同時期、不同收集方式的帳號
3. 我們的研究問題（RQ1–RQ3，和 README 一樣）
4. 貢獻條列（3 點，對應三個發現）

✅ 讀者能一句話說出 RQ3 嗎？

---

## 2. Related Work（約 0.5 頁，要引用）

要寫什麼：三類工作，每類 2–3 句，最後一句說你們跟它們的差別。
- Feature-based detection（Cresci 2015 fake followers；Botometer 類工作）
- Benchmarks：Cresci-2017（paradigm shift of social spambots）、TwiBot-20、TwiBot-22、MGTAB
- Generalization / dataset shift：Cresci 2017 本身就指出新型 spambot 騙過舊方法；TwiBot-22 論文也討論過跨資料集泛化 → **自己去讀原文確認後再寫，不要憑印象**

差別：我們用同一套特徵和評估流程，系統性比較 4 個時間點，並找出失敗原因（verified 捷徑）。

✅ 每個引用都真的讀過摘要了嗎？

---

## 3. Data（約 1 頁）

要寫什麼：資料集表格 + 前處理 + 「跟 proposal 相比的改變」。

| Dataset | Collected | Labelled | Bot share | Split used |
|---|---|---|---|---|
| TwiBot-22 | 2022 | 1,000,000 | 14.0% | official: train 700k (7.8% bot) / val 200k (28.0%) / test 100k (29.4%) |
| TwiBot-20 | 2020 | 11,826 | 55.7% | official train / val（test 不用） |
| Cresci-2017 | 2017 | 14,368 | 75.8% | 80/20 stratified, seed 42 |
| Cresci-2015 | 2015 | 5,301 | 63.2% | 80/20 stratified, seed 42 |

前處理重點（各寫一兩句）：
- TwiBot-20 的 node.json 5.8 GB → streaming 抽出 user（`src/extract_twibot20_users.py`）
- 欄位格式不一致：TwiBot-20 字串尾端空白、布林值是字串；Cresci-2017 有 1,000 筆建立時間是 Java epoch ms
- 2 筆 TwiBot-22 帳號建立時間是 1970（錯誤值）→ 設為缺失，中位數補值
- 帳號年齡以「資料集中最新帳號的建立時間」為基準，而不是今天
- MGTAB 版 Cresci-15 是匿名 z-score，無法對齊 → 改用 Bot Repository 原始 CSV
- **Changes since proposal**：Cresci-2017 → TwiBot-22 為主（助教回饋：資料太舊），舊資料改當跨年代實驗的訓練來源

✅ 別人照這節能不能重做出一樣的資料？

---

## 4. Method（約 1 頁）

### 4.1 Features（20 個，三組）
| Group | Features |
|---|---|
| Basic (6) | followers, following, tweet, listed count; verified; protected |
| Derived (5) | account_age_days, tweets_per_day, followers_per_day, follower_following_ratio, listed_per_follower |
| Profile (9) | has_description, description_len, has_url, has_location, has_pinned_tweet, default_profile_image, name_len, username_len, username_digits |

### 4.2 Models
- LR：log1p（10 個右偏欄位）→ median impute → standardize；C ∈ {0.01, 0.1, 1}
- DT：max_depth ∈ {5, 10, 15, 20}，min_samples_leaf 50
- RF：200 trees，min_samples_leaf ∈ {5, 20}
- 全部 `class_weight="balanced"`

### 4.3 Evaluation protocol（這節是 Implementation 分數的重點，寫清楚**為什麼**）
- 主指標 F1，另報 ROC-AUC、precision、recall；說明 accuracy 為何不適用（全猜 human = 70.6%）
- 超參數與決策門檻只在 validation 上選（門檻 0.05–0.95 掃描，取 F1 最大）
- 跨年代：門檻用**來源資料集**的 val 選，不看 2022 標籤；拿掉 has_pinned_tweet、protected（舊資料沒收集，永遠為 0）
- 從 TwiBot-22 test 移除出現在任一舊資料集的 120 個帳號（leakage）
- 對照組 TwiBot-22 (small)：取 8,278 筆（= TwiBot-20 train 大小），分離「資料舊」與「資料少」
- RF 用 3 個 seed，報平均 ± 標準差

✅ 每個設計決定都有寫「為什麼」嗎？

---

## 5. Results（約 2 頁，每小節一張圖或表 + 2–3 句解讀）

### 5.1 In-era baselines（`results/baselines_twibot22.csv`，圖 `baselines_twibot22_confusion.png`）
| Model | Acc | Prec | Rec | F1 | AUC |
|---|---|---|---|---|---|
| Majority | 0.706 | 0 | 0 | 0 | 0.500 |
| LR | 0.607 | 0.412 | 0.777 | 0.538 | 0.737 |
| DT | 0.625 | 0.424 | 0.765 | 0.546 | 0.750 |
| RF | 0.650 | 0.443 | 0.736 | 0.553 | 0.757 |

解讀方向：模型差距 ≤ 0.015 → 瓶頸在特徵；recall 高 precision 低的原因（class weight + F1 門檻）；跟 TwiBot-22 論文的 feature-based baseline 比較（**自己查論文表格**）。

### 5.2 Feature groups（`results/feature_groups_twibot22.csv`，圖 `feature_groups_twibot22.png`）
| Group | LR F1 / AUC | RF F1 / AUC |
|---|---|---|
| Basic | 0.534 / 0.711 | 0.531 / 0.706 |
| +Derived | 0.533 / 0.713 | 0.534 / 0.713 |
| +Profile | 0.537 / 0.737 | 0.548 / 0.755 |
| All | 0.538 / 0.737 | 0.550 / 0.757 |

Permutation importance（`permutation_importance_twibot22.png`）：has_description 0.052、followers 0.031、description_len 0.018；verified、listed ≈ 0。

解讀方向：proposal 的假設（行為特徵有幫助）不成立；impurity importance vs permutation importance 的差別；RF 只在加 Profile 後明顯贏 LR（交互作用）。

### 5.3 Cross-era（`results/cross_era.csv`，圖 `cross_era_auc.png`、`cross_era_importance.png`）
| Train on | Year | n_train | Own-val AUC | 2022 test AUC | 2022 F1 |
|---|---|---|---|---|---|
| TwiBot-22 | 2022 | 700,000 | 0.717 | 0.755 | 0.550 |
| TwiBot-22 (small) | 2022 | 8,278 | 0.696 | 0.738 | 0.536 |
| TwiBot-20 | 2020 | 8,278 | 0.847 | 0.459 | 0.450 |
| Cresci-2017 | 2017 | 11,494 | 0.994 | 0.619 | 0.464 |
| Cresci-2015 | 2015 | 4,240 | 0.998 | 0.653 | 0.361 |
（RF，3 seeds 平均）

解讀方向：own-val 高不代表會泛化；不是單調隨時間下降；small 對照組說明不是資料量。

### 5.4 Why TwiBot-20 fails（`results/cross_era_twibot20_diagnosis.csv`）
- verified：TwiBot-20 human 56.2% / bot 0%；2022 test 兩者都是 0%
- 追蹤者中位數（human / bot）：TwiBot-20 26,667 / 719；2022 test 414 / 63
- RF 對 verified 的 importance：TwiBot-20 0.289（最高），TwiBot-22 0.019
- 拿掉 verified：AUC 0.46 → 0.53；再拿掉追蹤者相關特徵：0.55

### 5.5 Error analysis（`results/error_analysis_twibot22.csv`，圖 `error_analysis_twibot22.png`）
| | TN | FP | TP | FN |
|---|---|---|---|---|
| count | 39,639 | 30,917 | 22,751 | 6,693 |
| followers | 1,434 | 67 | 30 | 850 |
| tweets | 2,183 | 137 | 61 | 1,059 |
| bio length | 125 | 33 | 0 | 122 |

✅ 每張圖都有在文中被引用並解讀嗎？

---

## 6. Discussion（約 0.75 頁）

要寫什麼：
- 為什麼 sampling shift 比 time gap 重要（TwiBot-20 human = 名人；Cresci 的 bot 與 human 差異極端，在自己資料上幾乎完美）
- 倫理：FP 大多是不常用的普通人 → 模型輸出不能當成對個人的指控（呼應 proposal）
- Limitations：只用帳號特徵；TwiBot 標籤本身有雜訊（重疊帳號在兩個資料集只有 77.7% 標籤一致）；Twitter API 關閉後無法收集更新資料；只用傳統模型
- Future work：推文文字模型、追蹤關係圖（GNN）、domain adaptation、移除捷徑特徵的訓練方法

---

## 7. Conclusion（約 0.25 頁）

三點結論（和簡報最後一頁一致），每點一句。

---

## Contributions（必寫）
每位組員一行：做了哪些步驟、寫了哪些檔案（可以對照 GitHub commit 紀錄）。

## Code
repo 連結：https://github.com/Xixun31/social-bot-detection （交之前改成 public）

## References（至少這些，格式統一）
- Feng et al., TwiBot-22: Towards Graph-Based Twitter Bot Detection, NeurIPS 2022 Datasets and Benchmarks.
- Feng et al., TwiBot-20: A Comprehensive Twitter Bot Detection Benchmark, CIKM 2021.
- Cresci et al., Fame for sale: Efficient detection of fake Twitter followers, Decision Support Systems 2015.
- Cresci et al., The paradigm-shift of social spambots: Evidence, theories, and tools for the arms race, WWW Companion 2017.
- Shi et al., MGTAB: A Multi-Relational Graph-Based Twitter Account Detection Benchmark, 2023.
- Pedregosa et al., Scikit-learn: Machine Learning in Python, JMLR 2011.
- （Related Work 裡引用的其他論文）
