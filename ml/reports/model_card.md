# Model Card — SpendWise India-First Flagship 3-Model ML Suite (`v4 / v3 / v3`)

**Market Scope:** India-first (**Instagram primary**, **2026–2027 IG follower growth**, **Facebook secondary**, **YouTube India & 2025–2026 YouTube Shorts**; **zero TikTok data anywhere**).

---

## Model 1: Influencer Intel v4 (`ml/artifacts/influencer_intel_v4.joblib`, 30.37 MB)
- **Report:** [evaluation_report_v4.json](file:///d:/Projects/spendwise-iitg/ml/reports/evaluation_report_v4.json)
- **Method:** **Validation-optimal convex stacking meta-learner** (`Ridge + CatBoost + LightGBM + HistGBR` [and `RandomForest` on smaller tasks]) predicting **lift over each creator's own strictly past-only 10-post median** (rolling 3/5/10/20 windows, EWM 5v20 momentum, volatility std/IQR, format-specific video/image/carousel history, exact posting cadence). Uncertainty uses **Mondrian (tier-conditional) Split Conformalized Multi-Quantile Regression (`CatBoost MultiQuantile:alpha=0.1,0.5,0.9` + per-tier CQR)** for fair, creator-specific 80% intervals.

### Verified Datasets (Post-Cleaning Counts, Public & Permitted)
| Head | Source & License | Rows | Entities | Date Range |
| :--- | :--- | ---: | ---: | :--- |
| Instagram Likes & Comments | Zenodo `18965670` (CC-BY-4.0) | `34,811` posts | `309` IG creators | Feb 2023 – Feb 2024 |
| Instagram Sponsored Likes & Comments | Zenodo `5082114` (CC-BY-4.0, 50.71% sponsored) | `57,840` posts | `39,880` IG creators | Snapshot (monotonic ID) |
| **NEW:** IG Follower Growth (14d bps) | `FastSocialCo/instagram-top-accounts` (CC-BY-4.0) | `63,241` daily rows (`6,252` IN) | `2,339` accounts (`155` IN) | Sep 2026 – Jan 1, 2027 |
| YouTube India Views & Likes | `INvideos.csv` (YouTube Trending India) | `16,307` unique videos | `1,422` Indian channels | May 2017 – Jun 2018 |
| **NEW:** YouTube Shorts Views (9:16) | `mxmprhd/youtube-shorts-dataset` (CC-BY-4.0) | `1,077` Shorts | `48` channels | Sep 2019 – Aug 18, 2026 |
| Facebook Reactions & Shares | UCI Live Sellers (CC-BY-4.0) | `7,050` posts | Retail brand pool | Jul 2012 – Jun 2018 |
| Facebook Paid vs. Organic Lift | UCI Facebook Metrics (CC-BY-4.0) | `499` valid (`139` paid / `360` org) | 1 cosmetic page | Empirical lift (`1.455×` reach, `1.35×` interactions) |

*(Sanity benchmark only — not used as a training target: `Shikha180224/dexfluence-indian-creator-index`, CC-BY-4.0, `2026-06-05`, TikTok rows & constant `0.0` `fake_followers_pct` excluded — 45 Indian IG mega-creators, median ER `3.04%`, mean `3.87%`.)*

### Chronological Held-Out Test Evaluation (`v4` Stacker + Mondrian CQR)
| Task | `RMSE` (`log` / `bps`) | vs. Recent-Median | `R²` | Spearman `ρ` | Mondrian 80% Cov. | Winkler (CQR vs. Const) |
| :--- | ---: | ---: | ---: | ---: | ---: | ---: |
| `instagram_likes` | **`0.8931`** | **`+6.95%`** | **`0.8943`** | **`0.9374`** | **`80.39%`** | **`3.115`** vs. `3.207` |
| `instagram_comments` | **`1.0267`** | **`+3.04%`** | **`0.7871`** | **`0.8824`** | **`79.82%`** | **`3.561`** vs. `3.635` |
| `instagram_sponsored_likes` | `1.5540` | **`+9.76%`** | `0.4039` | `0.7096` | `76.87%` | `5.205` vs. `4.594` |
| `instagram_sponsored_comments` | `0.9827` | **`+10.63%`** | `0.4383` | `0.6065` | `87.55%` | **`2.827`** vs. `3.538` |
| `instagram_follower_growth_2027` | **`42.18 bps`** | **`+6.90%`** | `0.3530` | **`0.7236`** | `89.85%` | **`85.097`** vs. `93.394` |
| `youtube_india_views` | **`0.6561`** | **`+11.54%`** | **`0.6892`** | **`0.8230`** | **`78.50%`** | **`2.227`** vs. `2.375` |
| `youtube_india_likes` | **`0.7625`** | **`+23.22%`** | **`0.8377`** | **`0.8946`** | **`80.63%`** | **`2.595`** vs. `2.802` |
| `youtube_shorts_2026_views` | `1.2606` | `-12.69%` *(small `n=162`)* | **`0.6885`** | **`0.8751`** | `83.95%` | `4.253` vs. `3.998` |
| `facebook_reactions` | `1.6827` | **`+10.13%`** | `0.0653` | `0.3333` | **`78.36%`** | `6.377` vs. `6.342` |
| `facebook_shares` | **`1.7766`** | **`+33.75%`** | **`0.4086`** | **`0.5401`** | **`78.26%`** | **`5.306`** vs. `6.762` |

### Multi-Cutoff Rolling Time Machine Portfolio Backtests (9 Scenarios: 3 Future Windows × 3 Fee Presets)
- **Instagram 2023–2024 Likes (228–240 creators/window):** **`77.8%` win rate (`7/9`)** vs. Most-Followed (median **`+562.2%`**, mean **`+1,737.4%`**); vs. Recent-Average: median **`0.0%`** (mean **`-0.4%`**, `3/9` wins, `4/9` ties, `2/9` losses).
- **YouTube India Views (305–331 channels/window):** **`66.7%` win rate (`6/9`)** vs. both Most-Followed and Recent-Average (median **`+68.34%`**, mean **`+155.67%`**).

### Anonymised LLM-Guess Baseline (`gemini-3.5-flash-lite`, [llm_baseline_report.json](file:///d:/Projects/spendwise-iitg/ml/reports/llm_baseline_report.json))
120 strictly anonymised held-out future posts (`60` Instagram + `60` YouTube India; zero names, handles, titles, or descriptions; **`117/120` answered**, 3 HTTP 429s):

| Platform Slice | Model | `log_RMSE` | `log_MAE` | `log_R²` | Spearman `ρ` | WMAPE | **80% Range Cov.** | Winkler (↓) |
| :--- | :--- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| **Instagram Likes** (`n=60` / `58` LLM) | **`Influencer Intel v4`** | `0.9268` | `0.6872` | **`0.8605`** | **`0.9290`** | **`37.98%`** | **`76.67%`** | **`3.2135`** |
| Instagram Likes | Recent-Median Baseline | `0.9144` | `0.6682` | `0.8642` | `0.9259` | `56.08%` | — | — |
| Instagram Likes | Gemini (`3.5-flash-lite`) | `0.9284` | `0.6857` | `0.8592` | `0.9210` | `57.19%` | **`44.83%`** *(overconfident!)* | `4.2571` |
| **YouTube India Views** (`n=60` / `59` LLM) | **`Influencer Intel v4`** | **`0.6892`** | **`0.4798`** | **`0.7088`** | **`0.7778`** | **`46.10%`** | **`75.00%`** | **`2.1665`** |
| YouTube India Views | Recent-Median Baseline | `0.7814` | `0.5267` | `0.6256` | `0.7199` | `55.85%` | — | — |
| YouTube India Views | Gemini (`3.5-flash-lite`) | `0.7617` | `0.6105` | `0.6501` | `0.7532` | `59.52%` | `69.49%` | `2.8052` |

---

## Model 2: Trend Scout v3 (`ml/artifacts/trend_scout_v3.joblib`, 6.71 MB)
- **Report:** [trend_scout_v3_report.json](file:///d:/Projects/spendwise-iitg/ml/reports/trend_scout_v3_report.json)
- **Dataset:** **Wikimedia Pageviews REST API (CC0, Jan 2018 – Dec 27, 2026)** — **`32,830` weekly observations** across **`70` active topics** (`60` EN + **all `10` Hindi `hi.wikipedia` topics** covering Indian skincare, beauty, ethnic wear, fitness, food, tech, and festivals).
- **Features:** Strictly past-only lags/slopes/volatility + **exact moving Indian lunar festival dates** (Diwali, Holi, Navaratri, 2018–2027), IPL season, monsoon, wedding season, and summer.
- **Strict Future Test Split (`2025–2026`), Stacked Ridge+GBDT + Recency-Weighted Adaptive CQR:**
  - **`1w` ahead:** `rmse_log = 0.2164` (**`+33.17%`** vs. persistence, **`+43.08%`** vs. seasonal 52w), `R² = 0.5518`, sign acc **`80.5%`**, ACQR 80% cov **`79.69%`**.
  - **`4w` ahead:** `rmse_log = 0.2368` (**`+31.30%`** vs. persistence, **`+35.07%`** vs. seasonal 52w), `R² = 0.5275`, sign acc **`76.3%`**, ACQR 80% cov **`76.63%`**.
  - **`8w` ahead:** `rmse_log = 0.2671` (**`+29.04%`** vs. persistence, **`+30.32%`** vs. seasonal 52w), `R² = 0.4959`, sign acc **`69.6%`**, ACQR 80% cov **`77.44%`**.
- **Guardrail:** Automatically mutes topics with `< 12` active weeks, `< 50` median weekly views (e.g., `body lotion`, med `26`), or absent topic matches.

---

## Model 3: Campaign Auditor v3 (`ml/artifacts/campaign_auditor_v3.joblib`, 10.19 MB)
- **Report:** [campaign_auditor_v3_report.json](file:///d:/Projects/spendwise-iitg/ml/reports/campaign_auditor_v3_report.json)
- **Datasets (100% Instagram):** `InstaFake automated-v1.0` (`1,400` accounts: `700`/`700`), `InstaFake fake-v1.0` (`1,194` accounts: `200`/`994`), `Zenodo 5082114` (`57,483` positive-follower posts for tier baselines + Isolation Forest).
- **Held-Out Test Results & Scale-Invariant Behavioral Ablation:**
  - **`automated_full_history` (`calibrated_soft_voting_ensemble`):** **ROC-AUC `0.9913`**, **Brier `0.0295`**, **organic FPR `1.43%`** — *scale-invariant ablation (raw follower/following/media counts dropped)*: **ROC-AUC `0.9891`**, **F1 `0.9673`**.
  - **`fake_profile` (`soft_voting_ensemble`):** **ROC-AUC `0.9943`**, **Brier `0.0225`**, **organic FPR `0.50%`** — *scale-invariant ablation*: **ROC-AUC `0.9966`**, **F1 `0.9211`**.
  - **`summary_outlier_ensemble`:** Synthetic anomaly injection **ROC-AUC `0.9317`**, **PR-AUC `0.8397`**.

---

## Known Limitations & Ethics
- **Zero TikTok:** No TikTok data is used anywhere in training, validation, or inference.
- **Snapshot follower counts & domain shift:** Instagram post datasets record snapshot follower counts; `Zenodo 18965670` covers Grammy-awarded artists (sponsored `<100k` IG creators route to `Zenodo 5082114`); `FastSocialCo` tracks top public accounts (Sep 2026 – Jan 1, 2027); `INvideos.csv` is 2017–2018 trending Indian YouTube videos; `InstaFake` is 2018–2019.
- **Small Shorts sample:** `youtube_shorts_2026_views` (`n=1,077`) achieves strong ranking (`ρ = 0.8751`, `R² = 0.6885`) but loses slightly to recent-median RMSE on the `n=162` test slice — clearly disclosed.
- **Responsible anomaly framing:** Campaign Auditor flags indicate statistical unusualness for **human verification checks**, never accusations or proof of fraud.
- **Demand proxy:** Trend Scout forecasts EN+HI Wikipedia pageviews (CC0), not private Instagram hashtag counts.
