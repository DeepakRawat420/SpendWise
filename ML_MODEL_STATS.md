# SpendWise — Complete ML Model Stats & Dataset Inventory (`v4 / v3 / v3`)

India-first, zero-TikTok, leak-free ML suite for **EnCode × Live2.ai — Spend It Right**. Every figure below is pulled directly from the generated JSON evaluation reports:

- [ml/reports/evaluation_report_v4.json](ml/reports/evaluation_report_v4.json)
- [ml/reports/trend_scout_v3_report.json](ml/reports/trend_scout_v3_report.json)
- [ml/reports/campaign_auditor_v3_report.json](ml/reports/campaign_auditor_v3_report.json)
- [ml/reports/llm_baseline_report.json](ml/reports/llm_baseline_report.json)

---

## 1. Grand Totals (Deduplicated — Zero Double-Counting)

- **Total unique posts / videos:** **`117,584`** (`34,811` IG + `57,840` IG + `16,307` YT India + `1,077` YT Shorts + `7,050` FB + `499` FB Paid/Organic)
- **Total daily follower-growth panel rows (2026–2027):** **`63,241`** (`6,252` India rows; from `85,865` raw readings)
- **Total weekly trend observations (2018–2026):** **`32,830`** (`70` active topics: `60` EN + `10` Hindi)
- **Total creator / channel / account records:** **`46,592`** (`309` + `39,880` + `2,339` IG + `1,422` YT India + `48` YT Shorts + `1,400` + `1,194` InstaFake) *(cross-source overlaps are not linkable because IDs are separately anonymised)*
- **Artifact sizes:** `influencer_intel_v4.joblib` **`30.37 MB`** · `trend_scout_v3.joblib` **`6.71 MB`** · `campaign_auditor_v3.joblib` **`10.19 MB`** (total **`47.27 MB`**)

---

## 2. All Training Datasets & Exact Counts

| Dataset (Source & License) | Used By | Cleaned Rows | Unique Entities | Date Range | Notes |
| :--- | :--- | ---: | ---: | :--- | :--- |
| **Zenodo `18965670`** (CC-BY-4.0) | Intel v4 (`instagram_likes`, `comments`) | **`34,811`** posts | **`309`** IG creators | `2023-02-06` – `2024-02-04` | `15,198` video/Reels, `19,613` image/carousel; snapshot followers |
| **Zenodo `5082114`** (CC-BY-4.0) | Intel v4 (`sponsored_*`) + Auditor v3 (tier baselines) | **`57,840`** posts (`57,483` with `followers > 0`) | **`39,880`** IG creators | Snapshot (monotonic ID) | `50.71%` sponsored; `28,506` `<1k`, `18,815` `1k–10k`, `8,288` `10k–100k`, `1,730` `100k–1M`, `144` `≥1M` |
| **FastSocialCo** (CC-BY-4.0) | Intel v4 (`instagram_follower_growth_2027`) | **`63,241`** daily panel rows (`6,252` India) | **`2,339`** accounts (`155` India) | `2026-09-29` – `2026-12-25` *(raw `09-25` → `2027-01-01`)* | Handles dropped & factorized; tracks forward 14d growth (bps) |
| **`INvideos.csv`** (YouTube Trending India) | Intel v4 (`youtube_india_views`, `likes`) | **`16,307`** unique videos *(from `37,352` raw)* | **`1,422`** Indian channels | `2017-05-27` – `2018-06-13` | Earliest trending snapshot kept per video to stop duplicate leakage |
| **`mxmprhd/youtube-shorts-dataset`** (CC-BY-4.0) | Intel v4 (`youtube_shorts_2026_views`) | **`1,077`** Shorts | **`48`** channels | `2019-09-26` – `2026-08-18` | Vertical 9:16 Shorts (`duration_s` median `38s`) |
| **UCI Facebook Live Sellers** (CC-BY-4.0) | Intel v4 (`facebook_reactions`, `shares`) | **`7,050`** posts | Retail brand pool | `2012-07-15` – `2018-06-13` | `4,288` photo, `2,334` video, `365` status, `63` link |
| **UCI Facebook Metrics** (CC-BY-4.0) | Intel v4 (empirical lift only) | **`499`** valid (`139` paid / `360` organic) | `1` cosmetic page | Historical snapshot | Not trained as ML head; used for Paid vs. Organic lift stats |
| **Wikimedia Pageviews API** (CC0) | Trend Scout v3 (`1w`/`4w`/`8w`) | **`32,830`** weekly rows | **`70`** topics (`60` EN + `10` HI) | `2018-01` – `2026-12-27` | `469` weeks/topic; paired with moving Diwali/Holi/Navaratri dates (2018–2027) |
| **`InstaFake automated-v1.0`** (arXiv:1910.03090) | Auditor v3 (`automated_full_history`) | **`1,400`** accounts (`700` / `700`) | **`1,400`** IG accounts | 2018–2019 snapshot | Per-post likes, comments, hashtags, locations, upload timestamps |
| **`InstaFake fake-v1.0`** (arXiv:1910.03090) | Auditor v3 (`fake_profile`) | **`1,194`** accounts (`200` / `994`) | **`1,194`** IG accounts | 2018–2019 snapshot | Profile-level ratios & metadata |
| **Dexfluence Indian Creator Index** (CC-BY-4.0) | Sanity benchmark only | **`45`** Indian IG mega-creators | **`45`** IG accounts | `2026-06-05` | TikTok rows & constant `0.0` `fake_followers_pct` excluded (`median ER 3.04%`, `mean 3.87%`) |

---

## 3. Model 1 — Influencer Intel v4 (10 Heads, Ridge+GBDT Stacker + Mondrian CQR)

| Head | Train / Val / Test | Stacker Blend Weights | `RMSE` (`log`/`bps`) | Recent-Med `RMSE` | vs. Recent-Med | `MAE` | `R²` | Spearman `ρ` | Mondrian 80% Cov. | Winkler (CQR vs. Const) | Top 3 Features |
| :--- | :--- | :--- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | :--- |
| `instagram_likes` | `24,367` / `5,222` / `5,222` | `0.464` Ridge, `0.285` Cat, `0.251` LGBM | **`0.8931`** | `0.9598` | **`+6.95%`** | `0.6787` | **`0.8943`** | **`0.9374`** | **`80.39%`** | **`3.115`** vs. `3.207` | `l_fmt_vs_all` (`0.139`), `log_caption_len` (`0.060`), `l_last_vs_med10` (`0.056`) |
| `instagram_comments` | `24,367` / `5,222` / `5,222` | `0.966` Cat, `0.030` LGBM, `0.004` HGBR | **`1.0267`** | `1.0589` | **`+3.04%`** | `0.7901` | **`0.7871`** | **`0.8824`** | **`79.82%`** | **`3.561`** vs. `3.635` | `c_fmt_vs_all` (`0.203`), `l_c_ratio_past` (`0.080`), `log_caption_len` (`0.065`) |
| `instagram_sponsored_likes` | `40,488` / `8,676` / `8,676` | `1.000` Cat | `1.5540` | `1.7221` | **`+9.76%`** | `1.1655` | `0.4039` | `0.7096` | `76.87%` | `5.205` vs. `4.594` | `log_followers` (`0.411`), `follower_tier` (`0.205`), `is_sponsored` (`0.109`) |
| `instagram_sponsored_comments` | `40,488` / `8,676` / `8,676` | `0.890` Cat, `0.110` LGBM | `0.9827` | `1.0996` | **`+10.63%`** | `0.7442` | `0.4383` | `0.6065` | `87.55%` | **`2.827`** vs. `3.538` | `follower_tier` (`0.256`), `log_followers` (`0.239`), `is_sponsored` (`0.205`) |
| `instagram_follower_growth_2027` | `44,268` / `9,486` / `9,487` | `0.389` Ridge, `0.348` HGBR, `0.138` LGBM, `0.126` Cat | **`42.18 bps`** | `45.31 bps` | **`+6.90%`** | `12.87 bps` | `0.3530` | **`0.7236`** | `89.85%` | **`85.097`** vs. `93.395` | `past_14d_bps` (`0.309`), `log_followers` (`0.187`), `past_vol_bps` (`0.172`) |
| `youtube_india_views` | `11,414` / `2,446` / `2,447` | `0.358` Cat, `0.285` LGBM, `0.255` Ridge, `0.102` HGBR | **`0.6561`** | `0.7417` | **`+11.54%`** | `0.4715` | **`0.6892`** | **`0.8230`** | **`78.50%`** | **`2.227`** vs. `2.375` | `log_age_hours` (`0.124`), `v_roll10_med` (`0.099`), `log_hours_since_prev` (`0.073`) |
| `youtube_india_likes` | `11,414` / `2,446` / `2,447` | `0.475` Cat, `0.195` HGBR, `0.176` LGBM, `0.127` RF, `0.028` Ridge | **`0.7625`** | `0.9931` | **`+23.22%`** | `0.5337` | **`0.8377`** | **`0.8946`** | **`80.63%`** | **`2.595`** vs. `2.802` | `ratings_disabled` (`0.244`), `l_roll10_med` (`0.080`), `v_to_l_past_diff` (`0.053`) |
| `youtube_shorts_2026_views` | `753` / `162` / `162` | `0.558` Ridge, `0.272` Cat, `0.170` HGBR | `1.2606` | `1.1186` | `-12.69%` | `0.9302` | **`0.6885`** | **`0.8751`** | `83.95%` | `4.253` vs. `3.998` | `v_roll5_med` (`0.177`), `v_last` (`0.152`), `v_hist_mean` (`0.118`) |
| `facebook_reactions` | `4,935` / `1,057` / `1,058` | `0.839` Ridge, `0.161` LGBM | `1.6827` | `1.8724` | **`+10.13%`** | `1.2599` | `0.0653` | `0.3333` | **`78.36%`** | `6.377` vs. `6.342` | `r_roll10_med` (`0.286`), `is_video` (`0.101`), `log_hours_since_prev` (`0.095`) |
| `facebook_shares` | `4,935` / `1,057` / `1,058` | `0.441` Ridge, `0.410` RF, `0.150` LGBM | **`1.7766`** | `2.6817` | **`+33.75%`** | `1.2830` | **`0.4086`** | **`0.5401`** | **`78.26%`** | **`5.306`** vs. `6.762` | `is_video` (`0.342`), `s_roll10_med` (`0.132`), `s_fmt_med` (`0.093`) |

### Empirical Lifts (Train-only / Reference)
- **Instagram Sponsored vs. Organic Median Likes Ratio (`Zenodo 5082114`):** Tier 0 (`<1k`): **`1.462×`** (`8,362` sp / `10,279` un) · Tier 1 (`1k–10k`): **`2.237×`** (`9,893` / `3,873`) · Tier 2 (`10k–100k`): **`2.318×`** (`5,421` / `896`) · Tier 3 (`100k–1M`): **`1.173×`** (`1,249` / `101`).
- **Facebook Paid vs. Organic (`UCI Metrics`, `139` paid / `360` organic):** Median reach **`7,132` vs. `4,903` (`1.455×`)** · Median interactions **`158` vs. `117` (`1.350×`)**.

---

## 4. Model 2 — Trend Scout v3 (Multi-Horizon Stacked Ridge+GBDT + Adaptive CQR)

| Horizon | Train (`≤2023`) / Val (`2024`) / Test (`2025–2026`) | Stacker Weights | `rmse_log` | vs. Persistence | vs. Seasonal 52w | `mae_log` | `R²` | Dir. Acc. | Non-Flat Sign Acc. | ACQR 80% Cov. | Mean Width | Top 3 Features |
| :--- | :--- | :--- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | :--- |
| **`1w` ahead** | `18,270` / `3,640` / `7,210` | `0.316` Ridge, `0.273` LGBM, `0.253` Cat, `0.159` HGBR | **`0.2164`** | **`+33.17%`** (`0.3238`) | **`+43.08%`** (`0.3802`) | `0.1232` | **`0.5518`** | `63.1%` | **`80.5%`** | **`79.69%`** | `0.3546` | `slope_4w` (`0.330`), `roll8_std` (`0.071`), `lag1_rel` (`0.065`) |
| **`4w` ahead** | `18,270` / `3,640` / `7,000` | `0.421` LGBM, `0.341` Cat, `0.238` Ridge | **`0.2368`** | **`+31.30%`** (`0.3447`) | **`+35.07%`** (`0.3647`) | `0.1414` | **`0.5275`** | `56.8%` | **`76.3%`** | `76.63%` | `0.3834` | `slope_4w` (`0.243`), `yoy_expected_lift` (`0.123`), `roll8_std` (`0.074`) |
| **`8w` ahead** | `18,270` / `3,640` / `6,720` | `0.565` LGBM, `0.320` Ridge, `0.091` Cat, `0.024` HGBR | **`0.2671`** | **`+29.04%`** (`0.3764`) | **`+30.32%`** (`0.3833`) | `0.1691` | **`0.4959`** | `50.9%` | `69.6%` | `77.44%` | `0.4603` | `slope_4w` (`0.148`), `yoy_expected_lift` (`0.147`), `is_festival_cat` (`0.118`) |

---

## 5. Model 3 — Campaign Auditor v3 (100% Instagram, Scale-Invariant Ablation + Calibration)

| Head | `n` (Pos / Neg) | Train / Test | 5-Fold CV AUC (CatBoost) | Selected Model | Test ROC-AUC | PR-AUC | F1 | Prec. | Rec. | Organic FPR | Brier | P@10% | P@20% | Unsup. IsoForest AUC | **Scale-Invariant AUC / F1 / FPR** |
| :--- | :--- | :--- | :--- | :--- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | :--- |
| `automated_full_history` | `1,400` (`700`/`700`) | `1,120` / `280` | `0.9919 ± 0.0043` | `calibrated_soft_voting_ensemble` | **`0.9913`** | **`0.9869`** | **`0.9673`** | `0.9852` | `0.9500` | **`1.43%`** | **`0.0295`** | `1.000` | `0.982` | `0.8607` | **`0.9891`** / **`0.9673`** / **`1.43%`** |
| `fake_profile` | `1,194` (`200`/`994`) | `955` / `239` | `0.9900 ± 0.0064` | `soft_voting_ensemble` | **`0.9943`** | **`0.9759`** | `0.8919` | `0.9706` | `0.8250` | **`0.50%`** | **`0.0225`** | `1.000` | `0.809` | `0.9431` | **`0.9966`** / **`0.9211`** / **`0.50%`** |
| `summary_outlier_ensemble` | `57,483` baseline posts | Eval: `1,500` normal + `200` inflated/0-comment + `200` comment-pod | — | Isolation Forest + Tier MAD/Percentiles | — | — | — | — | — | — | — | — | — | **`0.9317`** (`PR-AUC 0.8397`) | — |

---

## 6. Portfolio Backtests & Mandatory Baselines (Official Brief Page 7)

### A. Multi-Cutoff Rolling Time Machine (9 Scenarios: 3 Future Windows × 3 Fee Presets)

| Dataset Slice | Win Rate vs. Most-Followed | Median / Mean Uplift vs. Most-Followed | Win Rate vs. Recent-Avg | Median / Mean Uplift vs. Recent-Avg |
| :--- | ---: | ---: | ---: | ---: |
| **Instagram `2023–2024`** (`228–240` creators/window) | **`77.8%` (`7/9`)** | **`+562.18%`** / `+1,737.42%` | `33.3%` (`3/9`, `4/9` ties) | `0.00%` / `-0.41%` |
| **YouTube India Views** (`305–331` channels/window) | **`66.7%` (`6/9`)** | **`+68.34%`** / `+155.67%` | **`66.7%` (`6/9`)** | **`+68.34%`** / `+155.67%` |

### B. Anonymised LLM-Guess Baseline (`gemini-3.5-flash-lite`, `117/120` Answered)

| Platform Slice | Model | `log_RMSE` | `log_MAE` | `log_R²` | Spearman `ρ` | Count `MAE` | Count `RMSE` | Median AE | WMAPE | **80% Cov.** | Winkler (↓) |
| :--- | :--- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| **Instagram Likes** (`n=60` / `58` LLM) | **`Influencer Intel v4`** | `0.9268` | `0.6872` | **`0.8605`** | **`0.9290`** | **`18,737`** | **`63,942`** | **`864`** | **`37.98%`** | **`76.67%`** | **`3.2135`** |
| Instagram Likes | Recent-Median | `0.9144` | `0.6682` | `0.8642` | `0.9259` | `27,662` | `100,050` | `976` | `56.08%` | — | — |
| Instagram Likes | Gemini (`3.5-flash-lite`) | `0.9284` | `0.6857` | `0.8592` | `0.9210` | `28,236` | `105,193` | `887` | `57.19%` | **`44.83%`** | `4.2571` |
| **YouTube India Views** (`n=60` / `59` LLM) | **`Influencer Intel v4`** | **`0.6892`** | **`0.4798`** | **`0.7088`** | **`0.7778`** | **`269,744`** | **`798,484`** | `73,722` | **`46.10%`** | **`75.00%`** | **`2.1665`** |
| YouTube India Views | Recent-Median | `0.7814` | `0.5267` | `0.6256` | `0.7199` | `326,743` | `862,360` | `68,856` | `55.85%` | — | — |
| YouTube India Views | Gemini (`3.5-flash-lite`) | `0.7617` | `0.6105` | `0.6501` | `0.7532` | `351,704` | `942,520` | `62,440` | `59.52%` | `69.49%` | `2.8052` |
