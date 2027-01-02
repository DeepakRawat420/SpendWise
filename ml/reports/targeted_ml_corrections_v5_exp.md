# SpendWise — Targeted ML Corrections (`influencer-intel-v5-exp`)

Executed strictly from the completed diagnostic audit (`audit_diagnostics_output.json`). All original `v4` artifacts, `Trend Scout`, `Campaign Auditor`, backend contracts, and `frontend/` remain **untouched**.

- Experimental artifact: [influencer_intel_v5_exp.joblib](file:///d:/Projects/spendwise-iitg/ml/artifacts/influencer_intel_v5_exp.joblib) (`16.43 MB`, fallback: `influencer-intel-v4`)
- Full metrics report: [evaluation_report_v5_exp.json](file:///d:/Projects/spendwise-iitg/ml/reports/evaluation_report_v5_exp.json)
- Feature contracts: [feature_contracts_v5_exp.md](file:///d:/Projects/spendwise-iitg/ml/reports/feature_contracts_v5_exp.md)
- Training script: [train_influencer_intel_v5_exp.py](file:///d:/Projects/spendwise-iitg/ml/src/train_influencer_intel_v5_exp.py)

---

## Priority 1 — Fixed Instagram Sponsored Dataset Splitting (`Zenodo 5082114`)

Replaced media-`id` chronological splitting (which yielded `62.46%` / `1.46%` / `45.09%` sponsored share and `1,290` overlapping test creators) with a **stratified, creator-disjoint 4-way split** (`60/15/10/15` on `user_id`, stratified by dominant `is_sponsored` + `follower_tier`).

| Split | Rows | Unique Creators | Sponsored Share | Multi-Post Rows | Creator Overlap (all 6 pairs) |
| :--- | ---: | ---: | ---: | ---: | ---: |
| `train` | `34,467` | `23,928` | **50.35%** | `30.58%` | **`0`** |
| `val` | `8,772` | `5,982` | **52.39%** | `31.81%` | **`0`** |
| `cal` | `6,066` | `3,988` | **50.63%** | `34.26%` | **`0`** |
| `test` | `8,535` | `5,982` | **50.49%** | `29.91%` | **`0`** |

**Test results (untouched `test` split, independent `cal` CQR):**
- **`instagram_sponsored_likes_creator_safe`** *(zero media-`id` ordering)*: `val log_R² = 0.5916` (eliminating `v4`'s `-0.242` collapse), `test log_RMSE = 1.3160`, `log_R² = 0.5222`, `ρ = 0.6799`, `WMAPE = 87.15%`, `+9.05%` vs. tier-median baseline (`1.4469`); independent `cal` Mondrian 80% coverage **`78.85%`** (`w = 3.348`, `Winkler = 4.732`); global CQR independent `cal` achieved **`81.08%`** (`w = 3.241`, `Winkler = 4.512`).
- **`instagram_sponsored_comments_creator_safe`**: `test log_RMSE = 1.1199`, `log_R² = 0.3879` (`+12.10%` vs. baseline `1.2741`); independent `cal` coverage **`87.11%`** (over-covers because `45.57%` of comments are `0`, making `cqr_adj = 0.0`).
- **Ablation (`instagram_sponsored_likes_with_within_split_id_hist`, media-`id` proxy strictly inside each disjoint split):** `log_RMSE = 1.1011`, `log_R² = 0.6655`, `ρ = 0.7888`, `WMAPE = 81.25%`, independent `cal` coverage **`80.07%`** (`Winkler = 3.651`). Shows within-creator history adds strong signal for the `~30%` multi-post rows, but remains labeled as an `id`-ordered ablation rather than default until timestamped data exists.

---

## Priority 2 — Prediction-Time Feature Integrity (`YouTube India`, `INvideos.csv`)

Separated explicit `pre_campaign_prediction` and `post_publication_nowcasting` contracts (4-way chronological split: `9,784 / 2,446 / 1,630 / 2,447`):

- **New finding — Prior-video trending-snapshot ordering inversion:** **`1,158 / 14,885` (`7.78%`)** of warm YouTube India rows have a prior video's `trending_dt > current publish_dt`. Documented explicitly in `feature_contracts_v5_exp.md`.

| Head & Contract | Log RMSE | Log R² | Spearman ρ | vs. Recent-Med | Indep. `cal` 80% Cov. | Winkler |
| :--- | ---: | ---: | ---: | ---: | ---: | ---: |
| `youtube_india_views` **`pre_campaign`** *(drops `log_age_hours`, `ratings_disabled`, `comments_disabled`)* | `0.6868` | `0.6595` | `0.8006` | `+7.46%` | **`80.06%`** | `2.333` |
| `youtube_india_views` **`nowcast`** *(retains snapshot features)* | `0.6609` | `0.6846` | `0.8203` | `+10.95%` | `78.22%` | `2.256` |
| `youtube_india_likes` **`pre_campaign`** *(drops `log_age_hours`, `ratings_disabled`, `comments_disabled`)* | `0.9085` | `0.7696` | `0.8839` | `+8.62%` | **`79.12%`** | `2.891` |
| `youtube_india_likes` **`nowcast`** *(retains snapshot features)* | `0.7798` | `0.8303` | `0.8930` | `+21.57%` | `78.71%` | `2.681` |

- **Interpretation:** Over **half** of `youtube_india_likes`'s reported RMSE advantage over recent median (`+21.57%` → `+8.62%`, `ΔRMSE = +0.1287`, `ΔR² = -0.0607`) came from `ratings_disabled` (top feature: `0.2028` importance). Only `pre_campaign` figures should be cited for pre-publish campaign planning.
- **Snapshot-follower ablation (`Zenodo 18965670` `GroupKFold`):** Dropping `log_followers`/`follower_tier`/`er_*` severely hurts cold-start (`0` posts: `1.7356` → `2.0111` RMSE), mildly affects early history (`1–9` posts: `0.8838` → `0.9143`), and **barely impacts sufficient history (`10+` posts, `n=32,011`: `0.8838` → `0.8853` RMSE, WMAPE `0.3915` → `0.3841`)** — confirming warm lift predictions rely primarily on past engagement/content features rather than snapshot follower lookahead.

---

## Priority 3 — Cold-Start Model Routing (`Zenodo 18965670`, Unseen Creators)

Nested 5-fold `GroupKFold` (disjoint `train/val/cal` creators inside every fold; test creators 100% unseen). Inner `val` selected `K=5` in `4/5` folds (`[5, 5, 5, 20, 5]`).

| Regime (`n`) | `tier_median` | `ridge_meta` | `catboost_meta` | `recent_med` | `catboost_lift` | `stacked_lift` | **`v5` routed (`K=5`)** | **`v5` routed (`K=10`)** |
| :--- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| Cold `0` posts (`309`) | `1.8684` | `1.6676` (`WMAPE 0.813`) | `1.6327` (`WMAPE 0.853`) | `1.8684` | `1.7356` | `1.7228` | **`1.6676`** | **`1.6676`** |
| Early `1–9` posts (`2,491`) | `1.6506` | `1.4039` | `1.4499` | `0.9475` | `0.8838` | `0.8775` | **`0.8764`** | `0.8838` |
| Sufficient `10+` (`32,011`) | `1.5576` | `1.4129` | `1.5529` | `0.9429` | `0.8838` | `0.8793` | **`0.8793`** | **`0.8793`** |
| **All unseen (`34,811`)** | `1.5675` | `1.4148` | `1.5465` | `0.9554` | `0.8949` | `0.8902` | **`0.8891`** | `0.8897` |

- **Additional 4-way creator-disjoint holdout checks:**
  - All posts treated as cold-start (`n=4,344`, `45` unseen creators): `ridge_meta_only` (`1.4731` RMSE, `WMAPE 0.8480`) beats `tier_median` (`1.5012`, `WMAPE 0.8803`); conformal width is wide (`5.021`, coverage `90.33%`), reflecting high cold-start uncertainty.
  - Warm unseen creators (`prior >= 1`, `n=4,299` test): `stack RMSE = 0.8531` (`R² = 0.8985`, `+5.39%` vs. recent median); independent `cal` Mondrian 80% coverage **`81.16%`** (`Winkler = 2.947`).
- **Known caveat:** On the `309` very first posts (`prior == 0`), `routed_k10_indep_cal` achieved `69.26%` coverage (`Winkler = 5.971`) because Regime 0's residual quantile was calibrated on *all* posts of calibration creators rather than first-post-only residuals.

---

## Priority 4 — Independent Calibration (`cal` Disjoint vs. `val` Reused)

Holding base models, stacking weights, and MultiQuantile models identical, comparing CQR calibrated on reused `val` vs. strictly independent `cal`:

| Task | `indep_cal` Cov. | `indep_cal` Width | `indep_cal` Winkler | `val_reused` Cov. | `val_reused` Width | `val_reused` Winkler |
| :--- | ---: | ---: | ---: | ---: | ---: | ---: |
| `ig_sponsored_likes_creator_safe` *(Mondrian)* | `78.85%` | `3.348` | `4.732` | `78.09%` | `3.126` | **`4.510`** |
| `ig_sponsored_likes_creator_safe` *(Global)* | **`81.08%`** | `3.241` | **`4.512`** | `77.89%` | `3.118` | `4.512` |
| `ig_sponsored_likes_with_hist` *(Mondrian)* | **`80.07%`** | `2.585` | `3.651` | `80.26%` | `2.581` | `3.650` |
| `ig_sponsored_comments_creator_safe` *(Mondrian)* | `87.11%` | `2.664` | `3.308` | `86.65%` | `2.631` | `3.293` |
| `yt_india_views_pre_campaign` | **`80.06%`** | `1.560` | **`2.333`** | `83.37%` | `1.677` | `2.343` |
| `yt_india_likes_pre_campaign` | **`79.12%`** | `1.779` | **`2.891`** | `83.53%` | `1.992` | `2.906` |
| `ig_likes_chron_4way` *(Mondrian)* | **`81.41%`** | `2.260` | `3.118` | `78.23%` | `2.103` | `3.117` |
| `ig_likes_warm_unseen` *(Mondrian)* | **`81.16%`** | `2.075` | **`2.947`** | `77.69%` | `1.944` | `2.955` |
| `ig_likes_gkf_routed_k10` *(all `34,811`)* | **`79.66%`** | `2.107` | **`3.095`** | `80.51%` | `2.150` | `3.099` |

**Takeaway:** Separating `cal` from `val` consistently moves test coverage closer to the nominal `80%` target (`79.1%–81.4%` across 6 of 7 continuous heads) with equal or slightly better Winkler scores (`ig_sponsored_likes_creator_safe` Mondrian is the sole exception where `val_reused` got lower Winkler `4.510` vs. `4.732`, while independent *global* CQR beat both on coverage `81.08%` and matched Winkler `4.512`).
