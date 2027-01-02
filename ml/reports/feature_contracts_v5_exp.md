# SpendWise Prediction-Time Feature Contracts (`influencer-intel-v5-exp`)

This document separates features by **exact prediction-time availability** to prevent target proxies and observation-snapshot leakage from being misrepresented as pre-campaign forecasts.

Existing `influencer-intel-v4` contracts remain untouched as a fallback.

---

## Contract 1 — `pre_campaign_prediction`
**Intended use:** Forecasting expected post performance **before** a sponsored or organic post is published (campaign planning, creator selection, and MILP budget allocation).

### Permitted Features
1. **Instagram Primary — Cold-Start (`prior_post_count == 0`, `Ridge` metadata model):**
   - Creator scale (with snapshot caveat below): `log_followers`, `follower_tier`
   - Planned post metadata: `is_video`, `is_carousel`, `log_post_images`, `log_caption_len`, `hashtag_count`, `has_hashtags`
   - Planned publish schedule: `post_hour`, `post_dow`, `is_weekend`, `hour_sin`, `hour_cos`, `dow_sin`, `dow_cos`
2. **Instagram Primary — Warm Creator (`prior_post_count >= 1`, lift models):**
   - All `pre_campaign` metadata features above
   - Strictly `shift(1)` past-only creator history: `prior_post_count`, `has_prior_history`, `log_hours_since_prev`, `posting_freq_7d`, `posting_freq_30d`, `l_*`, `c_*`, `er_*`, `l_fmt_vs_all`, `c_fmt_vs_all`, `l_c_ratio_past`
3. **Instagram Sponsored — Creator-Safe (`Zenodo 5082114`):**
   - `log_followers`, `followers_zero_flag`, `follower_tier`, `is_sponsored`
   - **Excluded by default:** cross-creator media `id`-ordered rolling history (`l_roll*`, `c_roll*`, `er_*`), because Instagram media IDs are not guaranteed to provide reliable chronological ordering across scraped cohorts. Within-creator `id`-ordered history is evaluated strictly as a separate ablation inside disjoint splits.
4. **YouTube India — Pre-Campaign (`INvideos.csv`):**
   - Channel/video publish-time metadata: `category_id`, `title_char_len`, `title_word_count`, `title_has_caps_ratio`, `title_has_excl`, `title_has_indic_script`, `log_desc_len`, `desc_has_link`, `tag_count`, `publish_hour`, `publish_dow`, `is_weekend`, `hour_sin`, `hour_cos`, `dow_sin`, `dow_cos`
   - Strictly `shift(1)` past-only channel history: `prior_post_count`, `has_prior_history`, `log_hours_since_prev`, `v_*`, `l_*`, `v_to_l_past_diff`
   - **Explicitly excluded:** `log_age_hours`, `ratings_disabled`, `comments_disabled`.

### Known Caveats (Documented, Not Hidden)
- **Snapshot follower counts:** `Zenodo 18965670` (`100.0%` of users) and `Zenodo 5082114` (`99.28%` of users) provide only collection-time follower snapshots, not point-in-time historical follower counts at each past post timestamp. At live campaign launch, *current* followers are valid for a brand-new post; in historical backtests, older posts carry future follower growth. A no-snapshot-follower ablation is reported alongside the main warm-lift benchmark in `evaluation_report_v5_exp.json`.
- **YouTube India prior-video snapshot ordering:** Historical `INvideos.csv` records each video's *earliest trending snapshot* (`trending_dt`). When two videos from the same channel are published closely together, the earlier video's `trending_dt` can fall slightly after the later video's `publish_dt`. Exact inversion frequency is recorded in `evaluation_report_v5_exp.json`.
- **Selection bias:** `INvideos.csv` contains only trending Indian videos from `2017–2018`, not non-trending baseline uploads.

---

## Contract 2 — `post_publication_nowcasting`
**Intended use:** Monitoring, re-forecasting, or nowcasting an **already-published** video at an observed post age (e.g., Wave-1 live check-in).

### Additional Observation-Snapshot Features Permitted Here Only
- `log_age_hours` — elapsed time between `publish_dt` and observation `trending_dt` (not known pre-publish unless conditioned as a target horizon).
- `ratings_disabled` — observed at snapshot time; strongly proxies `target_log_likes == 0` (`corr = -0.5487`, mean `log_likes = 0.0` when disabled vs. `7.4805` when enabled).
- `comments_disabled` — observed at snapshot time; toggleable after publish.

### Model Interpretation Rule
- Never quote `post_publication_nowcasting` accuracy (especially `youtube_india_likes_nowcast` using `ratings_disabled`) as **pre-campaign** prediction accuracy.
- Always label which contract (`pre_campaign` vs. `post_publication_nowcast`) produced a reported metric.

---

## Cold-Start Routing Contract (Instagram Primary `influencer-intel-v5-exp`)
| History Regime | Condition | Model Routed | Conformal Interval Source |
| :--- | :--- | :--- | :--- |
| Regime 0 — Cold-Start | `prior_post_count == 0` | `Ridge` metadata-only | Independent `cal` absolute residual quantile |
| Regime 1 — Early History | `1 <= prior_post_count < K` (`K=10` default; `{5,10,20}` validated on `val`) | `CatBoost` historical lift | Independent `cal` regime-conditional CQR |
| Regime 2 — Sufficient History | `prior_post_count >= K` | Convex-stacked `Ridge + CatBoost + LightGBM + HistGBR` lift | Independent `cal` regime-conditional CQR |
| Fallback | Legacy / missing contract | Existing `influencer-intel-v4` untouched | v4 Mondrian CQR |
