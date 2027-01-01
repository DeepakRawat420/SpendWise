# Model Card — SpendWise Influencer Intel (`influencer-intel-v2` & `v1`)

## `influencer-intel-v2` (Default)
Trained on `57,902` timestamped Instagram posts (`871` creators, `864` with ≥ 2 posts, `2013-06-24` to `2019-05-07` UTC) extracted from `json_files.zip` and matched by `owner.id` to Zenodo `user_followers`. Includes `taken_at_timestamp` chronological splits, `time_since_last_post_hours`, `posting_frequency_30d`, caption/hashtag/mention counts, `is_carousel`, `is_ad`, and strictly past-only creator history.

### `v2` Chronological Test Evaluation

| Task | Selected Model | `log_MAE` | `log_RMSE` | `log_R²` | Count `Median AE` | 80% Interval Coverage |
| --- | --- | ---: | ---: | ---: | ---: | ---: |
| `zenodo_likes` | `catboost` | `0.3615` | `0.5228` | `0.8754` | `172.86` | `77.55%` |
| `zenodo_comments` | `hist_gradient_boosting` | `0.5205` | `0.7186` | `0.7236` | `11.98` | `79.53%` |

- **Limitation**: `user_followers` is a creator-level snapshot from Zenodo rather than exact follower count at each historical `taken_at_timestamp`; `json_files.zip` contains 0 video posts (`reels_views` is carried over from `v1`).

---

## `influencer-intel-v1` (Baseline Bundle)

## Overview
`influencer-intel-v1` is the initial Instagram post-performance prediction bundle for SPENDWISE. Because no single available dataset contains both `followers` + multi-post creator history and `views` + post metadata, the bundle trains specialized models on two non-overlapping datasets and routes inference transparently.

## Training Data & Provenance
1. **Zenodo Sponsored / Unsponsored Instagram Posts** (`sponsored_posts.csv`, `unsponsored_posts.csv`):
   - Raw: `58,204` rows (`29,425` sponsored, `28,779` unsponsored).
   - Cleaned: `57,840` rows (`364` null-follower rows dropped).
   - Chronological split by Instagram media `id` proxy: `40,488` train / `8,676` val / `8,676` test.
   - Targets: `log1p(likes)` and `log1p(comments)`.
2. **Bright Data Instagram Reels Sample** (`Instagram - Reels.csv`):
   - Cleaned: `1,000` rows (`60` rows with `-1` hidden likes converted to `NaN`).
   - Chronological split by `date_posted`: `700` train / `150` val / `150` test.
   - Target: `log1p(views)`.

## Chronological Test Evaluation

| Task | Selected Model | `log_MAE` | `log_RMSE` | `log_R²` | Count `MAE` | Count `Median AE` | 80% Interval Coverage | Baseline `log_RMSE` Improvement |
| --- | --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| `zenodo_likes` | `catboost` | `1.1666` | `1.5555` | `0.4028` | `166.72` | `17.31` | `71.50%` | `+6.72%` |
| `zenodo_comments` | `catboost` | `0.7449` | `0.9820` | `0.4391` | `11.77` | `1.31` | `70.11%` | `+7.78%` |
| `reels_views` | `linear_regression` | `3.1057` | `3.8250` | `-0.7793` | `8793.23` | `2263.61` | `44.67%` | `0.00%` |

## Key Limitations (Important)
- **Views model reliability (`reels_views`)**: `followers`, `following`, and `posts_count` are 100% null in `Instagram - Reels.csv`, and `976/987` creators have only 1 post. Without follower count or creator history, metadata/text alone yields `log_R² = -0.7793` on chronological test data. **Do not treat `predicted_views` as reliable until a follower-aware Reels dataset is provided.**
- **No post-age / scrape timestamp**: Neither dataset records when metrics were collected relative to publication time; targets represent snapshot engagement counts rather than fixed 7-day/30-day or lifetime totals.
- **Chronological proxy in Zenodo**: Zenodo lacks `date_posted`, so ordering uses Instagram's monotonic media `id`.
- **LightGBM on macOS**: `lightgbm` could not load without system `libomp`; `CatBoost`, `HistGradientBoosting`, `RandomForest`, and `Ridge` were evaluated.
