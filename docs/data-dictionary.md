# Data Dictionary & Provenance — SpendWise (India-First, Zero TikTok)

All training data comes from **permitted, public, open-license sources**. Creator names and handles are masked to neutral IDs (`Creator A`, `Creator B`, ...) across all UI screens, API outputs, and reports. **No TikTok data is used anywhere in this repository.**

---

## 1. Instagram Primary Posts (`Zenodo 18965670`)
- **Source:** Zenodo Record `18965670` (*Grammy-awarded music artists Instagram dataset for engagement research*)
- **License:** CC-BY-4.0
- **Coverage:** `34,811` posts across `309` already-anonymised creators (`user001`–`user309`), `2023-02-06` to `2024-02-04` UTC (`15,198` video/Reels, `19,613` image/carousel).
- **Key Fields:** `post_time`, `user`, `followers` *(snapshot)*, `video`, `carousel`, `post_images`, `length_caption`, `number_hashtags`, `likes`, `comments`.
- **Used By:** Influencer Intel v4 (`instagram_likes`, `instagram_comments`) & 9-scenario rolling Time Machine backtests.
- **Disclosure:** `followers` is a collection-time snapshot rather than exact historical followers at each post timestamp; sample skews toward larger artists.

## 2. Instagram Sponsored & Unsponsored Posts (`Zenodo 5082114`)
- **Source:** Zenodo Record `5082114` (*Sponsored and Unsponsored Posts on Instagram*)
- **License:** CC-BY-4.0
- **Coverage:** `57,840` clean posts (`50.71%` sponsored) across `39,880` creators (`57,483` with positive followers used for Auditor tier baselines).
- **Key Fields:** `user_id`, `user_followers` *(snapshot)*, `likes`, `comments`, `id` (monotonic proxy order), `is_sponsored`.
- **Used By:** Influencer Intel v4 (`instagram_sponsored_likes`, `instagram_sponsored_comments`) for `<100k` sponsored IG creators, and Campaign Auditor v3 follower-tier percentile/MAD baselines + Isolation Forest.

## 3. Instagram Follower Growth Panel (`FastSocialCo/instagram-top-accounts`)
- **Source:** https://github.com/FastSocialCo/instagram-top-accounts
- **License:** CC-BY-4.0
- **Coverage:** `85,865` raw daily readings (`12,363` accounts, `2026-09-25` to `2027-01-01`); `63,241` valid 14-day growth panel rows across `2,339` accounts (`6,252` India rows / `155` Indian accounts).
- **Key Fields:** `date`, `followers`, `category`, `country`, `type` *(usernames & display names dropped/factorized prior to training)*.
- **Used By:** Influencer Intel v4 (`instagram_follower_growth_2027`).

## 4. YouTube Trending India (`INvideos.csv`)
- **Source:** Public YouTube Trending India archive (`SarthakS0607/youtube-trending-eda`)
- **Coverage:** `37,352` raw rows deduplicated to `16,307` unique Indian videos across `1,422` channels (`2017-05-27` to `2018-06-13` UTC).
- **Key Fields:** `video_id`, `publish_time`, `trending_date`, `category_id`, `tags`, `title` (length/Indic-script indicator), `description`, `views`, `likes`, `comment_count`, `comments_disabled`, `ratings_disabled`.
- **Used By:** Influencer Intel v4 (`youtube_india_views`, `youtube_india_likes`) & 9-scenario rolling Time Machine backtests.
- **Disclosure:** Historical 2017–2018 trending sample skews toward high-reach channels.

## 5. YouTube Shorts 2025–2026 (`mxmprhd/youtube-shorts-dataset`)
- **Source:** https://huggingface.co/datasets/mxmprhd/youtube-shorts-dataset
- **License:** CC-BY-4.0
- **Coverage:** `1,077` vertical 9:16 YouTube Shorts across `48` channels (`2019-09-26` to `2026-08-18`).
- **Key Fields:** `upload_date`, `duration_s`, `fps`, `view_count`, `like_count`, `category`, `title`.
- **Used By:** Influencer Intel v4 (`youtube_shorts_2026_views`).

## 6. Facebook Cosmetics & Brand Pages (UCI ML Repository)
- **Source 1:** UCI `Facebook Live Sellers` (`Live_20210128.csv`, CC-BY-4.0) — `7,050` fashion/cosmetics posts (`2012-07-15` to `2018-06-13`).
- **Source 2:** UCI `Facebook Metrics` (`dataset_Facebook.csv`, CC-BY-4.0) — `499` valid cosmetic-brand posts (`139` paid / `360` organic) used solely for empirical Paid vs. Organic lift (`1.455×` reach, `1.35×` interactions).
- **Used By:** Influencer Intel v4 (`facebook_reactions`, `facebook_shares`).

## 7. Topic Demand Time Series (Wikimedia Pageviews API)
- **Source:** https://wikimedia.org/api/rest_v1/metrics/pageviews/
- **License:** CC0 (Public Domain)
- **Coverage:** `32,830` weekly rows across `70` active topics (`60` EN + `10` Hindi `hi.wikipedia`, `2018-01` to `2026-12-27`, `469` weeks each) covering Indian skincare, beauty, ethnic wear, fitness, food, tech, and festivals, plus moving Indian lunar festival dates (Diwali, Holi, Navaratri, 2018–2027).
- **Used By:** Trend Scout v3 (`1w`/`4w`/`8w` forecasting + thin-history muting).
- **Disclosure:** Public demand proxy, not private Instagram hashtag volume.

## 8. Instagram Automated & Fake Accounts (`InstaFake`)
- **Source:** `fcakyon/instafake-dataset` (arXiv:1910.03090)
- **Coverage:** `automated-v1.0` (`1,400` accounts: `700` automated / `700` organic with per-post engagement & upload timestamps) + `fake-v1.0` (`1,194` accounts: `200` fake / `994` real).
- **Used By:** Campaign Auditor v3 (calibrated ensemble + scale-invariant behavioral ablation).
- **Disclosure:** 2018–2019 Instagram API profile snapshot; outputs represent verification checks, never accusations of fraud.

## 9. Sanity Benchmark Only (`Dexfluence Indian Creator Index`)
- **Source:** `Shikha180224/dexfluence-indian-creator-index` (CC-BY-4.0, `2026-06-05`).
- **Filtering:** All TikTok rows and constant `0.0` `fake_followers_pct` column excluded; **not used as a training target**. Only the `45` Indian Instagram mega-creator ER statistics (`median 3.04%`, `mean 3.87%`) are cited as a reference benchmark.

## 10. Simulated Fields (Transparently Labeled)
- Candidate creator fee cards in INR (`lean -25%`, `standard`, `premium +30%`)
- Brand briefs & Wave-2 optional slot reservation
- Joint Monte Carlo campaign totals (`2,000` draws)
