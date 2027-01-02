# SpendWise Curated Indian Creator Verification & Prediction-Readiness Report

**Observed Date (UTC):** `2027-01-02`  
**Runtime Dataset:** [indian_creators_curated.json](file:///d:/Projects/spendwise-iitg/ml/data/curated/indian_creators_curated.json)  
**Schema:** [creator_dataset.schema.json](file:///d:/Projects/spendwise-iitg/ml/data/curated/creator_dataset.schema.json)  
**Purpose:** `curated_demo_creator_pool_only_not_for_training` (strictly separated from historical ML datasets; NEVER ingested into training)

---

## 1. Executive Summary & Target Shortfall

| Platform | Target | Schema-Complete in `indian_creators_curated.json` | Identity-Researched Only (Report Table) | Primary Acquisition Method |
| :--- | ---: | ---: | ---: | :--- |
| **YouTube India (`youtube_india`)** | 15 | **15** ✅ | 3 verified backups + 1 likes-hidden alternate | Public YouTube HTML (`aboutChannelViewModel`) + official YouTube Atom RSS feed + public watch pages *(no YouTube Data API v3 key configured)* |
| **Instagram (`instagram`)** | 15 | **0** *(shortfall: 15)* | **15** real Indian profiles documented below | Public web research (`search_web`) citing third-party tracker/media pages *(no Meta/Instagram Graph API token; Chrome DevTools unavailable; zero unauthorized scraping)* |
| **Total** | **30** | **15** | **15 IG identity-only** | Zero fabricated URLs, timestamps, or post metrics |

**Why Instagram is `0/15` inside `indian_creators_curated.json`:**  
`creator_dataset.schema.json` requires `recent_content` (`minItems: 1`) with verified `https://` post/Reel URLs and ISO-8601 `published_at_utc` timestamps. Without an approved **Meta/Instagram Graph API** token or an interactive browser session (Chrome remote debugging is disabled on this host), and strictly refusing unauthorized `instagram.com` scraping or fabricated post entries, **zero** Instagram creators are written into `indian_creators_curated.json`. During Instagram campaigns, the backend transparently falls back to `simulated_indian_creators.csv`, explicitly flagged `metrics_classification = "simulated_or_estimated"`, `observation_timestamp = null`, and `is_verified_public = false`.

---

## 2. Verified YouTube India Creators (`15 / 15` in `indian_creators_curated.json`)

- **Niche coverage:** Technology (`2`), Gaming (`1`), Education (`1`), Finance (`1`), Entertainment/Comedy (`2`), Lifestyle (`1`), Food (`1`), Travel (`2`), Fitness (`2`), Beauty/Skincare (`2`) — **all 10 requested categories + Beauty/Skincare**.
- **Language diversity:** `en`, `hi`, `hi/en`, `en/hi`, **`ml` (Malayalam)**.
- **Size diversity:** `159,000` (`micro_to_mid`) → `26,500,000` (`mega`).
- **Country verification:** `14/15` report `country="India"` directly inside YouTube's `aboutChannelViewModel`; `@skinfiniti` is verified via Dr. Jaishree Sharad's Mumbai/Navi Mumbai clinic ([jaishreesharad.com](https://jaishreesharad.com/)).
- **Video-level metrics:** 5 newest uploads per creator (`75` total verified `watch?v=` URLs from official YouTube Atom RSS + public watch pages). Missing counts (2 videos without extracted comment panel counts: `BeastBoyShub` and `SaketGokhaleVlogs`) are stored as `null`.
- **Verification classification:** `metrics_classification = "verified_public_metrics"`, `verification_status = "verified_public_non_api"` (explicitly distinguished from official YouTube Data API v3!).

| # | Creator / Handle | Subs (Tier) | Category (`cat_id`) | Lang | Avg Views (5 videos) | Avg Likes (5 videos) | Heuristic Fee Midpoint `[Min–Max]` (INR)* | Readiness | Source URLs |
| ---: | :--- | ---: | :--- | :--- | ---: | ---: | ---: | :--- | :--- |
| 1 | **Skinfiniti with Dr. Jaishree Sharad** (`@skinfiniti`) | 159,000 (`micro_to_mid`) | skincare beauty (`26`) | `en` | 29,484.2 | 680.4 | ₹15,000 `[₹11,000–₹20,000]` | `prediction_ready` | [Channel](https://www.youtube.com/@skinfiniti) · [About](https://www.youtube.com/@skinfiniti/about) · [Clinic](https://jaishreesharad.com/) |
| 2 | **Milan Thomas** (`@milanthomas`) | 300,000 (`mid`) | tech gadgets (`28`) | `ml` | 21,648.8 | 253.0 | ₹15,000 `[₹11,000–₹20,000]` | `prediction_ready` | [Channel](https://www.youtube.com/@milanthomas) · [About](https://www.youtube.com/@milanthomas/about) |
| 3 | **CHHAVI** (`@CHHAViiVERMA`) | 557,000 (`mid`) | lifestyle skincare beauty (`22`) | `hi/en` | 603,654.4 | 15,714.8 | ₹90,000 `[₹68,000–₹1,22,000]` | `prediction_ready` | [Channel](https://www.youtube.com/@CHHAViiVERMA) · [About](https://www.youtube.com/@CHHAViiVERMA/about) |
| 4 | **visa2explore** (`@visa2explore`) | 2,080,000 (`large`) | travel food (`19`) | `en/hi` | 738,488.6 | 5,381.0 | ₹1,05,000 `[₹79,000–₹1,42,000]` | `prediction_ready` | [Channel](https://www.youtube.com/@Visa2Explore) · [About](https://www.youtube.com/@Visa2Explore/about) |
| 5 | **Saket Gokhale** (`@SaketGokhaleVlogs`) | 2,190,000 (`large`) | fitness wellness (`22`) | `en/hi` | 151,612.6 | 4,349.8 | ₹30,000 `[₹22,000–₹40,000]` | `prediction_ready` | [Channel](https://www.youtube.com/@SaketGokhaleVlogs) · [About](https://www.youtube.com/@SaketGokhaleVlogs/about) |
| 6 | **Passenger Paramvir** (`@PassengerParamvir`) | 2,980,000 (`large`) | travel lifestyle (`19`) | `en/hi` | 2,138,640.4 | 32,512.8 | ₹2,40,000 `[₹1,80,000–₹3,24,000]` | `prediction_ready` | [Channel](https://www.youtube.com/@PassengerParamvir) · [About](https://www.youtube.com/@PassengerParamvir/about) |
| 7 | **Dr. Aanchal MD** (`@DrAanchalMD`) | 3,510,000 (`large`) | skincare beauty (`27`) | `en` | 44,994.4 | 806.2 | ₹15,000 `[₹11,000–₹20,000]` | `prediction_ready` | [Channel](https://www.youtube.com/@DrAanchalMD) · [About](https://www.youtube.com/@DrAanchalMD/about) |
| 8 | **Gyan Therapy** (`@GyanTherapy`) | 4,270,000 (`large`) | tech gadgets (`28`) | `hi` | 597,337.6 | 13,551.2 | ₹90,000 `[₹68,000–₹1,22,000]` | `prediction_ready` | [Channel](https://www.youtube.com/@GyanTherapy) · [About](https://www.youtube.com/@GyanTherapy/about) |
| 9 | **CA Rachana Phadke Ranade** (`@CARachanaRanade`) | 5,430,000 (`mega`) | finance education (`27`) | `en` | 49,489.0 | 395.0 | ₹15,000 `[₹11,000–₹20,000]` | `prediction_ready` | [Channel](https://www.youtube.com/@CARachanaRanade) · [About](https://www.youtube.com/@CARachanaRanade/about) |
| 10 | **Think School** (`@ThinkSchool`) | 6,670,000 (`mega`) | education business (`27`) | `en` | 1,102,654.2 | 8,108.8 | ₹1,45,000 `[₹1,09,000–₹1,96,000]` | `prediction_ready` | [Channel](https://www.youtube.com/@ThinkSchool) · [About](https://www.youtube.com/@ThinkSchool/about) |
| 11 | **BeastBoyShub** (`@BeastBoyShub`) | 7,280,000 (`mega`) | gaming entertainment (`20`) | `hi/en` | 456,105.4 | 15,666.4 | ₹75,000 `[₹56,000–₹1,01,000]` | `prediction_ready` | [Channel](https://www.youtube.com/@BeastBoyShub) · [About](https://www.youtube.com/@BeastBoyShub/about) |
| 12 | **Fit Tuber** (`@FitTuber`) | 8,260,000 (`mega`) | fitness wellness skincare (`26`) | `hi/en` | 1,078,692.0 | 11,326.2 | ₹1,40,000 `[₹1,05,000–₹1,89,000]` | `prediction_ready` | [Channel](https://www.youtube.com/@FitTuber) · [About](https://www.youtube.com/@FitTuber/about) |
| 13 | **Slayy Point** (`@SlayyPointOfficial`) | 10,700,000 (`mega`) | comedy entertainment (`23`) | `hi/en` | 9,553,737.4 | 156,259.6 | ₹7,80,000 `[₹5,85,000–₹10,53,000]` | `prediction_ready` | [Channel](https://www.youtube.com/@SlayyPointOfficial) · [About](https://www.youtube.com/@SlayyPointOfficial/about) |
| 14 | **Kabita's Kitchen** (`@KabitasKitchen`) | 14,600,000 (`mega`) | food beverage (`26`) | `hi` | 157,762.0 | 951.4 | ₹30,000 `[₹22,000–₹40,000]` | `prediction_ready` | [Channel](https://www.youtube.com/@KabitasKitchen) · [About](https://www.youtube.com/@KabitasKitchen/about) |
| 15 | **BB Ki Vines** (`@BBKiVines`) | 26,500,000 (`mega`) | comedy entertainment (`24`) | `hi` | 770,163.0 | 28,912.4 | ₹1,10,000 `[₹82,000–₹1,48,000]` | `prediction_ready` | [Channel](https://www.youtube.com/@BBKiVines) · [About](https://www.youtube.com/@BBKiVines/about) |

*\*All fees are `fee_type = "internal_heuristic_estimate"`, `is_verified_quote = false`, `fee_confidence = "low"` (`2.8 * avg_views^0.78`, ₹15,000 minimum floor, rounded to ₹5,000; range `0.75x–1.35x`). They are unverified planning assumptions, NOT creator asking prices. Brand-new uploads (e.g., `BeastBoyShub` video uploaded ~10 min prior with 5,751 views) are retained unaltered and noted inside `metrics.aggregation_note`.*

*(Each creator's exact official Atom RSS URL `https://www.youtube.com/feeds/videos.xml?channel_id=<id>` and all 5 video `content_url`s + ISO timestamps are stored directly in `indian_creators_curated.json`.)*

---

## 3. Identity-Researched Indian Instagram Profiles (`15 / 15` — NOT in JSON Yet)

**Status:** Excluded from `indian_creators_curated.json` because post-level `recent_content` URLs, ISO publication timestamps, and Reel/post views, likes, and comments cannot be verified without an approved **Meta/Instagram Graph API** token or manual authenticated review. Follower figures below are **third-party web-reported approximations** (NOT official API metrics; `is_verified_public = false`).

| # | Creator | Handle | Category | Approx. Followers (Web-Reported) | Source Evidence (Third-Party / Cross-Platform) | Prediction Readiness |
| ---: | :--- | :--- | :--- | ---: | :--- | :--- |
| 1 | **Chhavi Verma** | `@unfiltered_anshuma` | Lifestyle / Skincare | ~10.1K–10.2K (`nano`) | Linked directly from verified YouTube bio `@CHHAViiVERMA`; Digital Berries / InfluencersBazaar | `insufficient_data` (no post history) |
| 2 | **Shivya Nath** | `@shivya` | Travel | ~135K–138K (`micro`) | Vexo / Feedspot (`instagram.com/shivya/`) | `insufficient_data` (no post history) |
| 3 | **Jovita George** | `@mrjovitageorge` | Beauty / Skincare | ~160K (`micro`) | Digital Berries | `insufficient_data` (no post history) |
| 4 | **Ashish Rana** | `@grw_ashish` | Fitness / Tech / Lifestyle | ~310K–360K (`mid`) | Grynow / MarkMyAd (Chandigarh, India) | `insufficient_data` (no post history) |
| 5 | **Sharanya Iyer (Truly Nomadly)** | `@trulynomadly` | Travel | ~513K–515K (`mid`) | Digital Berries / Vexo (`instagram.com/trulynomadly/`) | `insufficient_data` (no post history) |
| 6 | **Dr. Aanchal Panth** | `@dr.aanchal.md` | Beauty / Skincare | ~730K (`mid`) | Qoruz | `insufficient_data` (no post history) |
| 7 | **Savi & Vid (Bruised Passports)** | `@bruisedpassports` | Travel | ~1.2M (`large`) | SocialHipper | `insufficient_data` (no post history) |
| 8 | **CA Rachana Ranade** | `@ca_rachanaranade` | Finance / Education | ~1.2M (`large`) | GetReelax / Vexo (`instagram.com/ca_rachanaranade/`) | `insufficient_data` (no post history) |
| 9 | **Masoom Minawala Mehta** | `@masoomminawala` | Fashion / Luxury | ~1.4M (`large`) | SocialHipper | `insufficient_data` (no post history) |
| 10 | **Kritika Khurana (That Boho Girl)** | `@thatbohogirl` | Fashion / Lifestyle | ~1.8M–2.0M (`large`) | SocialPur / Vexo | `insufficient_data` (no post history) |
| 11 | **Arun Prabhudesai (Trakin Tech)** | `@trakintech` | Technology | ~1.9M (`large`) | TryKlint / HypeAuditor | `insufficient_data` (no post history) |
| 12 | **Komal Pandey** | `@komalpandeyofficial` | Fashion | ~1.9M–2.1M (`large`) | SocialPur / Imginn | `insufficient_data` (no post history) |
| 13 | **Saket Gokhale** | `@saketgokhale` | Fitness | ~2.46M–2.5M (`large`) | HypeAuditor / Qoruz *(fitness coach, Pune — NOT MP Saket Gokhale)* | `insufficient_data` (no post history) |
| 14 | **Sharan Hegde** | `@financewithsharan` | Finance / Education | ~2.9M (`large`) | SocialHipper | `insufficient_data` (no post history) |
| 15 | **Ankur Warikoo** | `@ankurwarikoo` | Education / Finance | ~4.1M (`mega`) | Verified official handle (`youtube.com` / ViralSpot) *(earlier `@warikoo` corrected)* | `insufficient_data` (no post history) |

*(Additional verified mega IG alternates from search: `@shivesh17` food/baking ~3.8M, `@techburner` tech ~4.2M–4.3M, `@kushakapila` comedy ~4.4M, `@ranveer.brar` food ~4.6M–4.7M, `@techplusgadgets` tech ~5.1M–5.2M, `@nagmamirajkar` fashion/entertainment ~8M. All share the same post-level verification gap until Meta Graph API access is available.)*

---

## 4. Creators Rejected, Unverified, or Held as Backups

| Handle / Name | Platform | Status | Reason |
| :--- | :--- | :--- | :--- |
| `@stylsee_priyaa` | YouTube | **Rejected** | Returned HTTP `404` on `https://www.youtube.com/@stylsee_priyaa` |
| `@JovitaGeorge` | YouTube | **Rejected (squatter/mismatch)** | Public `aboutChannelViewModel` showed only **`3 subscribers`**, `0` RSS videos, `country=None` |
| `@foodie_bahu` | YouTube | **Rejected (handle mismatch)** | Third-party sites claimed 250K+ subscribers, but YouTube `aboutChannelViewModel` returned **`61 subscribers`** (`desi@foodievibes🙏😜`), `country=None`, no comments |
| `@corallista` | YouTube | **Excluded** | Bio explicitly states `UK-based Beauty Content Creator/YouTuber` (wanted strictly India-based creators) |
| `@RanveerBrar` | YouTube | **Backup (`limited_features`)** | Verified Indian channel (`9.09M` subs, `country=India`, 5 videos), but **like counts were hidden/unavailable** (`likes=[None, None, None, None, None]`); excluded from the 15-channel `prediction_ready` set |
| `@TechnicalGuruji` (23.7M), `@TechBar` (5.81M), `@LabourLawAdvisor` (5.49M) | YouTube | **Verified backups** | Valid `country=India` channels with 5 verified videos (`likes` + `comments`); omitted only to maintain niche/tier balance inside the 15-channel target |
| `@dr.sthitapragnya`, `@drkuntal`, `@glowbydrvaishali` | Instagram | **Unverified** | Zero exact indexed matches via `search_web` |

---

## 5. Prediction-Readiness Summary

- **YouTube India (`15/15` `prediction_ready`):** Every curated channel has `5/5` recent videos with verified `views` and `likes`, `category_id`, and `country_evidence`, compatible with `youtube_india_views` / `youtube_india_likes` (`v4` and `v5-exp` pre-campaign heads).
  - **Model caveats preserved:** `INvideos.csv` training data reflects 2017–2018 trending videos (not 2026–2027 normal uploads); Campaign Auditor supervised heads are Instagram-only, so YouTube channels receive `audit.status = "insufficient_data"`, `risk_level = "unknown"` (no fabricated fraud/trust score).
  - **Zero cross-platform misuse:** YouTube creators are never passed into Instagram heads; Instagram creators are never passed into YouTube heads (note: `influencer-intel-v4` internally calls `youtube_india_views` as a Reel-views proxy during Instagram scoring — documented earlier and preserved untouched under scope restrictions).
- **Instagram (`15/15` identity-only → `insufficient_data` for curated JSON):** Missing verified post-level URLs, timestamps, likes, comments, and Reel views; cold-start predictions without verified post history require Regime 0 Ridge metadata routing (`v5-exp`) or `limited_features`, never fabricated history.

---

## 6. Pricing Transparency & Max-Fee Budget Check

- **Fix applied:** [allocator.py](file:///d:/Projects/spendwise-iitg/backend/app/optimizer/allocator.py#L318-L343) now emits:
  - `estimated_fee_range_total.max_fee_exceeds_budget` (`bool`)
  - `estimated_fee_range_total.max_fee_overage_inr` (`float`)
  - `fee_transparency_summary.max_fee_exceeds_budget` (`bool`)
  - Explicit `WARNING: Upper-bound fee scenario (...) exceeds campaign budget (...) — verify actual quotes before booking.` inside `fee_transparency_summary.pricing_note` whenever `fee_max_inr` sum exceeds `budget`.
- **Zero verified creator quotes exist** (`verified_quote_count = 0`). All fees are disclosed as `internal_heuristic_estimate` (`fee_confidence = "low"`, `is_verified_quote = false`).

---

## 7. Data Quality Verification Checklist (10 / 10)

1. `15` verified YouTube India creators populated; `0` schema-complete Instagram creators populated (**honest shortfall of 15 reported; 15 identity-only profiles documented above**).
2. All 15 YouTube `profile_url`s returned HTTP `200`, matching `channel_id`, `aboutChannelViewModel`, and `5` real `watch?v=` URLs each.
3. Zero duplicate `(platform, verified_handle)` entries.
4. Zero invented names, URLs, subscriber counts, post IDs, dates, views, likes, comments, demographics, or asking prices.
5. Every populated record carries `source_urls`, `data_source`, and `observation_timestamp` (`2027-01-02T12:44:10Z` / `2027-01-02T12:48:55Z`).
6. Every record carries `metrics_classification = "verified_public_metrics"` and `verification_status = "verified_public_non_api"`.
7. All 15 records pass `validate_curated_creator_record()` and strict checks mirroring [creator_dataset.schema.json](file:///d:/Projects/spendwise-iitg/ml/data/curated/creator_dataset.schema.json) *(note: `jsonschema` package is not installed in `.venv`, so checks ran via custom Python assertions matching required fields, types, enums, and patterns)*.
8. Zero `INvideos.csv` records exist in `indian_creators_curated.json` or runtime YouTube recommendations.
9. No ML training script references `ml/data/curated/indian_creators_curated.json`.
10. Live backend loads all 15 curated YouTube creators cleanly with updated `pytest` test coverage.

---

## 8. Test & Live HTTP Verification Results

### `pytest -v`
- Command: `.\.venv\Scripts\python.exe -m pytest -v`
- Result: **`16 passed in 24.19s`** (updated [test_provenance_and_fees.py](file:///d:/Projects/spendwise-iitg/tests/test_provenance_and_fees.py) so `tmp_path` still verifies empty-pool returns `[]` with zero `INvideos.csv` fallback, AND verifies the populated 15-creator curated YouTube pool + `max_fee_exceeds_budget` disclosure).

### Live HTTP Suite (`http://127.0.0.1:8000` — restarted `uvicorn`)

| Test Scenario | Endpoint | HTTP | Candidates / Selected | Budget / Allocated (Midpoint) | Fee Range `[Min–Max]` | `max_fee_exceeds_budget` | Provenance Counts | Live Grounding Note |
| :--- | :--- | ---: | :--- | :--- | :--- | :--- | :--- | :--- |
| **1. Instagram-only** | `POST /api/goal-plan` | `200` | `30` / `26` | `₹10,00,000` / `₹5,14,000` | `₹3,86,000–₹6,96,000` | `false` | `0` verified, `30` simulated, `30` missing ts | Deterministic fallback (discloses unverified estimated fees) |
| **2. YouTube-only (`v5-exp`)** | `POST /api/goal-plan` | `200` | `15` / `12` | `₹10,00,000` / `₹9,95,000` | `₹7,45,000–₹13,42,000` | **`true` (+₹3,42,000)** | **`15` verified**, `0` historical, `0` simulated | Live Gemini: cites `4,643,545` YT views, `73,212` YT likes, unverified estimated fees, and `₹13,42,000` upper bound |
| **3. Combined IG + YT (`v4`)** | `POST /api/goal-plan` | `200` | `30 IG + 15 YT` / `16 IG + 9 YT` | `₹10,00,000` / `₹10,00,000` | `₹7,50,000–₹13,51,000` | **`true` (+₹3,51,000)** | **`15` verified**, `0` historical, `30` simulated, `30` missing ts | Live Gemini: separates `17,583` IG likes, `64,676` YT likes, `5,016,808` YT views; flags unverified heuristic fees & `+₹3,51,000` overage + simulated metrics check |
| **4. Tight budget (₹50K) + cold-start IG + expensive YT** | `POST /api/plan` | `200` | `3` / `2` (`test_ig_limited`, `test_yt_verified_small`) | `₹50,000` / `₹35,000` | `₹26,000–₹47,000` | `false` | caller-supplied | Rejects `test_yt_too_expensive` (`₹7,80,000 > ₹50,000`); YT audit = `insufficient_data`; IG input quality = `partial` |

**One small wording caveat observed in Test 2's live Gemini output:** Gemini wrote *"These simulated selections"* when referring to the 12 curated YouTube picks (the creator metrics are verified public; the **fees** and **predictions** are simulated/estimated). All numbers, platform labels, and overage warnings were 100% accurate.

---

## 9. Files Created / Modified
- **Populated:** [indian_creators_curated.json](file:///d:/Projects/spendwise-iitg/ml/data/curated/indian_creators_curated.json) (15 verified public Indian YouTube creators; `creators` strictly validated)
- **Edited (minimal pricing disclosure):** [allocator.py](file:///d:/Projects/spendwise-iitg/backend/app/optimizer/allocator.py) (`max_fee_exceeds_budget`, `max_fee_overage_inr`, warning in `pricing_note`)
- **Edited (test alignment):** [test_provenance_and_fees.py](file:///d:/Projects/spendwise-iitg/tests/test_provenance_and_fees.py)
- **Created:** [curated_creators_verification_report.md](file:///d:/Projects/spendwise-iitg/ml/reports/curated_creators_verification_report.md)
- **Untouched:** All ML models/artifacts, Trend Scout, Campaign Auditor, historical datasets (`INvideos.csv`, etc.), and `frontend/`.
