# SpendWise Curated Indian Creator Dataset Schema

**Machine-readable schema:** [creator_dataset.schema.json](file:///d:/Projects/spendwise-iitg/ml/data/curated/creator_dataset.schema.json)  
**Runtime pool file:** [indian_creators_curated.json](file:///d:/Projects/spendwise-iitg/ml/data/curated/indian_creators_curated.json)

## Hard Governance Rules
1. **Strict separation from ML training:** This dataset exists **only** for curated demo/product recommendations. No training script reads this file.
2. **No historical substitution:** `ml/data/raw/youtube_india/INvideos.csv` (2017–2018) is **never** presented as current YouTube creator candidates. When `indian_creators_curated.json` has no matching creators for a requested platform, SpendWise explicitly returns `platform_coverage[plat].status = "insufficient_coverage"`.
3. **Approved acquisition only:** Populate YouTube entries strictly via the official **YouTube Data API v3** or manually verified public channel pages; populate Instagram entries strictly via **approved API access** or manually verified public sources. No unauthorised scraping.
4. **Zero fabrication:** Leave unavailable fields (`views`, `likes`, `comments`, `followers_or_subscribers`) as `null`. Never attach historical metrics to current creator names.
5. **India-first, zero TikTok:** Only `instagram` and `youtube_india` are accepted by `validate_curated_creator_record`.

## Required Fields Per Creator Record
| Field | Type | Requirement |
| :--- | :--- | :--- |
| `creator_name` | `string` | Public creator/channel name |
| `platform` | `"instagram" \| "youtube_india"` | Canonical platform ID |
| `verified_handle` | `string` | Official handle (e.g., `@handle`) |
| `profile_url` | `string` (`https://`) | Verifiable channel/profile URL |
| `category` | `string` | Content niche (e.g., `skincare`, `beauty`, `tech`) |
| `language` | `string` | Primary content language (e.g., `en`, `hi`, `ta`, `en/hi`) |
| `country_evidence` | `string` | Evidence linking creator to India (e.g., channel country `IN`, Hindi/regional content, Indian brand location) |
| `followers_or_subscribers` | `int \| null` | Public count at `observation_timestamp`, or `null` if unavailable |
| `recent_content` | `array` (min 1) | Verifiable URLs, `published_at_utc`, and available `views`/`likes`/`comments` |
| `metrics` | `object` | `avg_views`, `avg_likes`, `avg_comments`, `sample_post_count` (`null` when unavailable) |
| `data_source` | `string` | Exact provenance (e.g., `YouTube Data API v3` or `Manual public profile check`) |
| `observation_timestamp` | `ISO-8601 UTC` | Exact UTC timestamp when metrics were observed |

## Optional `pricing` Block
See [data-provenance-and-pricing.md](file:///d:/Projects/spendwise-iitg/docs/data-provenance-and-pricing.md) for `estimated_fee_inr`, `fee_min_inr`, `fee_max_inr`, `fee_type`, `fee_source`, and `fee_confidence`. When omitted, SpendWise attaches an unverified `internal_heuristic_estimate` (`fee_confidence = "low"`).
