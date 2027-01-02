# SpendWise Data Provenance & Creator Fee Transparency

This document defines how SpendWise separates **historical ML datasets**, **curated current demo profiles**, **simulated planning catalogs**, and **pricing metadata** so no estimate or stale observation is ever presented as a verified current quote.

---

## 1. Data Source Categories

| Category | `metrics_classification` | Location / Example | Allowed Use |
| :--- | :--- | :--- | :--- |
| **Verified public metrics** | `verified_public_metrics` | `ml/data/curated/indian_creators_curated.json` *(currently empty until populated via official YouTube Data API v3 / approved Instagram API / verified manual research)* | Current curated demo recommendations with `profile_url`, `country_evidence`, `recent_content`, `data_source`, and `observation_timestamp`. **Never auto-added to ML training.** |
| **Historical dataset observations** | `historical_dataset_observation` | `ml/data/raw/youtube_india/INvideos.csv` (2017–2018), `zenodo_18965670` (2023–2024), `zenodo_5082114`, `reels_clean.csv` | ML training, offline evaluation, and historical diagnostics **only**. Excluded from default current YouTube creator recommendations. |
| **Simulated / estimated values** | `simulated_or_estimated` | `ml/data/raw/simulated_indian_creators.csv` (Instagram fallback catalog), heuristic INR fees, or caller-supplied metrics lacking verification metadata | Prototype planning demos and counterfactual simulations; explicitly marked `is_verified_public: false`. |

### Current Runtime State
- **Instagram default demo pool:** Prefers verified records from `indian_creators_curated.json` when present; otherwise serves `simulated_indian_creators.csv` explicitly labeled `metrics_classification = "simulated_or_estimated"`, `observation_timestamp = null`, and `data_age_note = "Simulated planning catalog — not verified current Instagram metrics."`
- **YouTube India default demo pool:** Reads **exclusively** from `indian_creators_curated.json`. Because that file is intentionally empty (`creators: []`) until populated via official APIs or manually researched verified sources, requesting YouTube without caller-supplied `override_creators` explicitly reports:
  `platform_coverage["youtube_india"].status = "insufficient_coverage"` (zero `INvideos.csv` substitution, zero fabricated channels).
- **Historical `INvideos.csv`:** Preserved untouched for `influencer_intel_v4` / `v5-exp` training and evaluation.

---

## 2. Creator Fee Transparency Schema

Every creator record, assessment, selected pick, and rejected entry carries:

| Field | Description |
| :--- | :--- |
| `estimated_fee_inr` | Single midpoint fee (INR) used internally by the MILP optimizer (`allocated_budget == estimated_fee_inr`). |
| `fee_min_inr` | Lower bound of the fee range (INR). |
| `fee_max_inr` | Upper bound of the fee range (INR). |
| `fee_type` | `"verified_creator_quote"` · `"licensed_third_party_pricing"` · `"internal_heuristic_estimate"`. |
| `fee_source` | Exact quote source, licensed provider name, or heuristic methodology label. |
| `fee_confidence` | `"high"` (verified quote) · `"medium"` (licensed pricing) · `"low"` (unverified internal heuristic). |
| `is_verified_quote` | `true` **only** when `fee_type == "verified_creator_quote"`. |

### Pricing Methodology (Unverified Internal Heuristic)
When neither a verified creator quote nor licensed third-party pricing is supplied, SpendWise computes a transparent planning assumption (never presented as an asking price):
- **Instagram (`estimate_simulated_fee_inr`):** `round_1000(0.82 * (1.65 * followers^0.84) + 0.18 * (4.2 * min(avg_likes, max(250, 0.06 * followers))^0.90))`, minimum `₹3,000`, multiplied by `price_preset` (`standard: 1.0`, `lean: 0.75`, `premium: 1.30`).
- **YouTube India (caller/curated fallback when pricing omitted):** `round_5000(2.8 * median_views^0.78)`, minimum `₹15,000`, multiplied by `price_preset`.
- **Display range around heuristic midpoint:** `fee_min_inr = round_1000(0.75 * estimated_fee_inr)` to `fee_max_inr = round_1000(1.35 * estimated_fee_inr)`.
- **Optimiser rule:** Uses `estimated_fee_inr` midpoint deterministically inside `LinearConstraint(costs, ub=budget)` and surfaces total `[min_inr, midpoint_inr, max_inr]` inside `decision.estimated_fee_range_total`.

---

## 3. Staleness & LLM Grounding Rules
- Any `observation_timestamp` older than **90 days** is flagged in `provenance.data_age_note` as stale; missing timestamps are flagged explicitly as unavailable/unverified.
- `llm_layer.py` injects `fee_transparency` and `data_provenance` into `compact_facts` and explicitly prohibits Gemini from calling heuristic estimates "confirmed quotes" / "asking prices" or calling historical/simulated metrics "current verified metrics".
