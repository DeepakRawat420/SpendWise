"""Agent 1: Trend Scout v2 for SpendWise (India-focused ML Topic Forecaster).

Loads the trained `ml/artifacts/trend_scout_v2.joblib` GBDT ensemble + Split CQR
80% interval forecaster (trained on 2018-2026 EN + Hindi Wikimedia Pageviews, CC0,
spanning Indian skincare, beauty, fashion, ethnic wear, fitness, food, tech, and
cultural/festival anchors).

Key guardrail (Conflict-Resolution Matrix):
- Automatically mutes the trend signal (`status = "muted_thin_history"`, `forecast = None`)
  whenever a campaign topic has thin historical density or no matching forecast series.
- Supplements forecasts with hashtag counts from `reels_clean.csv` when present.
"""

from __future__ import annotations

import json
import re
from collections import Counter
from functools import lru_cache
from pathlib import Path
from typing import Any

import joblib
import numpy as np
import pandas as pd

DEFAULT_TREND_ARTIFACT = Path("ml/artifacts/trend_scout_v3.joblib")
DEFAULT_REELS_CLEAN = Path("ml/data/processed/reels_clean.csv")
TREND_SCOUT_VERSION = "trend-scout-v3"

# India-market keyword synonyms mapping campaign briefs to tracked series
SYNONYM_MAP: dict[str, set[str]] = {
    "spf": {"sunscreen", "skincare"},
    "uv": {"sunscreen", "skincare"},
    "tan": {"sunscreen", "skincare"},
    "serum": {"retinol", "niacinamide", "hyaluronic acid", "vitamin c", "salicylic acid"},
    "pimple": {"acne", "salicylic acid", "neem"},
    "pimples": {"acne", "salicylic acid", "neem"},
    "glow": {"vitamin c", "turmeric", "skin care"},
    "haldi": {"turmeric"},
    "herbal": {"ayurveda", "neem", "aloe vera"},
    "saree": {"sari", "sari (hi)"},
    "ethnic": {"sari", "kurta", "lehenga"},
    "festive": {"diwali", "navaratri", "kurta", "sari", "lehenga"},
    "wedding": {"lehenga", "sari", "lipstick"},
    "makeup": {"cosmetics", "lipstick", "mascara", "foundation"},
    "gym": {"creatine", "whey protein", "athleisure"},
    "protein": {"whey protein", "creatine"},
    "tea": {"masala chai", "matcha", "bubble tea"},
    "coffee": {"cold brew coffee"},
    "earbuds": {"headphones"},
    "phone": {"smartphone"},
    "cricket": {"ipl cricket", "cricket (hi)"},
    "ipl": {"ipl cricket", "cricket (hi)"},
    "summer": {"sunscreen", "cold brew coffee", "monsoon"},
    "winter": {"moisturizer", "lip balm", "masala chai"},
    "college": {"acne", "sunscreen", "streetwear", "laptop", "bubble tea"},
}


@lru_cache(maxsize=2)
def load_trend_bundle(artifact_path: str = str(DEFAULT_TREND_ARTIFACT)) -> dict[str, Any] | None:
    path = Path(artifact_path)
    if not path.exists():
        return None
    return joblib.load(path)


def _parse_hashtags(val: Any) -> list[str]:
    if val is None or (isinstance(val, float) and np.isnan(val)):
        return []
    text = str(val).strip()
    if not text or text == "nan":
        return []
    try:
        parsed = json.loads(text)
        if isinstance(parsed, list):
            return [str(h).strip().lower().lstrip("#") for h in parsed if str(h).strip()]
    except (json.JSONDecodeError, TypeError):
        pass
    return [m.lower() for m in re.findall(r"#([A-Za-z0-9_]+)", text)]


def _extract_top_hashtags(reels_path: Path, limit: int = 10) -> list[dict[str, Any]]:
    if not reels_path.exists():
        return []
    try:
        df = pd.read_csv(reels_path, usecols=["hashtags"], low_memory=False)
    except Exception:
        return []
    counts: Counter[str] = Counter()
    for val in df["hashtags"]:
        for tag in set(_parse_hashtags(val)):
            counts[tag] += 1
    return [{"topic": f"#{tag}", "post_count": cnt} for tag, cnt in counts.most_common(limit)]


def analyze_trends(
    campaign: dict[str, Any],
    reels_path: Path = DEFAULT_REELS_CLEAN,
    artifact_path: Path = DEFAULT_TREND_ARTIFACT,
) -> dict[str, Any]:
    """Forecast 4-week-ahead demand lift for campaign-relevant India-market topics."""
    query_parts = [
        str(campaign.get("category") or ""),
        str(campaign.get("objective") or ""),
        str(campaign.get("target_audience") or ""),
        str(campaign.get("location") or ""),
    ]
    keywords = {
        w.lower()
        for part in query_parts
        for w in re.findall(r"[A-Za-z0-9]+", part)
        if len(w) >= 3
    }
    top_hashtags = _extract_top_hashtags(reels_path)
    bundle = load_trend_bundle(str(artifact_path))

    if bundle is None:
        return {
            "trend_scout_version": TREND_SCOUT_VERSION,
            "status": "insufficient_data",
            "keywords_used": sorted(keywords),
            "relevant_topics": [],
            "top_hashtags": top_hashtags,
            "muted": True,
            "evidence": ["Trend Scout ML artifact not found; trend signal muted."],
            "limitations": ["No trained trend forecasting artifact available."],
        }

    live_forecasts: dict[str, dict[str, Any]] = bundle.get("live_forecasts", {})
    expanded_targets: set[str] = set()
    for kw in keywords:
        if kw in SYNONYM_MAP:
            expanded_targets.update(SYNONYM_MAP[kw])

    scored_matches: list[tuple[int, dict[str, Any]]] = []
    for topic_name, info in live_forecasts.items():
        if info.get("status") != "forecast_active":
            continue
        blob = f"{topic_name} {info.get('category', '')} {info.get('keywords', '')}".lower()
        score = 0
        if topic_name.lower() in expanded_targets:
            score += 3
        for kw in keywords:
            if kw in topic_name.lower():
                score += 4
            elif kw in blob and kw not in {"india", "students", "conversions", "awareness", "for"}:
                score += 1
        if score > 0:
            scored_matches.append((score, info))

    scored_matches.sort(key=lambda pair: (pair[0], pair[1].get("median_weekly_views", 0.0)), reverse=True)

    relevant_topics: list[dict[str, Any]] = []
    for match_score, info in scored_matches[:8]:
        relevant_topics.append(
            {
                "topic": info["topic"],
                "lang": info["lang"],
                "category": info["category"],
                "latest_week_utc": info["latest_week_utc"],
                "active_weeks": info["active_weeks"],
                "recent_8w_median_views": info["recent_8w_median_views"],
                "forecast_1w_pct": info.get("forecast_1w_pct"),
                "forecast_lift_4w_pct": info["forecast_lift_pct"],
                "forecast_8w_pct": info.get("forecast_8w_pct"),
                "interval_80_pct": info["interval_80_pct"],
                "direction": info["direction"],
                "momentum": info["forecast_lift_log"],
                "momentum_status": "ml_forecast_4w_cqr80",
                "match_strength": match_score,
            }
        )

    if not relevant_topics:
        status = "muted_insufficient_topic_match"
        muted = True
        overall_direction = "muted"
        avg_lift_pct = None
        evidence = [
            f"Trend Scout v2 searched {len(live_forecasts)} tracked EN+HI topics; "
            f"no series had sufficient match/density for keywords {sorted(keywords)}. "
            "Trend signal automatically muted (leaning on Influencer Intel)."
        ]
    else:
        status = "ok"
        muted = False
        lifts = [float(t["forecast_lift_4w_pct"]) for t in relevant_topics[:4] if t["forecast_lift_4w_pct"] is not None]
        avg_lift_pct = round(float(np.mean(lifts)), 1) if lifts else 0.0
        overall_direction = "rising" if avg_lift_pct >= 8.0 else ("cooling" if avg_lift_pct <= -8.0 else "stable")
        top_t = relevant_topics[0]
        evidence = [
            f"Trend Scout v2 ({bundle['selected_model_name']}, 2018-2026 EN+HI Wikimedia Pageviews) "
            f"matched {len(relevant_topics)} active series. Lead topic '{top_t['topic']}' ({top_t['lang'].upper()}): "
            f"4-week forecast {top_t['forecast_lift_4w_pct']:+.1f}% "
            f"(80% CQR interval {top_t['interval_80_pct'][0]:+.1f}% to {top_t['interval_80_pct'][1]:+.1f}%, "
            f"direction={top_t['direction']})."
        ]

    return {
        "trend_scout_version": bundle.get("model_version", TREND_SCOUT_VERSION),
        "model_selected": bundle.get("selected_model_name"),
        "horizon_weeks": bundle.get("horizon_weeks", 4),
        "status": status,
        "muted": muted,
        "overall_direction": overall_direction,
        "avg_forecast_lift_4w_pct": avg_lift_pct,
        "keywords_used": sorted(keywords),
        "relevant_topics": relevant_topics,
        "top_hashtags": top_hashtags,
        "evidence": evidence,
        "limitations": [
            "Forecasts use public CC0 EN+HI Wikipedia weekly pageviews (2018-2026) as a demand proxy, not direct Instagram hashtag counts.",
            "Sudden viral shocks or unannounced brand events cannot be predicted solely from historical demand curves.",
            "Topics with thin history (<12 active weeks or <50 median weekly views) are automatically muted.",
        ],
    }


def score_creator_trend_relevance(
    creator: dict[str, Any],
    campaign: dict[str, Any],
    trend_report: dict[str, Any],
) -> float:
    """Compute deterministic [0, 1] trend relevance score blending topic fit + ML forecast lift."""
    creator_text = " ".join(
        str(creator.get(k) or "") for k in ("category", "niche", "hashtags", "bio")
    ).lower()
    campaign_keywords = set(trend_report.get("keywords_used") or [])
    if not campaign_keywords:
        cat = str(campaign.get("category") or "").lower()
        if cat:
            campaign_keywords.add(cat)

    if not creator_text or not campaign_keywords:
        base = 0.35
    else:
        matches = sum(1 for kw in campaign_keywords if kw in creator_text)
        base = 0.20 if matches == 0 else min(0.92, 0.42 + 0.18 * matches)

    # Apply muted guardrail: if Trend Scout is muted, do not inject forecast tilt
    if trend_report.get("muted"):
        return round(base, 3)

    # Modest bounded tilt (-0.10 to +0.10) from 4-week ML demand forecast for matching creators
    avg_lift = trend_report.get("avg_forecast_lift_4w_pct")
    if avg_lift is not None and base >= 0.40:
        tilt = float(np.clip(float(avg_lift) / 200.0, -0.10, 0.10))
        base = float(np.clip(base + tilt, 0.0, 1.0))
    return round(base, 3)
