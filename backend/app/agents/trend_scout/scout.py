"""Agent 1: Trend Scout for SpendWise.

Analyses hashtags and captions from `ml/data/processed/reels_clean.csv` to
identify campaign-relevant topics and compute momentum ONLY when sufficient
historical density exists. Never fabricates future trend forecasts.
"""

from __future__ import annotations

import json
import re
from collections import Counter, defaultdict
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd

DEFAULT_REELS_CLEAN = Path("ml/data/processed/reels_clean.csv")
TREND_SCOUT_VERSION = "trend-scout-v1"
MIN_POSTS_FOR_MOMENTUM = 5


def _parse_hashtags(val: Any) -> list[str]:
    if val is None or (isinstance(val, float) and np.isnan(val)):
        return []
    if isinstance(val, list):
        return [str(h).strip().lower().lstrip("#") for h in val if str(h).strip()]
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


def analyze_trends(
    campaign: dict[str, Any],
    reels_path: Path = DEFAULT_REELS_CLEAN,
) -> dict[str, Any]:
    """Identify relevant hashtags/topics for a campaign from available Reels data."""
    if not reels_path.exists():
        return {
            "trend_scout_version": TREND_SCOUT_VERSION,
            "status": "insufficient_data",
            "relevant_topics": [],
            "top_hashtags": [],
            "momentum_status": "insufficient_data",
            "evidence": ["Reels dataset not found; cannot analyze hashtag trends."],
            "limitations": ["No historical trend dataset available."],
        }

    df = pd.read_csv(reels_path, low_memory=False)
    df["date_posted_utc"] = pd.to_datetime(df["date_posted_utc"], errors="coerce", utc=True)
    df = df.dropna(subset=["date_posted_utc"]).sort_values("date_posted_utc")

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

    hashtag_counts: Counter[str] = Counter()
    hashtag_views: defaultdict[str, list[float]] = defaultdict(list)
    hashtag_dates: defaultdict[str, list[pd.Timestamp]] = defaultdict(list)

    for _, row in df.iterrows():
        tags = _parse_hashtags(row.get("hashtags"))
        views = pd.to_numeric(row.get("views"), errors="coerce")
        dt = row["date_posted_utc"]
        for tag in set(tags):
            hashtag_counts[tag] += 1
            if pd.notna(views):
                hashtag_views[tag].append(float(views))
            hashtag_dates[tag].append(dt)

    # Filter hashtags relevant to campaign keywords (or fallback to top observed hashtags)
    relevant_tags = [
        tag for tag in hashtag_counts if any(kw in tag or tag in kw for kw in keywords)
    ]
    relevant_tags.sort(key=lambda t: hashtag_counts[t], reverse=True)

    midpoint = df["date_posted_utc"].median()
    relevant_topics: list[dict[str, Any]] = []
    for tag in relevant_tags[:10]:
        dates = hashtag_dates[tag]
        recent_n = sum(1 for d in dates if d >= midpoint)
        prior_n = len(dates) - recent_n
        if recent_n >= MIN_POSTS_FOR_MOMENTUM and prior_n >= MIN_POSTS_FOR_MOMENTUM:
            momentum = round((recent_n - prior_n) / prior_n, 3)
            momentum_note = "calculated_from_dataset_windows"
        else:
            momentum = None
            momentum_note = "insufficient_historical_density"

        v_list = hashtag_views[tag]
        relevant_topics.append(
            {
                "topic": f"#{tag}",
                "post_count": hashtag_counts[tag],
                "median_views": round(float(np.median(v_list)), 1) if v_list else None,
                "momentum": momentum,
                "momentum_status": momentum_note,
            }
        )

    top_hashtags = [
        {"topic": f"#{tag}", "post_count": cnt}
        for tag, cnt in hashtag_counts.most_common(10)
    ]

    if not relevant_topics:
        status = "insufficient_campaign_specific_data"
        evidence = [
            f"Scanned {len(df)} Reels across {len(hashtag_counts)} unique hashtags; "
            f"no hashtags directly matched campaign keywords {sorted(keywords)}."
        ]
    else:
        has_momentum = any(t["momentum"] is not None for t in relevant_topics)
        status = "ok" if has_momentum else "partial_insufficient_momentum"
        evidence = [
            f"Found {len(relevant_topics)} campaign-matching hashtags across {len(df)} Reels "
            f"({df['date_posted_utc'].min().date()} to {df['date_posted_utc'].max().date()})."
        ]
        if not has_momentum:
            evidence.append(
                f"Insufficient historical density (<{MIN_POSTS_FOR_MOMENTUM} posts per window) "
                "to calculate reliable growth momentum; returning observed counts only."
            )

    return {
        "trend_scout_version": TREND_SCOUT_VERSION,
        "status": status,
        "keywords_used": sorted(keywords),
        "relevant_topics": relevant_topics,
        "top_hashtags": top_hashtags,
        "evidence": evidence,
        "limitations": [
            "Derived from a 1,000-Reel sample spanning 2016–2025; sparse per-topic density limits time-series momentum.",
            "Does not forecast future popularity.",
        ],
    }


def score_creator_trend_relevance(
    creator: dict[str, Any],
    campaign: dict[str, Any],
    trend_report: dict[str, Any],
) -> float:
    """Compute deterministic [0, 1] trend/category relevance score for a creator."""
    creator_text = " ".join(
        str(creator.get(k) or "") for k in ("category", "niche", "hashtags", "bio")
    ).lower()
    campaign_keywords = set(trend_report.get("keywords_used") or [])
    if not campaign_keywords:
        cat = str(campaign.get("category") or "").lower()
        if cat:
            campaign_keywords.add(cat)

    if not creator_text or not campaign_keywords:
        return 0.3  # neutral baseline when niche metadata is absent

    matches = sum(1 for kw in campaign_keywords if kw in creator_text)
    if matches == 0:
        return 0.2
    return round(min(1.0, 0.4 + 0.2 * matches), 3)
