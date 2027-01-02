"""Agent 1: Trend Scout v3 for SpendWise (simplified 1-week near-term trend signals).

Reads the existing `ml/artifacts/trend_scout_v3.joblib` artifact (WITHOUT retraining
or altering the artifact) and surfaces ONLY the validated 1-week near-term prediction
as actionable campaign-planning signals: Rising, Declining, Stable, or Emerging.

Multi-week horizons (4-week / 8-week forecasts and the 4-week interval) are intentionally
omitted from active campaign-planning outputs and are NEVER substituted when the
1-week signal is unavailable.
"""

from __future__ import annotations

import json
import math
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
SIGNAL_THRESHOLD_PCT = 8.0
EMERGING_SURGE_PCT = 18.0
LOW_RECENT_BASELINE_VIEWS = 50.0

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


def _valid_finite_float(val: Any) -> float | None:
    if val is None or isinstance(val, bool):
        return None
    try:
        fval = float(val)
    except (TypeError, ValueError):
        return None
    return fval if math.isfinite(fval) else None


def _classify_near_term_signal(
    pct_1w: float,
    active_weeks: int,
    recent_views: float | None,
) -> tuple[str, str]:
    """Map a validated 1-week movement (%) to Rising / Declining / Stable / Emerging."""
    if pct_1w >= EMERGING_SURGE_PCT or (
        pct_1w >= SIGNAL_THRESHOLD_PCT
        and (active_weeks < 104 or (recent_views is not None and recent_views < 100.0))
    ):
        return "Emerging", "emerging"
    if pct_1w >= SIGNAL_THRESHOLD_PCT:
        return "Rising", "rising"
    if pct_1w <= -SIGNAL_THRESHOLD_PCT:
        return "Declining", "declining"
    return "Stable", "stable"


def _market_label(lang: str) -> str:
    return "HI / Indian audience" if str(lang).lower() == "hi" else "EN / India-relevant"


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
    """Return actionable 1-week near-term trend signals for India-market campaign topics."""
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
            "model_selected": None,
            "horizon_weeks": 1,
            "status": "insufficient_data",
            "muted": True,
            "overall_signal": "Unavailable",
            "overall_direction": "muted",
            "avg_near_term_1w_pct": None,
            "keywords_used": sorted(keywords),
            "relevant_topics": [],
            "top_hashtags": top_hashtags,
            "evidence": ["Trend Scout artifact unavailable; near-term trend signal muted."],
            "limitations": ["No trained Trend Scout artifact available."],
        }

    live_forecasts: dict[str, dict[str, Any]] = bundle.get("live_forecasts", {})
    expanded_targets: set[str] = set()
    for kw in keywords:
        if kw in SYNONYM_MAP:
            expanded_targets.update(SYNONYM_MAP[kw])

    scored_matches: list[tuple[int, dict[str, Any]]] = []
    skipped_unavailable = 0
    for topic_name, info in live_forecasts.items():
        blob = f"{topic_name} {info.get('category', '')} {info.get('keywords', '')}".lower()
        score = 0
        if topic_name.lower() in expanded_targets:
            score += 3
        for kw in keywords:
            if kw in topic_name.lower():
                score += 4
            elif kw in blob and kw not in {"india", "students", "conversions", "awareness", "for"}:
                score += 1
        if score <= 0:
            continue

        # Strictly require a valid, finite 1-week prediction — NEVER substitute 4w/8w outputs.
        pct_1w = _valid_finite_float(info.get("forecast_1w_pct"))
        if info.get("status") != "forecast_active" or pct_1w is None:
            skipped_unavailable += 1
            continue
        scored_matches.append((score, info))

    scored_matches.sort(key=lambda pair: (pair[0], pair[1].get("median_weekly_views", 0.0)), reverse=True)

    relevant_topics: list[dict[str, Any]] = []
    for match_score, info in scored_matches[:8]:
        pct_1w = _valid_finite_float(info.get("forecast_1w_pct"))
        if pct_1w is None:
            continue
        lang = str(info.get("lang") or "en")
        market = _market_label(lang)
        active_weeks = int(info.get("active_weeks") or 0)
        recent_views = _valid_finite_float(info.get("recent_8w_median_views"))
        median_views = _valid_finite_float(info.get("median_weekly_views"))
        latest_week = str(info.get("latest_week_utc") or "unknown")
        signal, direction = _classify_near_term_signal(pct_1w, active_weeks, recent_views)

        low_baseline_note = (
            " Low recent baseline (<50 weekly views) — treat movement percentage cautiously."
            if (recent_views is not None and recent_views < LOW_RECENT_BASELINE_VIEWS)
            else ""
        )
        baseline_txt = (
            f"recent baseline {recent_views:,.0f} weekly views"
            + (f" vs. long-run median {median_views:,.0f}" if median_views is not None else "")
            if recent_views is not None
            else "recent weekly baseline unavailable"
        )
        observed_movement = f"{pct_1w:+.1f}% near-term (1-week) movement ({baseline_txt})"
        supporting_evidence = (
            f"Wikimedia Pageviews ({market}), {active_weeks} active weeks through {latest_week}, "
            f"1-week signal classified as {signal}.{low_baseline_note}"
        )
        ratio = 1.0 + pct_1w / 100.0
        momentum_log = round(math.log(ratio), 4) if ratio > 0 else round(pct_1w / 100.0, 4)

        relevant_topics.append(
            {
                "topic": info["topic"],
                "lang": lang,
                "market": market,
                "category": info["category"],
                "latest_week_utc": latest_week,
                "active_weeks": active_weeks,
                "recent_8w_median_views": recent_views,
                "median_weekly_views": median_views,
                "forecast_1w_pct": round(pct_1w, 1),
                "near_term_1w_pct": round(pct_1w, 1),
                "signal": signal,
                "direction": direction,
                "observed_movement": observed_movement,
                "supporting_evidence": supporting_evidence,
                "momentum": momentum_log,
                "momentum_status": "near_term_1w_signal",
                "match_strength": match_score,
            }
        )

    if not relevant_topics:
        if skipped_unavailable > 0:
            status = "unavailable_near_term_signal"
            overall_signal = "Unavailable"
            evidence = [
                f"Trend Scout v3 matched {skipped_unavailable} topic(s) for keywords {sorted(keywords)}, "
                "but no reliable 1-week near-term prediction was available. "
                "Multi-week outputs were not substituted; trend signal muted."
            ]
        else:
            status = "muted_insufficient_topic_match"
            overall_signal = "Unavailable"
            evidence = [
                f"Trend Scout v3 searched {len(live_forecasts)} tracked EN+HI topics; "
                f"no series had sufficient match/density for keywords {sorted(keywords)}. "
                "Trend signal automatically muted (leaning on Influencer Intel)."
            ]
        muted = True
        overall_direction = "muted"
        avg_pct = None
    else:
        status = "ok"
        muted = False
        lifts = [float(t["near_term_1w_pct"]) for t in relevant_topics[:4] if t["near_term_1w_pct"] is not None]
        avg_pct = round(float(np.mean(lifts)), 1) if lifts else 0.0
        lead = relevant_topics[0]
        if avg_pct >= EMERGING_SURGE_PCT:
            overall_signal, overall_direction = "Emerging", "emerging"
        elif avg_pct >= SIGNAL_THRESHOLD_PCT:
            overall_signal, overall_direction = "Rising", "rising"
        elif avg_pct <= -SIGNAL_THRESHOLD_PCT:
            overall_signal, overall_direction = "Declining", "declining"
        else:
            overall_signal, overall_direction = "Stable", "stable"
        evidence = [
            f"Trend Scout v3 (1-week near-term signal from EN+HI Wikimedia Pageviews) "
            f"matched {len(relevant_topics)} active series. Lead topic '{lead['topic']}' "
            f"({lead['market']}): {lead['signal']} ({lead['observed_movement']}). "
            f"{lead['supporting_evidence']}"
        ]

    return {
        "trend_scout_version": bundle.get("model_version", TREND_SCOUT_VERSION),
        "model_selected": bundle.get("selected_model_name"),
        "horizon_weeks": 1,
        "status": status,
        "muted": muted,
        "overall_signal": overall_signal,
        "overall_direction": overall_direction,
        "avg_near_term_1w_pct": avg_pct,
        "keywords_used": sorted(keywords),
        "relevant_topics": relevant_topics,
        "top_hashtags": top_hashtags,
        "evidence": evidence,
        "limitations": [
            "Uses public CC0 EN+HI Wikipedia weekly pageviews as a near-term demand proxy, not direct Instagram hashtag counts.",
            "Prototype surfaces only the 1-week near-term signal (Rising, Declining, Stable, or Emerging); longer multi-week horizons are omitted.",
            "Topics without a valid finite 1-week prediction are muted rather than substituting multi-week outputs.",
            "Sudden viral shocks or unannounced brand events cannot be predicted solely from historical demand curves.",
        ],
    }


def score_creator_trend_relevance(
    creator: dict[str, Any],
    campaign: dict[str, Any],
    trend_report: dict[str, Any],
) -> float:
    """Compute deterministic [0, 1] trend relevance score blending topic fit + 1-week signal."""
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

    # Apply muted guardrail: if Trend Scout is muted/unavailable, do not inject signal tilt
    if trend_report.get("muted"):
        return round(base, 3)

    # Modest bounded tilt (-0.10 to +0.10) from 1-week near-term signal for matching creators
    avg_lift = trend_report.get("avg_near_term_1w_pct")
    if avg_lift is not None and base >= 0.40:
        tilt = float(np.clip(float(avg_lift) / 200.0, -0.10, 0.10))
        base = float(np.clip(base + tilt, 0.0, 1.0))
    return round(base, 3)
