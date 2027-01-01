"""Central AI/ML Orchestrator for SpendWise.

Connects Trend Scout, Influencer Intel, Campaign Auditor, and the deterministic
SciPy MILP Budget Optimizer into a single end-to-end planning function.
"""

from __future__ import annotations

from typing import Any

from backend.app.agents.campaign_auditor.auditor import audit_creator
from backend.app.agents.trend_scout.scout import (
    analyze_trends,
    score_creator_trend_relevance,
)
from backend.app.optimizer.allocator import optimize_campaign
from ml.src.predict import predict_post_performance


def run_campaign_plan(
    campaign: dict[str, Any],
    creators: list[dict[str, Any]],
) -> dict[str, Any]:
    """Run all three AI agents and pass their outputs to the deterministic optimizer."""
    budget = float(campaign["budget"])
    max_share = float(campaign.get("max_creator_share", 0.50))

    trend_report = analyze_trends(campaign)

    enriched_candidates: list[dict[str, Any]] = []
    for creator in creators:
        features = {
            "followers": creator.get("followers"),
            "is_sponsored": True,
            "historical_avg_likes": creator.get("historical_avg_likes"),
            "historical_avg_comments": creator.get("historical_avg_comments"),
            "prior_post_count": creator.get("prior_post_count", 0),
        }
        prediction = predict_post_performance(features)
        audit = audit_creator(creator)
        trend_score = score_creator_trend_relevance(creator, campaign, trend_report)

        enriched_candidates.append(
            {
                **creator,
                "prediction": prediction,
                "audit": audit,
                "trend_relevance_score": trend_score,
            }
        )

    decision = optimize_campaign(
        enriched_candidates,
        budget=budget,
        max_creator_share=max_share,
    )

    return {
        "campaign": campaign,
        "trend_scout": trend_report,
        "decision": decision,
        "creator_assessments": [
            {
                "creator_id": c.get("creator_id"),
                "prediction": c["prediction"],
                "audit": c["audit"],
                "trend_relevance_score": c["trend_relevance_score"],
            }
            for c in enriched_candidates
        ],
    }
