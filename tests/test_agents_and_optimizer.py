"""Unit tests for Campaign Auditor, Trend Scout, Optimizer, and Orchestrator."""

from __future__ import annotations

from backend.app.agents.campaign_auditor.auditor import audit_creator
from backend.app.agents.trend_scout.scout import analyze_trends
from backend.app.optimizer.allocator import optimize_campaign
from backend.app.orchestrator.pipeline import run_campaign_plan


def test_campaign_auditor_flags_extreme_and_accepts_normal() -> None:
    normal = audit_creator(
        {
            "creator_id": "c_normal",
            "followers": 50000,
            "historical_avg_likes": 600,
            "historical_avg_comments": 20,
        }
    )
    assert normal["status"] == "normal"
    assert normal["requires_human_review"] is False

    # 50,000 followers with 25,000 avg likes (50% eng rate) and 0 comments -> flagged
    unusual = audit_creator(
        {
            "creator_id": "c_unusual",
            "followers": 50000,
            "historical_avg_likes": 25000,
            "historical_avg_comments": 0,
        }
    )
    assert unusual["requires_human_review"] is True
    assert unusual["risk_level"] in {"moderate", "elevated"}
    assert len(unusual["evidence"]) >= 2


def test_trend_scout_handles_sparse_campaign_keywords() -> None:
    report = analyze_trends(
        {
            "category": "skincare",
            "objective": "awareness",
            "target_audience": "college students",
            "location": "India",
        }
    )
    assert report["trend_scout_version"] == "trend-scout-v1"
    assert isinstance(report["top_hashtags"], list)
    assert len(report["limitations"]) > 0


def test_optimizer_never_exceeds_budget_and_excludes_elevated_risk() -> None:
    candidates = [
        {
            "creator_id": "safe_1",
            "followers": 50000,
            "cost": 40000,
            "trend_relevance_score": 0.8,
            "prediction": {"predicted_likes": 1200, "predicted_comments": 40, "uncertainty": {"likes_lower": 200, "likes_upper": 2000}},
            "audit": {"risk_level": "low"},
        },
        {
            "creator_id": "safe_2",
            "followers": 30000,
            "cost": 35000,
            "trend_relevance_score": 0.7,
            "prediction": {"predicted_likes": 800, "predicted_comments": 25, "uncertainty": {"likes_lower": 150, "likes_upper": 1400}},
            "audit": {"risk_level": "low"},
        },
        {
            "creator_id": "risky_3",
            "followers": 80000,
            "cost": 30000,
            "trend_relevance_score": 0.9,
            "prediction": {"predicted_likes": 5000, "predicted_comments": 100, "uncertainty": {"likes_lower": 1000, "likes_upper": 9000}},
            "audit": {"risk_level": "elevated"},
        },
    ]
    res = optimize_campaign(candidates, budget=80000, max_creator_share=0.60)
    assert res["allocated_budget"] <= 80000
    selected_ids = {c["creator_id"] for c in res["selected_creators"]}
    assert "risky_3" not in selected_ids
    assert selected_ids == {"safe_1", "safe_2"}


def test_end_to_end_orchestrator() -> None:
    campaign = {
        "category": "skincare",
        "objective": "conversions",
        "target_audience": "college students",
        "location": "India",
        "budget": 100000,
        "max_creator_share": 0.60,
    }
    creators = [
        {
            "creator_id": "skincare_maya",
            "followers": 45000,
            "historical_avg_likes": 900,
            "historical_avg_comments": 35,
            "prior_post_count": 12,
            "cost": 40000,
            "category": "skincare beauty",
        },
        {
            "creator_id": "fashion_riya",
            "followers": 80000,
            "historical_avg_likes": 1400,
            "historical_avg_comments": 50,
            "prior_post_count": 8,
            "cost": 55000,
            "category": "fashion lifestyle",
        },
        {
            "creator_id": "bot_suspect",
            "followers": 20000,
            "historical_avg_likes": 15000,
            "historical_avg_comments": 0,
            "prior_post_count": 5,
            "cost": 20000,
            "category": "skincare",
        },
    ]
    plan = run_campaign_plan(campaign, creators)
    assert plan["decision"]["allocated_budget"] <= 100000
    assert len(plan["creator_assessments"]) == 3
    selected_ids = {c["creator_id"] for c in plan["decision"]["selected_creators"]}
    assert "bot_suspect" not in selected_ids
    assert len(selected_ids) >= 1
