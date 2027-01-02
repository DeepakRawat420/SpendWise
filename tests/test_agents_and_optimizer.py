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


def test_trend_scout_handles_sparse_campaign_keywords(tmp_path) -> None:
    import joblib

    report = analyze_trends(
        {
            "category": "skincare",
            "objective": "awareness",
            "target_audience": "college students",
            "location": "India",
        }
    )
    assert report["trend_scout_version"] == "trend-scout-v3"
    assert report["horizon_weeks"] == 1
    assert report["status"] == "ok"
    assert report["muted"] is False
    assert report["overall_signal"] in {"Rising", "Declining", "Stable", "Emerging"}
    assert isinstance(report["relevant_topics"], list) and len(report["relevant_topics"]) >= 1
    top = report["relevant_topics"][0]
    assert top["momentum_status"] == "near_term_1w_signal"
    assert top["forecast_1w_pct"] is not None
    assert top["signal"] in {"Rising", "Declining", "Stable", "Emerging"}
    assert top["market"] and top["observed_movement"] and top["supporting_evidence"]
    # 4-week and 8-week horizons (and 4w interval) must NOT appear in active workflow output
    assert "forecast_lift_4w_pct" not in top
    assert "forecast_8w_pct" not in top
    assert "interval_80_pct" not in top
    assert "avg_forecast_lift_4w_pct" not in report
    ev_lower = " ".join(report["evidence"]).lower()
    assert "4-week" not in ev_lower and "four weeks" not in ev_lower
    assert "8-week" not in ev_lower and "eight-week" not in ev_lower
    assert isinstance(report["top_hashtags"], list)
    assert len(report["limitations"]) > 0

    # Verify automatic muting guardrail on completely unknown/thin topic
    muted_report = analyze_trends(
        {
            "category": "zzznonexistentmicrotopic999",
            "objective": "",
            "target_audience": "",
            "location": "",
        }
    )
    assert muted_report["muted"] is True
    assert muted_report["overall_signal"] == "Unavailable"
    assert muted_report["relevant_topics"] == []

    # Verify NO silent substitution of 4w/8w outputs when 1w signal is missing/non-finite
    fake_art = tmp_path / "missing_1w.joblib"
    joblib.dump(
        {
            "model_version": "trend-scout-v3",
            "selected_model_name": "stacked_ridge_gbdt_acqr",
            "live_forecasts": {
                "sunscreen": {
                    "topic": "sunscreen",
                    "lang": "en",
                    "category": "skincare",
                    "keywords": "sunscreen spf",
                    "latest_week_utc": "2026-12-27",
                    "active_weeks": 469,
                    "median_weekly_views": 4000.0,
                    "recent_8w_median_views": 1200.0,
                    "status": "forecast_active",
                    "forecast_1w_pct": None,
                    "forecast_lift_pct": 12.5,
                    "forecast_8w_pct": 20.0,
                    "interval_80_pct": [1.0, 25.0],
                }
            },
        },
        fake_art,
    )
    no_1w = analyze_trends({"category": "sunscreen"}, artifact_path=fake_art)
    assert no_1w["muted"] is True
    assert no_1w["status"] == "unavailable_near_term_signal"
    assert no_1w["overall_signal"] == "Unavailable"
    assert no_1w["relevant_topics"] == []


def test_campaign_auditor_v2_full_history_mode() -> None:
    # Account with full post history (bursty zero-comment pattern -> reviewed, never called fraud)
    res = audit_creator(
        {
            "creator_id": "ig_hist_check",
            "userFollowerCount": 5000,
            "userFollowingCount": 6800,
            "userMediaCount": 120,
            "userBiographyLength": 0,
            "usernameLength": 14,
            "usernameDigitCount": 5,
            "userHasExternalUrl": 0,
            "userHasHighlighReels": 0,
            "userTagsCount": 0,
            "mediaLikeNumbers": [150, 148, 152, 149, 151],
            "mediaCommentNumbers": [0, 0, 0, 0, 0],
            "mediaCommentsAreDisabled": [0, 0, 0, 0, 0],
            "mediaHashtagNumbers": [28, 30, 29, 27, 30],
            "mediaHasLocationInfo": [0, 0, 0, 0, 0],
            "mediaUploadTimes": [1700000000, 1700000600, 1700001200, 1700001800, 1700002400],
            "historical_avg_likes": 150,
            "historical_avg_comments": 0,
        }
    )
    assert res["auditor_version"] == "campaign-auditor-v3"
    assert res["automated_review_prob"] is not None
    assert res["automated_scale_invariant_prob"] is not None
    assert res["requires_human_review"] is True
    assert "human verification" in " ".join(res["limitations"]).lower()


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
