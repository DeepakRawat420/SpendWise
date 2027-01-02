"""Central AI/ML Orchestrator for SpendWise (multi-platform Instagram + YouTube India).

Connects Trend Scout, Influencer Intel (v4 default, opt-in v5-exp), Campaign Auditor,
and the deterministic SciPy MILP Budget Optimizer into a single end-to-end planning
function with strict platform-specific routing and coverage reporting.
"""

from __future__ import annotations

from typing import Any

from backend.app.agents.campaign_auditor.auditor import audit_creator
from backend.app.agents.trend_scout.scout import (
    analyze_trends,
    score_creator_trend_relevance,
)
from backend.app.optimizer.allocator import optimize_campaign
from backend.app.services.creator_pool import (
    build_fee_metadata,
    build_provenance_metadata,
    normalize_platforms,
)
from ml.src.predict import SUPPORTED_MODEL_VERSION, SUPPORTED_MODEL_VERSIONS, predict_post_performance


def _canonical_creator_platform(creator: dict[str, Any]) -> str:
    raw = str(creator.get("platform") or "instagram").strip().lower()
    if raw in ("youtube", "youtube_india", "yt", "shorts"):
        return "youtube_india"
    if raw in ("facebook", "fb"):
        return "facebook"
    return "instagram"


def _build_platform_features(creator: dict[str, Any], platform: str) -> dict[str, Any]:
    if platform == "youtube_india":
        # Strictly YouTube features; never pass Instagram follower counts into YT heads.
        feats: dict[str, Any] = {
            "platform": "youtube_india",
            "prior_post_count": creator.get("prior_post_count", 0),
        }
        for key in (
            "historical_avg_views",
            "historical_avg_likes",
            "category_id",
            "hashtag_count",
            "title",
            "caption",
            "length_sec",
        ):
            if creator.get(key) is not None:
                feats[key] = creator[key]
        return feats

    # Strictly Instagram features; never mix YouTube views into Instagram heads.
    feats = {
        "platform": "instagram",
        "followers": creator.get("followers"),
        "is_sponsored": bool(creator.get("is_sponsored", True)),
        "historical_avg_likes": creator.get("historical_avg_likes"),
        "historical_avg_comments": creator.get("historical_avg_comments"),
        "prior_post_count": creator.get("prior_post_count", 0),
    }
    for key in ("hashtag_count", "length_sec", "is_video", "is_carousel", "caption"):
        if creator.get(key) is not None:
            feats[key] = creator[key]
    return feats


def run_campaign_plan(
    campaign: dict[str, Any],
    creators: list[dict[str, Any]],
    model_version: str | None = None,
) -> dict[str, Any]:
    """Run all three AI agents with platform-specific routing and pass to MILP optimizer."""
    budget = float(campaign["budget"])
    max_share = float(campaign.get("max_creator_share", 0.50))
    objective = str(campaign.get("objective") or "conversions").lower()
    requested_platforms = normalize_platforms(campaign.get("platforms"))
    resolved_model_version = model_version or SUPPORTED_MODEL_VERSION
    if resolved_model_version not in SUPPORTED_MODEL_VERSIONS:
        raise ValueError(
            f"Unsupported model_version '{resolved_model_version}'. "
            f"Supported: {sorted(SUPPORTED_MODEL_VERSIONS)}."
        )

    enriched_campaign = {**campaign, "platforms": requested_platforms}
    trend_report = analyze_trends(enriched_campaign)

    # Filter candidates strictly to requested platforms; report missing coverage honestly.
    eligible_creators = [c for c in creators if _canonical_creator_platform(c) in requested_platforms]
    enriched_candidates: list[dict[str, Any]] = []
    version_counts: dict[str, int] = {}
    submodel_counts: dict[str, int] = {}
    fallback_counts: dict[str, int] = {}
    failed_by_platform: dict[str, int] = {p: 0 for p in requested_platforms}
    candidates_by_platform: dict[str, int] = {p: 0 for p in requested_platforms}
    prov_counts = {"verified_public_metrics": 0, "historical_dataset_observation": 0, "simulated_or_estimated": 0}
    missing_ts_count = 0
    stale_count = 0

    for creator in eligible_creators:
        platform = _canonical_creator_platform(creator)
        candidates_by_platform[platform] = candidates_by_platform.get(platform, 0) + 1
        fee_meta = build_fee_metadata({**creator, "platform": platform}, preset_label=str(creator.get("price_preset") or "standard"))
        provenance = creator.get("provenance") if isinstance(creator.get("provenance"), dict) else build_provenance_metadata(creator)
        cls_key = provenance.get("metrics_classification", "simulated_or_estimated")
        prov_counts[cls_key] = prov_counts.get(cls_key, 0) + 1
        if not provenance.get("observation_timestamp"):
            missing_ts_count += 1
        if provenance.get("is_stale"):
            stale_count += 1
        features = _build_platform_features(creator, platform)
        try:
            prediction = predict_post_performance(features, model_version=resolved_model_version)
        except Exception as exc:
            failed_by_platform[platform] = failed_by_platform.get(platform, 0) + 1
            prediction = {
                "predicted_views": None,
                "predicted_likes": None,
                "predicted_comments": None,
                "predicted_shares": None,
                "predicted_engagement_rate": None,
                "platform_routed": platform,
                "model_version": resolved_model_version,
                "status": "prediction_error",
                "input_quality": "error",
                "uncertainty": {},
                "explanation_features": [],
                "submodels_used": [],
                "fallback_submodels_used": [],
                "limitations": [f"Prediction failed for {platform}: {type(exc).__name__}: {exc}"],
            }

        mv = str(prediction.get("model_version") or "unknown")
        version_counts[mv] = version_counts.get(mv, 0) + 1
        for sm in prediction.get("submodels_used") or []:
            submodel_counts[sm] = submodel_counts.get(sm, 0) + 1
        for fb in prediction.get("fallback_submodels_used") or []:
            fallback_counts[fb] = fallback_counts.get(fb, 0) + 1

        if platform == "instagram":
            audit = audit_creator(creator)
        else:
            # Campaign Auditor supervised heads are Instagram-only; never feed YT rows into IG heads.
            audit = {
                "auditor_version": "campaign-auditor-v3",
                "status": "insufficient_data",
                "risk_level": "unknown",
                "requires_human_review": True,
                "anomaly_score": None,
                "automated_review_prob": None,
                "fake_profile_review_prob": None,
                "follower_tier": None,
                "evidence": [
                    "Instagram-trained Campaign Auditor heads do not apply to YouTube channels; human review recommended."
                ],
                "limitations": [
                    "Campaign Auditor supervised models are trained exclusively on Instagram accounts; no YouTube risk score is fabricated."
                ],
            }

        trend_score = score_creator_trend_relevance(creator, enriched_campaign, trend_report)
        enriched_candidates.append(
            {
                **creator,
                **fee_meta,
                "cost": fee_meta["estimated_fee_inr"],
                "provenance": provenance,
                "platform": platform,
                "prediction": prediction,
                "audit": audit,
                "trend_relevance_score": trend_score,
            }
        )

    decision = optimize_campaign(
        enriched_candidates,
        budget=budget,
        max_creator_share=max_share,
        objective=objective,
    )

    selected_by_platform = {p: 0 for p in requested_platforms}
    for sc in decision.get("selected_creators", []):
        sp = sc.get("platform", "instagram")
        selected_by_platform[sp] = selected_by_platform.get(sp, 0) + 1

    platform_coverage: dict[str, dict[str, Any]] = {}
    for plat in requested_platforms:
        n_cand = candidates_by_platform.get(plat, 0)
        n_fail = failed_by_platform.get(plat, 0)
        n_sel = selected_by_platform.get(plat, 0)
        if n_cand == 0:
            p_status = "insufficient_coverage"
            if plat == "youtube_india":
                msg = (
                    "No curated current youtube_india creators are loaded in ml/data/curated/indian_creators_curated.json. "
                    "Historical 2017-2018 INvideos.csv records are kept strictly for ML training/evaluation and are excluded from current creator recommendations."
                )
            else:
                msg = f"No suitable {plat} creators were available for this campaign; no metrics were fabricated."
        elif n_fail == n_cand:
            p_status = "prediction_service_failed"
            msg = f"All {n_cand} {plat} prediction call(s) failed; creators excluded pending recovery."
        elif n_fail > 0:
            p_status = "partial_failure"
            msg = f"{n_fail} of {n_cand} {plat} prediction(s) failed and were excluded; {n_sel} selected."
        else:
            p_status = "ok"
            msg = f"{n_cand} {plat} candidate(s) evaluated; {n_sel} selected."
        platform_coverage[plat] = {
            "status": p_status,
            "candidate_count": n_cand,
            "failed_predictions": n_fail,
            "selected_count": n_sel,
            "message": msg,
        }

    prov_warnings: list[str] = []
    if prov_counts.get("historical_dataset_observation", 0) > 0:
        prov_warnings.append("Contains historical dataset observations; do not present as current live metrics.")
    if prov_counts.get("simulated_or_estimated", 0) > 0:
        prov_warnings.append("Contains simulated or unverified creator metrics; refresh via approved APIs before booking.")
    if missing_ts_count > 0:
        prov_warnings.append(f"{missing_ts_count} candidate(s) lack an observation_timestamp.")
    if stale_count > 0:
        prov_warnings.append(f"{stale_count} candidate(s) have observation timestamps older than 90 days.")

    return {
        "campaign": enriched_campaign,
        "model_versions_summary": {
            "requested_model_version": resolved_model_version,
            "prediction_model_version_counts": version_counts,
            "submodels_used_counts": submodel_counts,
            "v4_fallback_submodels_counts": fallback_counts,
            "trend_scout_version": trend_report.get("trend_scout_version"),
            "campaign_auditor_version": "campaign-auditor-v3",
        },
        "provenance_summary": {
            "verified_public_count": prov_counts.get("verified_public_metrics", 0),
            "historical_count": prov_counts.get("historical_dataset_observation", 0),
            "simulated_or_estimated_count": prov_counts.get("simulated_or_estimated", 0),
            "missing_timestamp_count": missing_ts_count,
            "stale_count": stale_count,
            "warnings": prov_warnings,
        },
        "platform_coverage": platform_coverage,
        "trend_scout": trend_report,
        "decision": decision,
        "creator_assessments": [
            {
                "creator_id": c.get("creator_id"),
                "platform": c["platform"],
                "estimated_fee_inr": c["estimated_fee_inr"],
                "fee_min_inr": c["fee_min_inr"],
                "fee_max_inr": c["fee_max_inr"],
                "fee_type": c["fee_type"],
                "fee_source": c["fee_source"],
                "fee_confidence": c["fee_confidence"],
                "is_verified_quote": c["is_verified_quote"],
                "provenance": c["provenance"],
                "prediction": c["prediction"],
                "audit": c["audit"],
                "trend_relevance_score": c["trend_relevance_score"],
            }
            for c in enriched_candidates
        ],
    }
