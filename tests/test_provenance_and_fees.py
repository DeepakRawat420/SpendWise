"""Tests for curated creator source separation, fee transparency, and data provenance."""

from __future__ import annotations

import json
from datetime import datetime, timezone
from pathlib import Path

import pytest

from backend.app.orchestrator.pipeline import run_campaign_plan
from backend.app.services.creator_pool import (
    CURATED_CREATORS_PATH,
    build_fee_metadata,
    build_provenance_metadata,
    get_server_creator_pool,
    load_curated_creators,
    validate_curated_creator_record,
)
from backend.app.services.goal_planner import run_goal_plan


@pytest.fixture(autouse=True)
def _offline_llm(monkeypatch: pytest.MonkeyPatch) -> None:
    import backend.app.services.llm_layer as llm_layer

    for k in ("GEMINI_API_KEY", "GOOGLE_API_KEY", "GROQ_API_KEY", "OPENROUTER_API_KEY", "LLM_API_KEY"):
        monkeypatch.delenv(k, raising=False)
    monkeypatch.setattr(llm_layer, "_load_dotenv_if_present", lambda *args, **kwargs: None)


def _valid_curated_yt_record(obs_ts: str = "2027-01-01T00:00:00Z") -> dict:
    return {
        "creator_id": "test_curated_yt_1",
        "creator_name": "Example Test Channel",
        "platform": "youtube_india",
        "verified_handle": "@example_test_channel",
        "profile_url": "https://www.youtube.com/@example_test_channel",
        "category": "skincare",
        "category_id": 26,
        "language": "en/hi",
        "country_evidence": "Channel country IN in official YouTube Data API v3 metadata (test fixture)",
        "followers_or_subscribers": 120000,
        "recent_content": [
            {
                "content_url": "https://www.youtube.com/watch?v=test001",
                "published_at_utc": obs_ts,
                "views": 85000,
                "likes": 3200,
                "comments": 140,
            }
        ],
        "metrics": {
            "avg_views": 85000,
            "avg_likes": 3200,
            "avg_comments": 140,
            "sample_post_count": 5,
        },
        "data_source": "YouTube Data API v3 (unit-test fixture)",
        "observation_timestamp": obs_ts,
        "metrics_classification": "verified_public_metrics",
        "pricing": {
            "estimated_fee_inr": 90000,
            "fee_min_inr": 90000,
            "fee_max_inr": 90000,
            "fee_type": "verified_creator_quote",
            "fee_source": "Signed test quote email",
            "fee_confidence": "high",
        },
    }


def test_default_youtube_pool_excludes_historical_invideos(tmp_path: Path) -> None:
    """Historical INvideos.csv must NEVER appear as current YouTube recommendations."""
    # 1. Empty curated pool must still return [] (zero INvideos.csv fallback)
    empty_file = tmp_path / "empty_curated.json"
    empty_file.write_text(
        json.dumps(
            {
                "schema_version": "1.0.0",
                "purpose": "curated_demo_creator_pool_only_not_for_training",
                "updated_at_utc": None,
                "creators": [],
            }
        ),
        encoding="utf-8",
    )
    assert get_server_creator_pool({"category": "skincare", "platforms": ["youtube_india"]}, curated_path=empty_file) == []

    # 2. Populated curated dataset serves strictly verified current Indian YouTube creators (never INvideos.csv)
    payload = json.loads(CURATED_CREATORS_PATH.read_text(encoding="utf-8"))
    assert payload["purpose"] == "curated_demo_creator_pool_only_not_for_training"
    pool = get_server_creator_pool({"category": "skincare", "platforms": ["youtube_india"]})
    assert len(pool) == len(payload["creators"]) == 15
    seen_handles = set()
    for c in pool:
        assert c["platform"] == "youtube_india"
        assert "invideos" not in str(c.get("data_source", "")).lower()
        assert c["provenance"]["is_historical"] is False
        assert c["provenance"]["is_verified_public"] is True
        assert c["profile_url"].startswith("https://www.youtube.com/")
        assert c["observation_timestamp"] is not None
        assert c["fee_type"] == "internal_heuristic_estimate"
        assert c["is_verified_quote"] is False
        assert c["fee_min_inr"] <= c["estimated_fee_inr"] <= c["fee_max_inr"]
        h = c["verified_handle"].lower()
        assert h not in seen_handles
        seen_handles.add(h)

    # End-to-end YouTube-only plan uses curated pool with verified public provenance & discloses max-fee overage
    res = run_goal_plan("Indian skincare launch targeting college students aged 18-24, ₹10 lakh, YouTube only.")
    yt_cov = res["platform_coverage"]["youtube_india"]
    assert yt_cov["status"] == "ok"
    assert yt_cov["candidate_count"] == 15
    assert res["decision"]["allocated_budget"] <= 1_000_000.0
    assert res["provenance_summary"]["historical_count"] == 0
    assert res["provenance_summary"]["verified_public_count"] == 15
    fee_range = res["decision"]["estimated_fee_range_total"]
    assert fee_range["max_fee_exceeds_budget"] == (fee_range["max_inr"] > 1_000_000.0)
    if fee_range["max_fee_exceeds_budget"]:
        assert "exceeds campaign budget" in res["decision"]["fee_transparency_summary"]["pricing_note"]


def test_curated_schema_validation_rejects_bad_and_historical_records() -> None:
    ok, errs = validate_curated_creator_record(_valid_curated_yt_record())
    assert ok and errs == []

    bad_hist = _valid_curated_yt_record()
    bad_hist["data_source"] = "ml/data/raw/youtube_india/INvideos.csv"
    ok_h, errs_h = validate_curated_creator_record(bad_hist)
    assert not ok_h and any("Historical" in e for e in errs_h)

    bad_tiktok = _valid_curated_yt_record()
    bad_tiktok["platform"] = "tiktok"
    assert not validate_curated_creator_record(bad_tiktok)[0]

    bad_missing_ts = _valid_curated_yt_record()
    bad_missing_ts["observation_timestamp"] = ""
    assert not validate_curated_creator_record(bad_missing_ts)[0]

    bad_http = _valid_curated_yt_record()
    bad_http["profile_url"] = "http://insecure.example"
    assert not validate_curated_creator_record(bad_http)[0]


def test_curated_pool_loading_and_fee_metadata_types(tmp_path: Path) -> None:
    cur_file = tmp_path / "curated.json"
    cur_file.write_text(
        json.dumps(
            {
                "schema_version": "1.0.0",
                "purpose": "curated_demo_creator_pool_only_not_for_training",
                "updated_at_utc": "2027-01-01T00:00:00Z",
                "creators": [_valid_curated_yt_record()],
            }
        ),
        encoding="utf-8",
    )
    loaded = load_curated_creators(platform="youtube_india", curated_path=cur_file)
    assert len(loaded) == 1
    c = loaded[0]
    assert c["fee_type"] == "verified_creator_quote"
    assert c["is_verified_quote"] is True
    assert c["fee_confidence"] == "high"
    assert c["provenance"]["is_verified_public"] is True

    # Heuristic estimate explicitly marks unverified + monotonic min <= mid <= max
    heur = build_fee_metadata({"platform": "instagram", "cost": 20000})
    assert heur["fee_type"] == "internal_heuristic_estimate"
    assert heur["is_verified_quote"] is False
    assert heur["fee_confidence"] == "low"
    assert heur["fee_min_inr"] <= heur["estimated_fee_inr"] <= heur["fee_max_inr"]
    assert "unverified" in heur["fee_source"].lower()

    # Licensed pricing metadata supported
    lic = build_fee_metadata(
        {"platform": "instagram", "cost": 50000, "fee_type": "licensed_third_party_pricing", "fee_source": "Licensed Rate Card Feed"}
    )
    assert lic["fee_type"] == "licensed_third_party_pricing"
    assert lic["fee_confidence"] == "medium"
    assert lic["is_verified_quote"] is False


def test_provenance_staleness_and_optimizer_fee_transparency() -> None:
    stale_prov = build_provenance_metadata(
        {
            "data_source": "YouTube Data API v3",
            "metrics_classification": "verified_public_metrics",
            "observation_timestamp": "2025-01-01T00:00:00Z",
            "profile_url": "https://www.youtube.com/@x",
            "verified_handle": "@x",
            "country_evidence": "IN",
        },
        now_utc=datetime(2027, 1, 2, tzinfo=timezone.utc),
    )
    assert stale_prov["is_stale"] is True
    assert "Stale observation" in stale_prov["data_age_note"]

    # Orchestrator propagates fee metadata, provenance_summary, and honors midpoint budget
    plan = run_campaign_plan(
        {"category": "skincare", "objective": "awareness", "platforms": ["instagram", "youtube_india"], "budget": 150000, "max_creator_share": 0.7},
        [
            {
                "creator_id": "IG_SIM",
                "platform": "instagram",
                "followers": 45000,
                "historical_avg_likes": 1200,
                "historical_avg_comments": 40,
                "prior_post_count": 10,
                "cost": 40000,
                "category": "skincare",
                "data_source": "simulated_indian_creators.csv",
            },
            {
                **_valid_curated_yt_record(),
                "followers": 120000,
                "historical_avg_views": 85000,
                "historical_avg_likes": 3200,
                "cost": 90000,
                "estimated_fee_inr": 90000,
                "fee_min_inr": 90000,
                "fee_max_inr": 90000,
                "fee_type": "verified_creator_quote",
                "fee_source": "Signed test quote",
                "fee_confidence": "high",
            },
        ],
    )
    dec = plan["decision"]
    assert dec["allocated_budget"] <= 150000.0
    assert dec["estimated_fee_range_total"]["min_inr"] <= dec["allocated_budget"] <= dec["estimated_fee_range_total"]["max_inr"]
    assert dec["fee_transparency_summary"]["verified_quote_count"] == 1
    assert dec["fee_transparency_summary"]["unverified_estimate_count"] == 1
    assert plan["provenance_summary"]["verified_public_count"] == 1
    assert plan["provenance_summary"]["simulated_or_estimated_count"] == 1
    assert plan["provenance_summary"]["missing_timestamp_count"] == 1

    # Deterministic note flags unverified estimated fees explicitly
    gp = run_goal_plan("Indian skincare launch targeting college students aged 18-24, ₹10 lakh, Instagram only.")
    assert "unverified estimated fees" in gp["co_pilot_note"].lower()
    assert "not confirmed quotes" in gp["co_pilot_note"].lower()


def test_llm_distinguishes_verified_youtube_from_estimated_fees_and_predictions(monkeypatch: pytest.MonkeyPatch) -> None:
    """Verified public YouTube creators with heuristic fees must NEVER be described as simulated."""
    import backend.app.services.llm_layer as llm_layer

    # 1. Deterministic note on verified YouTube-only campaign with unverified heuristic fees
    yt_gp = run_goal_plan("Indian skincare launch targeting college students aged 18-24, ₹10 lakh, YouTube only.")
    note_det = yt_gp["co_pilot_note"].lower()
    assert "verified public information" in note_det
    assert "not simulated" in note_det
    assert "model-generated predictions" in note_det
    assert "unverified estimated fees" in note_det
    assert "not confirmed quotes" in note_det
    assert "simulated selections" not in note_det

    # 2. Structured facts passed to the cloud LLM keep all 4 categories distinct
    captured_prompts: list[str] = []

    def _fake_misleading_llm(prompt: str, purpose: str = "reason", timeout: int = 20):
        captured_prompts.append(prompt)
        return (
            "These simulated selections spend ₹9,95,000 of ₹10,00,000 with ₹5,000 in Wave-2 Reserve.",
            "gemini",
        )

    monkeypatch.setattr(llm_layer, "call_cloud_llm", _fake_misleading_llm)
    llm_meta = {"provider": "gemini"}
    out_guarded = llm_layer.generate_colleague_note(
        campaign=yt_gp["campaign"],
        decision=yt_gp["decision"],
        trend_report=yt_gp["trend_scout"],
        joint_range=yt_gp["decision"]["expected_campaign_performance"]["joint_uncertainty_range"],
        constraints={"actions_applied": []},
        diff_summary=None,
        llm_meta=llm_meta,
        provenance_summary=yt_gp["provenance_summary"],
        platform_coverage=yt_gp["platform_coverage"],
    )
    assert llm_meta["reason_used"] == "gemini_provenance_guard_fallback"
    assert "simulated selections" not in out_guarded.lower()
    assert "verified public information" in out_guarded.lower()

    assert len(captured_prompts) == 1
    prompt_text = captured_prompts[0]
    facts = json.loads(prompt_text.split("FACTS: ", 1)[1])
    pd_block = facts["provenance_distinction"]
    assert pd_block["verified_public_profiles_and_metrics"]["selected_count"] == len(yt_gp["decision"]["selected_creators"])
    assert pd_block["simulated_or_estimated_creator_records"]["selected_count"] == 0
    assert pd_block["model_generated_predictions"]["is_separate_from_profile_provenance"] is True
    assert pd_block["internal_heuristic_fee_estimates"]["unverified_estimate_count"] == len(yt_gp["decision"]["selected_creators"])
    assert pd_block["internal_heuristic_fee_estimates"]["verified_quote_count"] == 0
    assert facts["top_picks"][0]["profile_and_metrics_status"] == "verified_public_metrics"
    assert facts["top_picks"][0]["fee_status"] == "internal_heuristic_estimate"

    # 3. Clean LLM phrasing that accurately distinguishes all 4 categories passes through
    clean_text = (
        "For your ₹10,00,000 YouTube campaign, we selected verified public YouTube creator profiles "
        "(metrics are verified public, not simulated) with unverified estimated fees ranging "
        "₹7,45,000–₹13,42,000, leaving ₹5,000 in Wave-2 Reserve; projected views and likes are "
        "model-generated predictions and the trend signal is Emerging."
    )
    assert llm_layer._verify_provenance_wording(clean_text, pd_block) is True
    assert llm_layer._verify_provenance_wording("These simulated YouTube profiles cost ₹9,95,000.", pd_block) is False
    assert llm_layer._verify_provenance_wording("All selected creator metrics are simulated.", pd_block) is False

    # 4. Mixed campaign still permits accurately describing simulated Instagram records while blocking 'simulated YouTube'
    mixed_decision = {
        "selected_creators": [
            {"platform": "youtube_india", "provenance": {"is_verified_public": True, "metrics_classification": "verified_public_metrics"}},
            {"platform": "instagram", "provenance": {"is_verified_public": False, "metrics_classification": "simulated_or_estimated"}},
        ],
        "fee_transparency_summary": {"unverified_estimate_count": 2, "verified_quote_count": 0, "licensed_pricing_count": 0},
        "estimated_fee_range_total": {"min_inr": 50000, "max_inr": 90000},
    }
    mixed_dist = llm_layer._build_provenance_distinction(mixed_decision)
    assert mixed_dist["verified_public_profiles_and_metrics"]["selected_count"] == 1
    assert mixed_dist["simulated_or_estimated_creator_records"]["selected_count"] == 1
    assert llm_layer._verify_provenance_wording(
        "The Instagram rows use simulated creator metrics, while the YouTube creator has verified public metrics.",
        mixed_dist,
    ) is True
    assert llm_layer._verify_provenance_wording(
        "These simulated YouTube profiles are included.",
        mixed_dist,
    ) is False
