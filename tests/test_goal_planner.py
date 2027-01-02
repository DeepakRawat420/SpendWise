"""Tests for the goal-first SpendWise planner, counterfactuals, Time Machine, and Wave-2."""

from __future__ import annotations

import pytest

from backend.app.main import GoalPlanRequest, api_goal_plan
from backend.app.services.goal_planner import run_goal_plan


@pytest.fixture(autouse=True)
def _isolate_from_live_llm_keys(monkeypatch: pytest.MonkeyPatch) -> None:
    """Keep unit tests deterministic and offline even when a local .env key is present."""
    import backend.app.services.llm_layer as llm_layer

    for k in ("GEMINI_API_KEY", "GOOGLE_API_KEY", "GROQ_API_KEY", "OPENROUTER_API_KEY", "LLM_API_KEY"):
        monkeypatch.delenv(k, raising=False)
    monkeypatch.setattr(llm_layer, "_load_dotenv_if_present", lambda *args, **kwargs: None)


def test_goal_plan_initial_and_pushback_diffs() -> None:
    initial = run_goal_plan("Sunscreen for college students, ₹10 lakh.")
    assert initial["campaign"]["budget"] == 1_000_000.0
    assert initial["decision"]["allocated_budget"] <= 1_000_000.0
    assert initial["decision"]["expected_campaign_performance"]["joint_uncertainty_range"]["jointly_simulated"] is True

    # Verify neutral masking (no raw handles / no bot_suspect)
    all_ids = [c["creator_id"] for c in initial["decision"]["selected_creators"] + initial["decision"]["rejected_creators"]]
    assert all(cid.startswith("Creator ") for cid in all_ids)
    assert all("bot_suspect" not in cid for cid in all_ids)

    # Verify tension badges & what_could_prove_wrong exist on selected cards
    for c in initial["decision"]["selected_creators"]:
        assert "tension_badge" in c
        assert "what_could_prove_wrong" in c
        assert "uncertainty" in c

    # Pushback: Cut to 6 lakh + Why not Creator C?
    cut = run_goal_plan(
        "Sunscreen for college students, ₹10 lakh.",
        pushback_text="Cut to ₹6 lakh. Why not Creator C?",
        previous_plan=initial,
    )
    assert cut["campaign"]["budget"] == 600_000.0
    assert cut["diff_summary"] is not None
    assert cut["diff_summary"]["spotlight_counterfactual"] is not None


def test_wave2_checkin_and_time_machine_api() -> None:
    body = api_goal_plan(
        GoalPlanRequest(
            goal_text="Sunscreen for college students, ₹10 lakh.",
            price_preset="lean",
            wave2_observed_likes=10,
        )
    )
    assert body["price_preset"]["id"] == "lean"
    assert body["wave2_checkin"]["action"] == "Release optional slots"
    assert "time_machine" in body
    assert body["time_machine"]["selected_count"] >= 1


def test_llm_layer_grounding_clarifying_and_pushback_constraints(monkeypatch) -> None:
    import backend.app.services.llm_layer as llm_layer
    from backend.app.services.llm_layer import _verify_numbers_grounded

    # Isolate unit test from live .env API keys so tests remain fast & deterministic
    for k in ("GEMINI_API_KEY", "GOOGLE_API_KEY", "GROQ_API_KEY", "OPENROUTER_API_KEY", "LLM_API_KEY"):
        monkeypatch.delenv(k, raising=False)
    monkeypatch.setattr(llm_layer, "_load_dotenv_if_present", lambda *args, **kwargs: None)

    # Ambiguous goal without budget or objective triggers 1 clarifying question
    amb = run_goal_plan("Help me plan a campaign.")
    assert amb["clarifying_question"] is not None
    assert amb["co_pilot_note"]
    assert amb["llm_status"]["provider"] == "deterministic"

    # Explicit pushback constraints (safe only + micro only + reserve floor) apply deterministically
    strict = run_goal_plan(
        "Sunscreen launch for college students, ₹10 lakh.",
        pushback_text="Only low-risk micro creators and hold at least 30% in reserve",
    )
    assert strict["decision"]["remaining_budget"] >= 300_000.0
    for c in strict["decision"]["selected_creators"]:
        assert c["risk_level"] == "low"
        assert float(c["followers"]) <= 100_000.0

    # Numeric anti-hallucination guard rejects invented numbers
    facts = '{"budget": 1000000, "allocated": 685000, "expected_likes": 32077}'
    assert _verify_numbers_grounded("Spend ₹685,000 of ₹1,000,000 for 32,077 expected likes.", facts) is True
    assert _verify_numbers_grounded("Expected 999,555 guaranteed likes!", facts) is False
