"""Tests for the goal-first SpendWise planner, counterfactuals, Time Machine, and Wave-2."""

from __future__ import annotations

from backend.app.main import GoalPlanRequest, api_goal_plan
from backend.app.services.goal_planner import run_goal_plan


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
