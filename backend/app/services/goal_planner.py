"""Goal-first planning wrapper around SpendWise's 3 AI agents and MILP optimizer.

Adds:
- Jointly simulated campaign totals (Monte Carlo over creator-level 80% intervals)
- Deterministic agent Tension Badges
- Counterfactual diffs & "Why not Creator X?" price/confidence recovery math
- Time Machine (Most-Followed baseline) comparison
- Wave-2 reserve check-in status & recommendations
"""

from __future__ import annotations

import re
from typing import Any

import numpy as np

from backend.app.optimizer.allocator import _solve_milp_selection
from backend.app.orchestrator.pipeline import run_campaign_plan
from backend.app.services.creator_pool import (
    PRICE_PRESETS,
    get_server_creator_pool,
)
from backend.app.services.llm_layer import (
    generate_colleague_note,
    parse_campaign_intent,
)


def _jointly_simulate_campaign_range(
    selected_creators: list[dict[str, Any]],
    assessments_by_id: dict[str, dict[str, Any]],
    seed: int = 42,
    n_sims: int = 2000,
) -> dict[str, Any]:
    """Jointly simulate campaign total likes/comments rather than naively summing bounds."""
    if not selected_creators:
        return {
            "jointly_simulated": True,
            "likes_lower": 0,
            "likes_upper": 0,
            "comments_lower": 0,
            "comments_upper": 0,
            "naive_sum_likes_lower": 0,
            "naive_sum_likes_upper": 0,
        }

    rng = np.random.default_rng(seed)
    z_80 = 1.28155  # 80% central interval (+/- 1.28155 sigma)

    likes_samples = np.zeros(n_sims, dtype=float)
    comm_samples = np.zeros(n_sims, dtype=float)
    naive_lo = 0
    naive_hi = 0

    # Small shared market factor (rho ~ 0.20) + independent creator-level log-normal noise
    market_shock = rng.normal(0.0, 1.0, size=n_sims)
    yt_views_samples = np.zeros(n_sims, dtype=float)
    has_yt_views = False

    for c in selected_creators:
        cid = c["creator_id"]
        pred = assessments_by_id[cid]["prediction"]
        unc = pred.get("uncertainty", {})
        plat = str(c.get("platform") or pred.get("platform_routed") or "instagram").lower()

        if pred.get("predicted_likes") is not None:
            med_l = max(1.0, float(pred.get("predicted_likes") or 1.0))
            lo_l = max(1.0, float(unc.get("likes_lower") or med_l * 0.5))
            hi_l = max(med_l, float(unc.get("likes_upper") or med_l * 1.5))
            naive_lo += int(lo_l)
            naive_hi += int(hi_l)

            sigma_l = max(0.05, (np.log(hi_l) - np.log(lo_l)) / (2.0 * z_80))
            idio_l = rng.normal(0.0, 1.0, size=n_sims)
            z_l = np.sqrt(0.20) * market_shock + np.sqrt(0.80) * idio_l
            likes_samples += np.expm1(np.log1p(med_l) + sigma_l * z_l)

        if pred.get("predicted_comments") is not None:
            med_c = max(0.0, float(pred.get("predicted_comments") or 0.0))
            lo_c = max(0.0, float(unc.get("comments_lower") or med_c * 0.5))
            hi_c = max(med_c, float(unc.get("comments_upper") or max(1.0, med_c * 1.5)))
            sigma_c = max(0.05, (np.log1p(hi_c) - np.log1p(lo_c)) / (2.0 * z_80))
            idio_c = rng.normal(0.0, 1.0, size=n_sims)
            z_c = np.sqrt(0.20) * market_shock + np.sqrt(0.80) * idio_c
            comm_samples += np.maximum(0.0, np.expm1(np.log1p(med_c) + sigma_c * z_c))

        if plat == "youtube_india" and pred.get("predicted_views") is not None:
            has_yt_views = True
            med_v = max(1.0, float(pred.get("predicted_views") or 1.0))
            lo_v = max(1.0, float(unc.get("views_lower") or med_v * 0.5))
            hi_v = max(med_v, float(unc.get("views_upper") or med_v * 1.5))
            sigma_v = max(0.05, (np.log(hi_v) - np.log(lo_v)) / (2.0 * z_80))
            idio_v = rng.normal(0.0, 1.0, size=n_sims)
            z_v = np.sqrt(0.20) * market_shock + np.sqrt(0.80) * idio_v
            yt_views_samples += np.expm1(np.log1p(med_v) + sigma_v * z_v)

    return {
        "jointly_simulated": True,
        "likes_lower": int(round(float(np.percentile(likes_samples, 10)))),
        "likes_upper": int(round(float(np.percentile(likes_samples, 90)))),
        "comments_lower": int(round(float(np.percentile(comm_samples, 10)))),
        "comments_upper": int(round(float(np.percentile(comm_samples, 90)))),
        "youtube_views_lower": int(round(float(np.percentile(yt_views_samples, 10)))) if has_yt_views else 0,
        "youtube_views_upper": int(round(float(np.percentile(yt_views_samples, 90)))) if has_yt_views else 0,
        "naive_sum_likes_lower": naive_lo,
        "naive_sum_likes_upper": naive_hi,
    }


def _compute_tension_badge(
    assessment: dict[str, Any],
    trend_status: str,
) -> dict[str, str]:
    """Deterministic rule surfacing a single Tension Badge when agents disagree."""
    risk = assessment["audit"]["risk_level"]
    trend_score = float(assessment.get("trend_relevance_score") or 0.0)

    if risk == "elevated":
        return {
            "label": "Flagged for verification · Excluded",
            "tone": "risk",
            "detail": "Engagement pattern is a statistical outlier for its follower tier; excluded from automated spend pending human review.",
        }
    if trend_score >= 0.6 and risk == "moderate":
        return {
            "label": "Hold & Cap",
            "tone": "warn",
            "detail": "High campaign trend fit, but Auditor flagged a moderate engagement anomaly — held with risk penalty.",
        }
    if risk == "moderate":
        return {
            "label": "Review Recommended",
            "tone": "warn",
            "detail": "Moderate statistical unusualness detected; verify audience authenticity before scaling in Wave-2.",
        }
    if trend_status != "ok" and trend_score < 0.55:
        return {
            "label": "Muted Trend",
            "tone": "muted",
            "detail": "Thin historical trend density in the Reels sample; selection relies on follower/engagement fundamentals.",
        }
    return {
        "label": "Aligned",
        "tone": "ok",
        "detail": "Influencer Intel, Campaign Auditor, and Trend Scout agree within normal bounds.",
    }


def _build_reason_picked(
    creator: dict[str, Any],
    assessment: dict[str, Any],
    cost_per_like_median: float,
) -> str:
    """Build a concise, creator-specific reason why this creator was selected."""
    pred = assessment["prediction"]
    audit = assessment["audit"]
    likes = max(1, int(pred.get("predicted_likes") or 0))
    comments = int(pred.get("predicted_comments") or 0)
    cost = float(creator.get("allocated_budget") or creator.get("cost") or 0.0)
    cpl = cost / likes
    risk = audit.get("risk_level", "unknown")
    trend_score = float(assessment.get("trend_relevance_score") or 0.0)

    parts: list[str] = []
    if cpl <= cost_per_like_median * 0.85:
        parts.append(f"strong efficiency (₹{cpl:.1f}/like)")
    elif cpl <= cost_per_like_median * 1.15:
        parts.append(f"balanced cost (₹{cpl:.1f}/like)")
    elif likes >= 1_500:
        parts.append(f"scale reach ({likes:,} likes, ₹{cpl:.1f}/like)")
    else:
        followers = float(creator.get("followers") or 0)
        if 0 < followers < 50_000:
            parts.append(f"low-cost micro slot (₹{cpl:.1f}/like)")
        else:
            parts.append(f"category fill (₹{cpl:.1f}/like)")

    if comments >= max(30, likes * 0.03):
        parts.append(f"deep comment ratio ({comments:,} est. comments)")
    elif trend_score >= 0.60:
        parts.append("high niche trend fit")
    elif risk == "low":
        parts.append("clean tier engagement")

    if risk == "moderate":
        parts.append("held with risk penalty")

    return "; ".join(parts[:2]).capitalize() + "."


def _build_what_could_prove_wrong(
    creator: dict[str, Any],
    assessment: dict[str, Any],
) -> str:
    """Return a creator-specific watchout (global disclaimers live in header/notes drawer)."""
    pred = assessment["prediction"]
    audit = assessment["audit"]
    unc = pred.get("uncertainty") or {}
    notes: list[str] = []

    likes = max(1.0, float(pred.get("predicted_likes") or 0.0))
    lo = float(unc.get("likes_lower") or likes)
    hi = float(unc.get("likes_upper") or likes)
    rel_width = (hi - lo) / likes
    if rel_width >= 2.8:
        notes.append(f"Wide 80% CI ({rel_width:.1f}× median); actuals could swing sharply")

    prior_posts = int(creator.get("prior_post_count") or 0)
    if prior_posts > 0 and prior_posts < 10:
        notes.append(f"Limited history ({prior_posts} prior posts)")

    risk = audit.get("risk_level")
    if risk in {"moderate", "elevated"}:
        notes.append("Engagement ratio near/above tier baseline — verify audience")
    elif risk == "unknown":
        notes.append("Incomplete engagement baseline")

    trend_score = float(assessment.get("trend_relevance_score") or 0.0)
    if trend_score < 0.45:
        notes.append("Weak campaign hashtag overlap")

    comments = float(pred.get("predicted_comments") or 0.0)
    if likes >= 500 and (comments / likes) < 0.008:
        notes.append("Low comment-to-like ratio vs. reach")

    followers = float(creator.get("followers") or 0.0)
    eng_rate = (likes + comments) / max(followers, 1.0)
    if not notes:
        if pred.get("input_quality") != "good":
            notes.append("Partial input features lower forecast confidence")
        elif followers >= 200_000:
            notes.append(f"Macro tier ({int(followers/1000)}k followers) risks lower conversion intent")
        elif eng_rate < 0.015:
            notes.append(f"Softer engagement rate ({eng_rate*100:.1f}%) — creative hook matters")
        elif prior_posts >= 50:
            notes.append(f"Mature feed ({prior_posts} posts) may face ad fatigue on repeat topics")
        else:
            notes.append(f"80% CI spans {int(lo):,}–{int(hi):,} likes; verify format fit")

    return "; ".join(notes[:2]) + "."


def _compute_counterfactual_recovery(
    rejected: list[dict[str, Any]],
    selected: list[dict[str, Any]],
    assessments_by_id: dict[str, dict[str, Any]],
    budget: float,
    max_creator_share: float,
) -> list[dict[str, Any]]:
    """Compute what price or confidence/engagement change would bring a cut creator back."""
    # Marginal utility per rupee of the lowest-efficiency selected creator
    eff_list: list[float] = []
    for s in selected:
        cid = s["creator_id"]
        a = assessments_by_id[cid]
        likes = float(a["prediction"].get("predicted_likes") or 0.0)
        comments = float(a["prediction"].get("predicted_comments") or 0.0)
        t_score = float(a.get("trend_relevance_score") or 0.3)
        r_mult = {"low": 1.0, "moderate": 0.80, "unknown": 0.70, "elevated": 0.40}.get(a["audit"]["risk_level"], 0.70)
        util = (likes + 5.0 * comments) * (0.5 + 0.5 * t_score) * r_mult
        if s["cost"] > 0:
            eff_list.append(util / float(s["cost"]))
    marginal_eff = min(eff_list) if eff_list else 0.005

    cap_amount = budget * max_creator_share
    counterfactuals: list[dict[str, Any]] = []
    for r in rejected:
        cid = r["creator_id"]
        a = assessments_by_id[cid]
        risk = a["audit"]["risk_level"]
        cost = float(r["cost"])

        if risk == "elevated":
            counterfactuals.append(
                {
                    "creator_id": cid,
                    "status": "Flagged for verification",
                    "recovery_path": "Requires manual audience verification (comment-to-like ratio and tier check) before becoming eligible.",
                }
            )
            continue

        likes = float(a["prediction"].get("predicted_likes") or 0.0)
        comments = float(a["prediction"].get("predicted_comments") or 0.0)
        t_score = float(a.get("trend_relevance_score") or 0.3)
        r_mult = {"low": 1.0, "moderate": 0.80, "unknown": 0.70}.get(risk, 0.70)
        util = (likes + 5.0 * comments) * (0.5 + 0.5 * t_score) * r_mult

        reasons: list[str] = []
        if cost > budget:
            reasons.append(f"Cut fee below total budget (₹{int(budget):,})")
        elif cost > cap_amount and len(selected) >= 1:
            reasons.append(f"Cut fee to ≤ ₹{int(cap_amount):,} ({int(max_creator_share*100)}% cap)")

        if marginal_eff > 0 and cost > 0:
            target_cost = int(round((util / marginal_eff) * 0.95 / 1000.0) * 1000)
            if 5000 <= target_cost < cost:
                reasons.append(f"or reduce fee by ₹{int(cost - target_cost):,} (to ~₹{target_cost:,})")
            needed_lift = max(10, int(round(((marginal_eff * cost / max(r_mult * (0.5 + 0.5 * t_score), 0.1)) - (likes + 5.0 * comments)) / max(likes, 1.0) * 100)))
            if needed_lift > 0 and needed_lift < 500:
                reasons.append(f"or +{needed_lift}% expected engagement confidence")

        counterfactuals.append(
            {
                "creator_id": cid,
                "status": "Not selected",
                "recovery_path": "; ".join(reasons) if reasons else "Increase budget or relax creator concentration cap.",
            }
        )
    return counterfactuals


def _compute_time_machine_baseline(
    candidates: list[dict[str, Any]],
    assessments_by_id: dict[str, dict[str, Any]],
    budget: float,
) -> dict[str, Any]:
    """Simulate a naive 'Most-Followed Creators' selection under the same budget."""
    sorted_by_followers = sorted(
        candidates,
        key=lambda c: float(c.get("followers") or 0.0),
        reverse=True,
    )
    remaining = budget
    picked: list[dict[str, Any]] = []
    total_likes = 0
    total_comments = 0
    flagged_count = 0

    for c in sorted_by_followers:
        cost = float(c.get("cost") or 0.0)
        if cost <= remaining and cost > 0:
            remaining -= cost
            cid = c["creator_id"]
            a = assessments_by_id[cid]
            p = a["prediction"]
            total_likes += int(p.get("predicted_likes") or 0)
            total_comments += int(p.get("predicted_comments") or 0)
            if a["audit"]["risk_level"] in {"moderate", "elevated"}:
                flagged_count += 1
            picked.append(
                {
                    "creator_id": cid,
                    "followers": c.get("followers"),
                    "cost": cost,
                    "predicted_likes": p.get("predicted_likes"),
                    "risk_level": a["audit"]["risk_level"],
                }
            )

    return {
        "strategy": "Most-Followed Creators (Baseline)",
        "allocated_budget": round(budget - remaining, 2),
        "selected_count": len(picked),
        "expected_total_likes": total_likes,
        "expected_total_comments": total_comments,
        "flagged_or_moderate_count": flagged_count,
        "selected_creators": picked,
    }


def _compute_wave2_checkin(
    observed_likes: float | None,
    joint_range: dict[str, Any],
) -> dict[str, Any]:
    """Evaluate Wave-1 observed performance against jointly simulated 80% bounds."""
    lo = joint_range["likes_lower"]
    hi = joint_range["likes_upper"]
    if observed_likes is None:
        return {
            "status": "awaiting_checkin",
            "action": "Hold",
            "message": f"Enter Wave-1 observed likes to test against the jointly simulated 80% range ({lo:,} – {hi:,}).",
        }
    obs = float(observed_likes)
    if obs < lo:
        return {
            "status": "below_lower_bound",
            "action": "Release optional slots",
            "message": f"Observed {int(obs):,} likes is below the 80% lower bound ({lo:,}). Recommend releasing optional/moderate-risk Wave-2 slots and preserving reserve.",
        }
    if obs > hi:
        return {
            "status": "above_upper_bound",
            "action": "Re-run allocation",
            "message": f"Observed {int(obs):,} likes exceeds the 80% upper bound ({hi:,}). Recommend re-running MILP allocation to scale top-performing Wave-2 slots.",
        }
    return {
        "status": "inside_range",
        "action": "Hold",
        "message": f"Observed {int(obs):,} likes is inside the jointly simulated 80% range ({lo:,} – {hi:,}). Hold current Wave-2 allocation.",
    }


def _compute_diff_summary(
    previous_plan: dict[str, Any] | None,
    new_decision: dict[str, Any],
    joint_range: dict[str, Any],
    counterfactuals: list[dict[str, Any]],
    pushback_text: str | None,
) -> dict[str, Any] | None:
    """Build concise counterfactual diff summary on updates/pushback."""
    if not previous_plan:
        return None

    prev_dec = previous_plan.get("decision", {})
    prev_sel = {c["creator_id"]: c for c in prev_dec.get("selected_creators", [])}
    new_sel = {c["creator_id"]: c for c in new_decision.get("selected_creators", [])}

    added = [cid for cid in new_sel if cid not in prev_sel]
    dropped = [cid for cid in prev_sel if cid not in new_sel]

    prev_budget = float(prev_dec.get("total_budget") or 0.0)
    new_budget = float(new_decision.get("total_budget") or 0.0)
    prev_likes = int(prev_dec.get("expected_campaign_performance", {}).get("expected_total_likes") or 0)
    new_likes = int(new_decision.get("expected_campaign_performance", {}).get("expected_total_likes") or 0)

    prev_mod = sum(1 for c in prev_sel.values() if c.get("risk_level") in {"moderate", "elevated"})
    new_mod = sum(1 for c in new_sel.values() if c.get("risk_level") in {"moderate", "elevated"})

    # Check if user asked "Why not Creator X?"
    why_not_match = re.search(r"why\s+not\s+(creator\s+[a-z0-9]+)", (pushback_text or "").lower())
    spotlight = None
    if why_not_match:
        target = why_not_match.group(1).strip()
        for cf in counterfactuals:
            if cf["creator_id"].lower() == target:
                spotlight = cf
                break
        if spotlight is None and target in {k.lower() for k in new_sel}:
            spotlight = {
                "creator_id": target.title(),
                "status": "Already selected",
                "recovery_path": "This creator is already included in the active allocation.",
            }

    return {
        "what_changed": (
            f"Budget {'₹' + f'{int(prev_budget):,}'} → ₹{int(new_budget):,}; "
            f"expected likes {prev_likes:,} → {new_likes:,} ({new_likes - prev_likes:+,}). "
            + (f"Added: {', '.join(added)}." if added else "No new creators added.")
        ),
        "what_dropped": (
            f"Dropped: {', '.join(dropped)}." if dropped else "No creators were dropped."
        ),
        "risk_shift": (
            f"Moderate/review-flagged picks in plan: {prev_mod} → {new_mod}. "
            f"Joint 80% likes range: {joint_range['likes_lower']:,} – {joint_range['likes_upper']:,}."
        ),
        "spotlight_counterfactual": spotlight,
        "recovery_paths": counterfactuals[:4],
    }


def run_goal_plan(
    goal_text: str,
    pushback_text: str | None = None,
    price_preset: str = "standard",
    wave2_observed_likes: float | None = None,
    previous_plan: dict[str, Any] | None = None,
    override_creators: list[dict[str, Any]] | None = None,
    model_version: str | None = None,
) -> dict[str, Any]:
    """Run goal-first campaign planning with honest ranges, tension badges, and counterfactuals."""
    base_campaign = previous_plan.get("campaign") if previous_plan else None
    campaign, constraints, clarifying_question, llm_meta = parse_campaign_intent(
        goal_text, pushback_text=pushback_text, base_campaign=base_campaign
    )

    is_simulated_pool = override_creators is None or len(override_creators) == 0
    creators = (
        override_creators
        if not is_simulated_pool
        else get_server_creator_pool(campaign, price_preset=price_preset)
    )

    # Apply natural-language pushback constraints deterministically BEFORE running MILP
    if constraints.get("micro_only"):
        filtered = [
            c for c in creators
            if c.get("followers") is not None and float(c["followers"]) <= 100_000.0
        ]
        if filtered:
            creators = filtered

    run_campaign = dict(campaign)
    reserve_floor = float(constraints.get("reserve_min_pct") or 0.0)
    if reserve_floor > 0.0:
        # Allocate at most (1 - reserve_floor) of budget in Wave-1 while reporting original total budget
        run_campaign["budget"] = max(10_000.0, float(campaign["budget"]) * (1.0 - reserve_floor))

    plan = run_campaign_plan(run_campaign, creators, model_version=model_version)
    if reserve_floor > 0.0:
        orig_budget = float(campaign["budget"])
        plan["campaign"] = campaign
        plan["decision"]["total_budget"] = round(orig_budget, 2)
        plan["decision"]["remaining_budget"] = round(orig_budget - float(plan["decision"]["allocated_budget"]), 2)

    if constraints.get("exclude_moderate_risk"):
        # Re-run optimizer excluding moderate-risk creators when manager asks for "safe only"
        safe_creators = []
        for c in creators:
            a = next((x for x in plan["creator_assessments"] if x["creator_id"] == c["creator_id"]), None)
            if not a or a["audit"]["risk_level"] == "low":
                safe_creators.append(c)
        if safe_creators:
            creators = safe_creators
            plan = run_campaign_plan(run_campaign, creators, model_version=model_version)
            if reserve_floor > 0.0:
                orig_budget = float(campaign["budget"])
                plan["campaign"] = campaign
                plan["decision"]["total_budget"] = round(orig_budget, 2)
                plan["decision"]["remaining_budget"] = round(orig_budget - float(plan["decision"]["allocated_budget"]), 2)
    assessments_by_id = {a["creator_id"]: a for a in plan["creator_assessments"]}
    trend_status = plan["trend_scout"]["status"]

    # Compute median INR/predicted_like across candidate pool for relative pick reasons
    cpls: list[float] = []
    for c in creators:
        cid = c["creator_id"]
        if cid not in assessments_by_id:
            continue
        pl = max(1.0, float(assessments_by_id[cid]["prediction"].get("predicted_likes") or 0.0))
        cpls.append(float(c.get("cost") or 0.0) / pl)
    cost_per_like_median = float(np.median(cpls)) if cpls else 20.0
    creators_by_id = {c["creator_id"]: c for c in creators}

    # Enrich selected & rejected creators with Tension Badges, ranges, reason_picked, and creator-specific watchouts
    for c in plan["decision"]["selected_creators"]:
        cid = c["creator_id"]
        a = assessments_by_id[cid]
        raw_c = {**creators_by_id.get(cid, {}), **c}
        unc = a["prediction"].get("uncertainty", {})
        c["uncertainty"] = {
            "likes_lower": unc.get("likes_lower", 0),
            "likes_upper": unc.get("likes_upper", 0),
            "comments_lower": unc.get("comments_lower", 0),
            "comments_upper": unc.get("comments_upper", 0),
        }
        c["tension_badge"] = _compute_tension_badge(a, trend_status)
        reason = _build_reason_picked(raw_c, a, cost_per_like_median)
        c["reason_picked"] = reason
        c["one_line_reason"] = reason
        c["what_could_prove_wrong"] = _build_what_could_prove_wrong(raw_c, a)

    for c in plan["decision"]["rejected_creators"]:
        cid = c["creator_id"]
        a = assessments_by_id[cid]
        raw_c = {**creators_by_id.get(cid, {}), **c}
        unc = a["prediction"].get("uncertainty", {})
        c["uncertainty"] = {
            "likes_lower": unc.get("likes_lower", 0),
            "likes_upper": unc.get("likes_upper", 0),
        }
        c["tension_badge"] = _compute_tension_badge(a, trend_status)
        c["audit_evidence"] = a["audit"].get("evidence", [])
        c["what_could_prove_wrong"] = _build_what_could_prove_wrong(raw_c, a)

    joint_range = _jointly_simulate_campaign_range(
        plan["decision"]["selected_creators"],
        assessments_by_id,
    )
    plan["decision"]["expected_campaign_performance"]["joint_uncertainty_range"] = joint_range

    counterfactuals = _compute_counterfactual_recovery(
        plan["decision"]["rejected_creators"],
        plan["decision"]["selected_creators"],
        assessments_by_id,
        budget=float(campaign["budget"]),
        max_creator_share=float(campaign.get("max_creator_share", 0.35)),
    )

    time_machine = _compute_time_machine_baseline(
        [c for c in creators if c["creator_id"] in assessments_by_id],
        assessments_by_id,
        budget=float(campaign["budget"]),
    )

    wave2 = _compute_wave2_checkin(wave2_observed_likes, joint_range)
    diff_summary = _compute_diff_summary(
        previous_plan,
        plan["decision"],
        joint_range,
        counterfactuals,
        pushback_text,
    )

    co_pilot_note = generate_colleague_note(
        campaign=campaign,
        decision=plan["decision"],
        trend_report=plan["trend_scout"],
        joint_range=joint_range,
        constraints=constraints,
        diff_summary=diff_summary,
        llm_meta=llm_meta,
        provenance_summary=plan.get("provenance_summary"),
        platform_coverage=plan.get("platform_coverage"),
    )

    return {
        **plan,
        "goal_text": goal_text,
        "pushback_text": pushback_text,
        "co_pilot_note": co_pilot_note,
        "clarifying_question": clarifying_question,
        "constraints_applied": constraints.get("actions_applied", []),
        "llm_status": llm_meta,
        "price_preset": {
            "id": price_preset,
            **PRICE_PRESETS.get(price_preset, PRICE_PRESETS["standard"]),
        },
        "is_simulated_pool": is_simulated_pool,
        "counterfactuals": counterfactuals,
        "diff_summary": diff_summary,
        "time_machine": time_machine,
        "wave2_checkin": wave2,
        "disclaimers": [
            "Campaign totals are jointly simulated across selected creators (not naively summed from individual 80% bounds).",
            "Creator prices, follower tiers (where absent from Reels data), and Wave-2 scenarios are simulated.",
            "Creator handles are masked to neutral IDs (Creator A, Creator B, ...) by default.",
        ],
    }
