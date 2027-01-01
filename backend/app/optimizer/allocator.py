"""Central Deterministic Decision Engine / Budget Optimizer for SpendWise.

Uses SciPy MILP (`scipy.optimize.milp`) to select creators and allocate campaign
budget deterministically without ever exceeding the budget constraint.
"""

from __future__ import annotations

from typing import Any

import numpy as np
from scipy.optimize import Bounds, LinearConstraint, milp


def _solve_milp_selection(
    candidates: list[dict[str, Any]],
    budget: float,
    max_creator_share: float = 0.50,
    exclude_elevated_risk: bool = True,
) -> tuple[list[int], dict[int, str]]:
    """Select binary creator indicators x_i in {0, 1} maximizing risk-adjusted value."""
    rejection_reasons: dict[int, str] = {}
    eligible_indices: list[int] = []

    for idx, c in enumerate(candidates):
        cost = float(c.get("cost") or 0.0)
        risk = c["audit"]["risk_level"]
        if cost <= 0:
            rejection_reasons[idx] = "Invalid or zero creator cost."
            continue
        if cost > budget:
            rejection_reasons[idx] = f"Creator cost ({cost:.2f}) exceeds total campaign budget ({budget:.2f})."
            continue
        if exclude_elevated_risk and risk == "elevated":
            rejection_reasons[idx] = "Excluded due to elevated engagement-quality risk requiring human review."
            continue
        if budget > 0 and cost > budget * max_creator_share and len(candidates) > 1:
            # Allow if no other combination fits, otherwise enforce concentration cap
            pass
        eligible_indices.append(idx)

    if not eligible_indices:
        return [], rejection_reasons

    n = len(eligible_indices)
    costs = np.array([float(candidates[i]["cost"]) for i in eligible_indices], dtype=float)

    # Objective: maximize expected engagement weighted by trend relevance, risk penalty,
    # and a modest uncertainty-width penalty (Width_i / E[Result_i]).
    UNCERTAINTY_PENALTY_WEIGHT = 0.06
    values = np.zeros(n, dtype=float)
    for k, orig_idx in enumerate(eligible_indices):
        c = candidates[orig_idx]
        pred = c["prediction"]
        likes = float(pred.get("predicted_likes") or 0.0)
        comments = float(pred.get("predicted_comments") or 0.0)
        unc = pred.get("uncertainty") or {}
        likes_lo = float(unc.get("likes_lower") or likes)
        likes_hi = float(unc.get("likes_upper") or likes)
        rel_width = max(0.0, likes_hi - likes_lo) / max(likes, 1.0)
        uncertainty_mult = 1.0 / (1.0 + UNCERTAINTY_PENALTY_WEIGHT * min(rel_width, 10.0))

        trend_score = float(c.get("trend_relevance_score") or 0.3)
        risk = c["audit"]["risk_level"]
        risk_mult = {"low": 1.0, "moderate": 0.80, "unknown": 0.70, "elevated": 0.40}.get(risk, 0.70)
        # Weight comments higher as deeper engagement signal
        raw_eng = likes + 5.0 * comments
        values[k] = raw_eng * (0.5 + 0.5 * trend_score) * risk_mult * uncertainty_mult

    # Guard against all-zero values
    if np.all(values <= 0):
        values = np.ones(n, dtype=float)

    # Filter out extremely poor-efficiency leftover creators so unused budget stays
    # in the Wave-2 Reserve instead of buying low-value fillers.
    efficiencies = values / np.maximum(costs, 1.0)
    median_eff = float(np.median(efficiencies)) if len(efficiencies) > 0 else 0.0
    min_eff_floor = median_eff * 0.45 if n >= 4 else 0.0

    # Enforce concentration cap when multiple creators can fit, else relax to budget
    effective_cap = budget * max_creator_share
    can_respect_cap = any(costs <= effective_cap)
    ub_vec = np.ones(n, dtype=float)
    low_eff_set: set[int] = set()
    if can_respect_cap and n > 1:
        for k in range(n):
            if costs[k] > effective_cap:
                ub_vec[k] = 0.0
    if min_eff_floor > 0.0:
        for k in range(n):
            if ub_vec[k] > 0.0 and efficiencies[k] < min_eff_floor:
                ub_vec[k] = 0.0
                low_eff_set.add(k)

    res = milp(
        c=-values,
        integrality=np.ones(n, dtype=int),
        bounds=Bounds(lb=np.zeros(n), ub=ub_vec),
        constraints=LinearConstraint(costs.reshape(1, -1), lb=-np.inf, ub=budget),
    )

    selected_orig: list[int] = []
    if res.success and res.x is not None:
        for k, val in enumerate(res.x):
            orig_idx = eligible_indices[k]
            if val > 0.5:
                selected_orig.append(orig_idx)
            else:
                if k in low_eff_set:
                    rejection_reasons[orig_idx] = (
                        "Held out for Wave-2 Reserve (risk-adjusted efficiency well below pool median)."
                    )
                elif ub_vec[k] == 0.0:
                    rejection_reasons[orig_idx] = (
                        f"Creator cost ({costs[k]:.2f}) exceeds {int(max_creator_share * 100)}% "
                        "concentration-risk cap."
                    )
                else:
                    rejection_reasons[orig_idx] = (
                        "Not selected by deterministic optimizer (lower risk-adjusted engagement per unit budget)."
                    )
    else:
        for orig_idx in eligible_indices:
            rejection_reasons[orig_idx] = "Optimizer could not include creator within budget constraints."

    return selected_orig, rejection_reasons


def optimize_campaign(
    candidates: list[dict[str, Any]],
    budget: float,
    max_creator_share: float = 0.50,
) -> dict[str, Any]:
    """Deterministically select creators, allocate budget, and compute expected outcomes."""
    if budget <= 0:
        raise ValueError("Campaign `budget` must be positive.")

    selected_indices, rejection_reasons = _solve_milp_selection(
        candidates, budget=budget, max_creator_share=max_creator_share, exclude_elevated_risk=True
    )

    selected_creators: list[dict[str, Any]] = []
    rejected_creators: list[dict[str, Any]] = []

    total_cost = 0.0
    exp_likes = 0
    exp_comments = 0
    exp_likes_lo = 0
    exp_likes_hi = 0

    selected_set = set(selected_indices)
    for idx, c in enumerate(candidates):
        pred = c["prediction"]
        audit = c["audit"]
        cost = float(c.get("cost") or 0.0)
        entry_base = {
            "creator_id": c.get("creator_id", f"creator_{idx}"),
            "followers": c.get("followers"),
            "cost": cost,
            "trend_relevance_score": c.get("trend_relevance_score"),
            "risk_level": audit["risk_level"],
            "predicted_likes": pred.get("predicted_likes"),
            "predicted_comments": pred.get("predicted_comments"),
        }

        if idx in selected_set:
            total_cost += cost
            exp_likes += int(pred.get("predicted_likes") or 0)
            exp_comments += int(pred.get("predicted_comments") or 0)
            exp_likes_lo += int(pred.get("uncertainty", {}).get("likes_lower") or 0)
            exp_likes_hi += int(pred.get("uncertainty", {}).get("likes_upper") or 0)
            entry_base["allocated_budget"] = cost
            entry_base["selection_reason"] = (
                f"Selected by MILP optimizer: predicted {pred.get('predicted_likes')} likes, "
                f"{pred.get('predicted_comments')} comments, risk={audit['risk_level']}, "
                f"trend_relevance={c.get('trend_relevance_score')}."
            )
            selected_creators.append(entry_base)
        else:
            entry_base["rejection_reason"] = rejection_reasons.get(idx, "Not selected.")
            rejected_creators.append(entry_base)

    # Sort selected creators by expected likes descending (strongest picks first)
    selected_creators.sort(key=lambda c: int(c.get("predicted_likes") or 0), reverse=True)

    # Alternative scenario: 80% budget conservative plan
    alt_indices, _ = _solve_milp_selection(
        candidates, budget=budget * 0.80, max_creator_share=max_creator_share, exclude_elevated_risk=True
    )
    alt_cost = sum(float(candidates[i]["cost"]) for i in alt_indices)
    alt_likes = sum(int(candidates[i]["prediction"].get("predicted_likes") or 0) for i in alt_indices)

    return {
        "optimizer": "scipy-milp-v1",
        "total_budget": round(float(budget), 2),
        "allocated_budget": round(total_cost, 2),
        "remaining_budget": round(float(budget) - total_cost, 2),
        "selected_creators": selected_creators,
        "rejected_creators": rejected_creators,
        "expected_campaign_performance": {
            "expected_total_likes": exp_likes,
            "expected_total_comments": exp_comments,
            "likes_uncertainty_range": {"lower": exp_likes_lo, "upper": exp_likes_hi},
        },
        "alternative_scenarios": [
            {
                "name": "conservative_80pct_budget",
                "budget_cap": round(float(budget) * 0.80, 2),
                "allocated_budget": round(alt_cost, 2),
                "selected_count": len(alt_indices),
                "expected_total_likes": alt_likes,
            }
        ],
    }
