"""Central Deterministic Decision Engine / Cross-Platform Budget Optimizer for SpendWise.

Uses SciPy MILP (`scipy.optimize.milp`) to select Instagram and YouTube India creators
deterministically without ever exceeding the budget constraint.

Cross-platform comparability rule:
- Never compares raw Instagram likes directly against raw YouTube views.
- `conversions`: strict engagement-only common denominator (likes + 5*comments on IG; likes on YT).
- `awareness`: IG likes + 5*comments vs. YT likes + conservative 0.015 * predicted_views
  reach-equivalent credit (never summed into `expected_total_likes`).
"""

from __future__ import annotations

from typing import Any

import numpy as np
from scipy.optimize import Bounds, LinearConstraint, milp

YT_AWARENESS_VIEW_EQ = 0.015


def _creator_objective_value(c: dict[str, Any], objective: str) -> tuple[float, str, float]:
    """Return (risk_and_uncertainty_adjusted_value, metric_basis, rel_width)."""
    pred = c["prediction"]
    plat = str(c.get("platform") or pred.get("platform_routed") or "instagram").lower()
    likes = float(pred.get("predicted_likes") or 0.0)
    comments = float(pred.get("predicted_comments") or 0.0)
    views = float(pred.get("predicted_views") or 0.0)
    unc = pred.get("uncertainty") or {}

    if plat == "youtube_india":
        if objective == "awareness":
            raw_val = likes + YT_AWARENESS_VIEW_EQ * views
            basis = "yt_likes_plus_0.015x_views_reach_eq"
        else:
            raw_val = likes
            basis = "yt_likes_only"
        # Uncertainty penalty using views interval when in awareness, else likes interval
        if objective == "awareness" and views > 0 and unc.get("views_upper") is not None:
            v_lo = float(unc.get("views_lower") or views)
            v_hi = float(unc.get("views_upper") or views)
            rel_width = max(0.0, v_hi - v_lo) / max(views, 1.0)
        else:
            l_lo = float(unc.get("likes_lower") or likes)
            l_hi = float(unc.get("likes_upper") or likes)
            rel_width = max(0.0, l_hi - l_lo) / max(likes, 1.0)
    else:
        raw_val = likes + 5.0 * comments
        basis = "ig_likes_plus_5x_comments"
        likes_lo = float(unc.get("likes_lower") or likes)
        likes_hi = float(unc.get("likes_upper") or likes)
        rel_width = max(0.0, likes_hi - likes_lo) / max(likes, 1.0)

    uncertainty_mult = 1.0 / (1.0 + 0.06 * min(rel_width, 10.0))
    trend_score = float(c.get("trend_relevance_score") or 0.3)
    risk = c["audit"]["risk_level"]
    risk_mult = {"low": 1.0, "moderate": 0.80, "unknown": 0.70, "elevated": 0.40}.get(risk, 0.70)
    return raw_val * (0.5 + 0.5 * trend_score) * risk_mult * uncertainty_mult, basis, rel_width


def _solve_milp_selection(
    candidates: list[dict[str, Any]],
    budget: float,
    max_creator_share: float = 0.50,
    exclude_elevated_risk: bool = True,
    objective: str = "conversions",
) -> tuple[list[int], dict[int, str], dict[int, str]]:
    """Select binary creator indicators x_i in {0, 1} maximizing objective-adjusted value."""
    rejection_reasons: dict[int, str] = {}
    value_basis_map: dict[int, str] = {}
    eligible_indices: list[int] = []

    for idx, c in enumerate(candidates):
        pred = c["prediction"]
        cost = float(c.get("estimated_fee_inr") if c.get("estimated_fee_inr") is not None else (c.get("cost") or 0.0))
        risk = c["audit"]["risk_level"]
        if cost <= 0:
            rejection_reasons[idx] = "Invalid or zero creator cost."
            continue
        if pred.get("status") == "prediction_error" or pred.get("input_quality") == "error" or (
            pred.get("predicted_likes") is None and pred.get("predicted_views") is None
        ):
            rejection_reasons[idx] = "Excluded because prediction failed or returned insufficient metrics."
            continue
        if cost > budget:
            rejection_reasons[idx] = f"Creator cost ({cost:.2f}) exceeds total campaign budget ({budget:.2f})."
            continue
        if exclude_elevated_risk and risk == "elevated":
            rejection_reasons[idx] = "Excluded due to elevated engagement-quality risk requiring human review."
            continue
        eligible_indices.append(idx)

    if not eligible_indices:
        return [], rejection_reasons, value_basis_map

    n = len(eligible_indices)
    costs = np.array(
        [float(candidates[i].get("estimated_fee_inr") if candidates[i].get("estimated_fee_inr") is not None else candidates[i]["cost"]) for i in eligible_indices],
        dtype=float,
    )
    values = np.zeros(n, dtype=float)
    plats = []
    for k, orig_idx in enumerate(eligible_indices):
        val, basis, _ = _creator_objective_value(candidates[orig_idx], objective)
        values[k] = val
        value_basis_map[orig_idx] = basis
        plats.append(str(candidates[orig_idx].get("platform") or "instagram").lower())

    if np.all(values <= 0):
        values = np.ones(n, dtype=float)

    # Per-platform efficiency floor so one platform never wipes out the other's pool.
    efficiencies = values / np.maximum(costs, 1.0)
    plat_floors: dict[str, float] = {}
    for p_name in set(plats):
        p_effs = [efficiencies[k] for k in range(n) if plats[k] == p_name]
        plat_floors[p_name] = float(np.median(p_effs)) * 0.45 if len(p_effs) >= 4 else 0.0

    effective_cap = budget * max_creator_share
    can_respect_cap = any(costs <= effective_cap)
    ub_vec = np.ones(n, dtype=float)
    low_eff_set: set[int] = set()
    if can_respect_cap and n > 1:
        for k in range(n):
            if costs[k] > effective_cap:
                ub_vec[k] = 0.0
    for k in range(n):
        floor_k = plat_floors.get(plats[k], 0.0)
        if floor_k > 0.0 and ub_vec[k] > 0.0 and efficiencies[k] < floor_k:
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
                        "Held out for Wave-2 Reserve (risk-adjusted efficiency well below platform median)."
                    )
                elif ub_vec[k] == 0.0:
                    rejection_reasons[orig_idx] = (
                        f"Creator cost ({costs[k]:.2f}) exceeds {int(max_creator_share * 100)}% "
                        "concentration-risk cap."
                    )
                else:
                    rejection_reasons[orig_idx] = (
                        "Not selected by deterministic optimizer (lower risk-adjusted value per unit budget)."
                    )
    else:
        for orig_idx in eligible_indices:
            rejection_reasons[orig_idx] = "Optimizer could not include creator within budget constraints."

    return selected_orig, rejection_reasons, value_basis_map


def optimize_campaign(
    candidates: list[dict[str, Any]],
    budget: float,
    max_creator_share: float = 0.50,
    objective: str = "conversions",
) -> dict[str, Any]:
    """Deterministically select creators across requested platforms without exceeding budget."""
    if budget <= 0:
        raise ValueError("Campaign `budget` must be positive.")

    obj_norm = "awareness" if str(objective or "").lower() in ("awareness", "reach", "views", "launch") else "conversions"
    selected_indices, rejection_reasons, basis_map = _solve_milp_selection(
        candidates, budget=budget, max_creator_share=max_creator_share,
        exclude_elevated_risk=True, objective=obj_norm,
    )

    selected_creators: list[dict[str, Any]] = []
    rejected_creators: list[dict[str, Any]] = []
    total_cost = 0.0
    total_fee_min = 0.0
    total_fee_max = 0.0
    fee_type_counts = {"verified_creator_quote": 0, "licensed_third_party_pricing": 0, "internal_heuristic_estimate": 0}
    exp_likes = 0
    exp_comments = 0
    exp_views = 0
    exp_likes_lo = 0
    exp_likes_hi = 0
    by_platform: dict[str, dict[str, Any]] = {}

    selected_set = set(selected_indices)
    for idx, c in enumerate(candidates):
        pred = c["prediction"]
        audit = c["audit"]
        plat = str(c.get("platform") or pred.get("platform_routed") or "instagram").lower()
        cost = float(c.get("estimated_fee_inr") if c.get("estimated_fee_inr") is not None else (c.get("cost") or 0.0))
        fee_min = float(c.get("fee_min_inr") if c.get("fee_min_inr") is not None else cost)
        fee_max = float(c.get("fee_max_inr") if c.get("fee_max_inr") is not None else cost)
        fee_type = str(c.get("fee_type") or "internal_heuristic_estimate")
        fee_source = str(c.get("fee_source") or "Unverified planning estimate (caller supplied cost without fee metadata).")
        fee_confidence = str(c.get("fee_confidence") or ("high" if fee_type == "verified_creator_quote" else ("medium" if fee_type == "licensed_third_party_pricing" else "low")))
        is_verified_quote = bool(c.get("is_verified_quote", fee_type == "verified_creator_quote"))
        unc = pred.get("uncertainty") or {}
        entry_base = {
            "creator_id": c.get("creator_id", f"creator_{idx}"),
            "platform": plat,
            "followers": c.get("followers"),
            "cost": cost,
            "estimated_fee_inr": round(cost, 2),
            "fee_min_inr": round(fee_min, 2),
            "fee_max_inr": round(fee_max, 2),
            "fee_type": fee_type,
            "fee_source": fee_source,
            "fee_confidence": fee_confidence,
            "is_verified_quote": is_verified_quote,
            "provenance": c.get("provenance"),
            "trend_relevance_score": c.get("trend_relevance_score"),
            "risk_level": audit["risk_level"],
            "predicted_likes": pred.get("predicted_likes"),
            "predicted_comments": pred.get("predicted_comments"),
            "predicted_views": pred.get("predicted_views"),
            "model_version": pred.get("model_version"),
            "scoring_basis": basis_map.get(idx),
        }

        if idx in selected_set:
            total_cost += cost
            total_fee_min += fee_min
            total_fee_max += fee_max
            fee_type_counts[fee_type] = fee_type_counts.get(fee_type, 0) + 1
            pl = int(pred.get("predicted_likes") or 0)
            pc = int(pred.get("predicted_comments") or 0)
            pv = int(pred.get("predicted_views") or 0) if plat == "youtube_india" else 0
            exp_likes += pl
            exp_comments += pc
            exp_views += pv
            exp_likes_lo += int(unc.get("likes_lower") or 0)
            exp_likes_hi += int(unc.get("likes_upper") or 0)

            p_agg = by_platform.setdefault(
                plat,
                {
                    "selected_count": 0,
                    "allocated_budget": 0.0,
                    "expected_likes": 0,
                    "expected_comments": 0,
                    "expected_views": 0,
                    "likes_lower_sum": 0,
                    "likes_upper_sum": 0,
                    "views_lower_sum": 0,
                    "views_upper_sum": 0,
                },
            )
            p_agg["selected_count"] += 1
            p_agg["allocated_budget"] = round(p_agg["allocated_budget"] + cost, 2)
            p_agg["expected_likes"] += pl
            p_agg["expected_comments"] += pc
            p_agg["expected_views"] += pv
            p_agg["likes_lower_sum"] += int(unc.get("likes_lower") or 0)
            p_agg["likes_upper_sum"] += int(unc.get("likes_upper") or 0)
            if plat == "youtube_india":
                p_agg["views_lower_sum"] += int(unc.get("views_lower") or 0)
                p_agg["views_upper_sum"] += int(unc.get("views_upper") or 0)

            entry_base["allocated_budget"] = cost
            if plat == "youtube_india":
                entry_base["selection_reason"] = (
                    f"Selected by MILP optimizer ({obj_norm}, {basis_map.get(idx)}): "
                    f"predicted {pred.get('predicted_views')} views & {pred.get('predicted_likes')} likes, "
                    f"risk={audit['risk_level']}, trend_relevance={c.get('trend_relevance_score')}."
                )
            else:
                entry_base["selection_reason"] = (
                    f"Selected by MILP optimizer ({obj_norm}, {basis_map.get(idx)}): "
                    f"predicted {pred.get('predicted_likes')} likes, {pred.get('predicted_comments')} comments, "
                    f"risk={audit['risk_level']}, trend_relevance={c.get('trend_relevance_score')}."
                )
            selected_creators.append(entry_base)
        else:
            entry_base["rejection_reason"] = rejection_reasons.get(idx, "Not selected.")
            rejected_creators.append(entry_base)

    # Sort by objective value descending so top cross-platform picks appear first
    selected_creators.sort(key=lambda c: (c.get("allocated_budget") or 0.0, int(c.get("predicted_likes") or 0)), reverse=True)

    alt_indices, _, _ = _solve_milp_selection(
        candidates, budget=budget * 0.80, max_creator_share=max_creator_share,
        exclude_elevated_risk=True, objective=obj_norm,
    )
    alt_cost = sum(float(candidates[i]["cost"]) for i in alt_indices)
    alt_likes = sum(int(candidates[i]["prediction"].get("predicted_likes") or 0) for i in alt_indices)
    alt_views = sum(
        int(candidates[i]["prediction"].get("predicted_views") or 0)
        for i in alt_indices
        if str(candidates[i].get("platform") or "").lower() == "youtube_india"
    )

    return {
        "optimizer": "scipy-milp-v2-cross-platform",
        "objective_used": obj_norm,
        "comparability_note": (
            "Instagram likes and YouTube views are NEVER summed or equated. "
            + (
                f"Awareness mode weights YT reach conservatively at {YT_AWARENESS_VIEW_EQ}*views + likes vs. IG likes + 5*comments."
                if obj_norm == "awareness"
                else "Conversions mode compares strictly likes (YT) vs. likes + 5*comments (IG)."
            )
        ),
        "total_budget": round(float(budget), 2),
        "allocated_budget": round(total_cost, 2),
        "remaining_budget": round(float(budget) - total_cost, 2),
        "estimated_fee_range_total": {
            "min_inr": round(total_fee_min, 2),
            "midpoint_inr": round(total_cost, 2),
            "max_inr": round(total_fee_max, 2),
            "max_fee_exceeds_budget": bool(total_fee_max > float(budget)),
            "max_fee_overage_inr": round(max(0.0, total_fee_max - float(budget)), 2),
        },
        "fee_transparency_summary": {
            "verified_quote_count": fee_type_counts.get("verified_creator_quote", 0),
            "licensed_pricing_count": fee_type_counts.get("licensed_third_party_pricing", 0),
            "unverified_estimate_count": fee_type_counts.get("internal_heuristic_estimate", 0),
            "max_fee_exceeds_budget": bool(total_fee_max > float(budget)),
            "pricing_note": (
                (
                    f"Unverified internal heuristic estimates are planning midpoints, NOT confirmed creator asking prices. "
                    + (
                        f"WARNING: Upper-bound fee scenario ({total_fee_max:,.0f} INR) exceeds campaign budget ({float(budget):,.0f} INR) by {total_fee_max - float(budget):,.0f} INR — verify actual quotes before booking."
                        if total_fee_max > float(budget)
                        else f"Upper-bound fee scenario ({total_fee_max:,.0f} INR) stays within campaign budget ({float(budget):,.0f} INR)."
                    )
                )
                if fee_type_counts.get("internal_heuristic_estimate", 0) > 0
                else "All selected creator fees reflect verified quotes or licensed pricing data."
            ),
        },
        "selected_creators": selected_creators,
        "rejected_creators": rejected_creators,
        "expected_campaign_performance": {
            "expected_total_likes": exp_likes,
            "expected_total_comments": exp_comments,
            "expected_total_youtube_views": exp_views,
            "likes_uncertainty_range": {"lower": exp_likes_lo, "upper": exp_likes_hi},
            "by_platform": by_platform,
        },
        "alternative_scenarios": [
            {
                "name": "conservative_80pct_budget",
                "budget_cap": round(float(budget) * 0.80, 2),
                "allocated_budget": round(alt_cost, 2),
                "selected_count": len(alt_indices),
                "expected_total_likes": alt_likes,
                "expected_total_youtube_views": alt_views,
            }
        ],
    }
