"""Inference service for SpendWise Influencer Intel (India-first, zero TikTok).

Defaults to `influencer-intel-v3` (multi-platform lift-over-median + Split CQR
80% prediction intervals across Instagram, YouTube India, and Facebook).
Also supports backward-compatible loading of `influencer-intel-v2` and `v1`.
"""

from __future__ import annotations

import argparse
import json
import math
import re
from functools import lru_cache
from pathlib import Path
from typing import Any

import joblib
import numpy as np
import pandas as pd

try:
    from ml.src.features import (
        extract_reels_inference_row,
        extract_zenodo_inference_row,
    )
    from ml.src.train_influencer_intel_v3 import follower_tier_code
except ImportError:
    from features import (
        extract_reels_inference_row,
        extract_zenodo_inference_row,
    )
    from train_influencer_intel_v3 import follower_tier_code

DEFAULT_ARTIFACT_V1 = Path("ml/artifacts/influencer_intel_v1.joblib")
DEFAULT_ARTIFACT_V2 = Path("ml/artifacts/influencer_intel_v2.joblib")
DEFAULT_ARTIFACT_V3 = Path("ml/artifacts/influencer_intel_v3.joblib")
DEFAULT_ARTIFACT_V4 = Path("ml/artifacts/influencer_intel_v4.joblib")
DEFAULT_ARTIFACT_V5_EXP = Path("ml/artifacts/influencer_intel_v5_exp.joblib")

SUPPORTED_MODEL_VERSIONS = {
    "influencer-intel-v5-exp": DEFAULT_ARTIFACT_V5_EXP,
    "influencer-intel-v4": DEFAULT_ARTIFACT_V4,
    "influencer-intel-v3": DEFAULT_ARTIFACT_V3,
    "influencer-intel-v2": DEFAULT_ARTIFACT_V2,
    "influencer-intel-v1": DEFAULT_ARTIFACT_V1,
}
SUPPORTED_MODEL_VERSION = "influencer-intel-v4"


@lru_cache(maxsize=4)
def load_artifact_bundle(artifact_path: str) -> dict[str, Any]:
    """Load and cache a trained Influencer Intel joblib artifact."""
    path = Path(artifact_path)
    if not path.exists():
        raise FileNotFoundError(
            f"Model artifact not found at '{path}'. Run ml/src/train_influencer_intel_v3.py first."
        )
    bundle = joblib.load(path)
    if "models" not in bundle or "model_version" not in bundle:
        raise ValueError(f"Invalid model artifact structure in '{path}'.")
    return bundle


def _safe_log1p(val: Any) -> float:
    if val is None or isinstance(val, bool):
        return np.nan
    try:
        fval = float(val)
    except (TypeError, ValueError):
        return np.nan
    if not math.isfinite(fval) or fval < 0:
        return np.nan
    return float(np.log1p(fval))


def _ensure_finite_count_triple(pred_raw: float, lo_raw: float, hi_raw: float) -> tuple[int, int, int]:
    """Convert log1p bounds to finite, non-negative, monotonic integer counts."""
    if not (math.isfinite(pred_raw) and math.isfinite(lo_raw) and math.isfinite(hi_raw)):
        raise ValueError("Model produced non-finite prediction output.")
    pred_cnt = max(0, int(round(float(np.expm1(np.clip(pred_raw, 0.0, 20.0))))))
    lo_cnt = max(0, int(round(float(np.expm1(np.clip(lo_raw, 0.0, 20.0))))))
    hi_cnt = max(pred_cnt, int(round(float(np.expm1(np.clip(hi_raw, 0.0, 20.0))))))
    lo_cnt = min(lo_cnt, pred_cnt)
    return pred_cnt, lo_cnt, hi_cnt


def _predict_v5_exp_entry(
    entry: dict[str, Any],
    row_dict: dict[str, float],
    raw_baseline_log: float | None = None,
    follower_tier: int | None = None,
    use_mondrian: bool = True,
    force_model_key: str | None = None,
) -> tuple[int, int, int]:
    """Predict count + independent-cal CQR 80% interval for a v5-exp task dict."""
    feature_cols = entry["feature_cols"]
    X = pd.DataFrame([{col: row_dict.get(col, np.nan) for col in feature_cols}], columns=feature_cols)

    tier_map: dict[int, float] = entry["tier_prior_map"]
    if raw_baseline_log is not None and np.isfinite(raw_baseline_log):
        base_val = float(raw_baseline_log)
    elif follower_tier is not None and int(follower_tier) in tier_map:
        base_val = float(tier_map[int(follower_tier)])
    else:
        base_val = float(tier_map.get(-1, 5.0))

    p_models = entry["point_models"]
    if force_model_key and force_model_key in p_models:
        pred_delta = float(p_models[force_model_key].predict(X)[0])
    else:
        keys = entry["model_keys"]
        weights = entry["blend_weights"]
        pred_delta = sum(float(w) * float(p_models[k].predict(X)[0]) for w, k in zip(weights, keys))

    mq = entry["multiquantile_model"]
    q_vals = np.asarray(mq.predict(X), dtype=float)[0]
    global_adj = float(entry["cqr_global_cal_indep"])
    mondrian_map = entry.get("cqr_mondrian_cal_indep") or {}
    if use_mondrian and follower_tier is not None and int(follower_tier) in mondrian_map:
        cqr_adj = float(mondrian_map[int(follower_tier)])
    else:
        cqr_adj = global_adj

    pred_raw = base_val + pred_delta
    lo_raw = min(base_val + float(q_vals[0]) - cqr_adj, pred_raw)
    hi_raw = max(base_val + float(q_vals[2]) + cqr_adj, pred_raw)
    return _ensure_finite_count_triple(pred_raw, lo_raw, hi_raw)


def _predict_v5_exp_ridge_meta(
    routed_entry: dict[str, Any],
    row_dict: dict[str, float],
) -> tuple[int, int, int]:
    """Regime 0 cold-start prediction using Ridge metadata-only model + indep-cal residual band."""
    meta_cols = routed_entry["meta_feature_cols"]
    X_meta = pd.DataFrame([{col: row_dict.get(col, np.nan) for col in meta_cols}], columns=meta_cols)
    pred_raw = float(routed_entry["ridge_meta_model"].predict(X_meta)[0])
    hw = float(routed_entry["regime_0_cqr_half_width_log"])
    return _ensure_finite_count_triple(pred_raw, pred_raw - hw, pred_raw + hw)


def _predict_v5_exp_post_performance(
    features: dict[str, Any],
    bundle: dict[str, Any],
    platform: str,
    has_followers: bool,
    followers_val: float | None,
    has_history: bool,
    has_video_inputs: bool,
) -> dict[str, Any]:
    """Run opt-in influencer-intel-v5-exp inference with explicit routing & v4 fallback."""
    models = bundle["models"]
    v4_bundle: dict[str, Any] | None = None

    def _get_v4_models() -> dict[str, Any]:
        nonlocal v4_bundle
        if v4_bundle is None:
            v4_bundle = load_artifact_bundle(str(DEFAULT_ARTIFACT_V4))
        return v4_bundle["models"]

    result: dict[str, Any] = {
        "predicted_views": None,
        "predicted_likes": None,
        "predicted_comments": None,
        "predicted_shares": None,
        "predicted_engagement_rate": None,
        "platform_routed": platform,
        "uncertainty_method": "independent_cal_split_cqr_80pct",
        "model_version": bundle["model_version"],
        "input_quality": "limited",
        "uncertainty": {},
        "explanation_features": [],
        "submodels_used": [],
        "fallback_submodels_used": [],
        "routing_regime": None,
        "feature_contract": "pre_campaign_prediction",
        "limitations": [],
    }
    explanation_names: list[str] = []

    if platform in ("facebook", "youtube_shorts", "instagram_growth"):
        fb_res = predict_post_performance(features, model_version="influencer-intel-v4")
        fb_res["requested_model_version"] = bundle["model_version"]
        fb_res["fallback_submodels_used"] = list(fb_res.get("submodels_used", []))
        fb_res["limitations"] = [
            f"Platform '{platform}' is not in influencer-intel-v5-exp scope; delegated cleanly to influencer-intel-v4.",
            *fb_res.get("limitations", []),
        ]
        return fb_res

    if platform == "youtube_india":
        pred_mode = str(features.get("prediction_mode") or "pre_campaign").lower()
        is_nowcast = pred_mode == "nowcast"
        result["feature_contract"] = "post_publication_nowcasting" if is_nowcast else "pre_campaign_prediction"
        v_key = "youtube_india_views_nowcast" if is_nowcast else "youtube_india_views_pre_campaign"
        l_key = "youtube_india_likes_nowcast" if is_nowcast else "youtube_india_likes_pre_campaign"

        # Build YT row without synthesizing views from likes * 25.0 in v5-exp
        yt_features = dict(features)
        hist_views_provided = np.isfinite(_safe_log1p(features.get("historical_avg_views")))
        hist_likes_provided = np.isfinite(_safe_log1p(features.get("historical_avg_likes")))
        yt_row, _, base_l = _extract_yt_india_row(yt_features)
        base_v = _safe_log1p(features.get("historical_avg_views")) if hist_views_provided else None
        if not hist_views_provided:
            yt_row["v_last"] = np.nan
            yt_row["v_hist_mean"] = np.nan
            yt_row["v_hist_median"] = np.nan
            yt_row["v_roll3_mean"] = np.nan
            yt_row["v_roll5_med"] = np.nan
            yt_row["v_roll10_med"] = np.nan
            yt_row["v_to_l_past_diff"] = np.nan
            result["limitations"].append(
                "historical_avg_views omitted; v5-exp used training-split median prior instead of a synthetic likes*25 proxy."
            )
        if not hist_likes_provided:
            base_l = None

        vp, vlo, vhi = _predict_v5_exp_entry(models[v_key], yt_row, base_v, use_mondrian=False)
        lp, llo, lhi = _predict_v5_exp_entry(models[l_key], yt_row, base_l, use_mondrian=False)
        result["predicted_views"] = vp
        result["predicted_likes"] = lp
        result["uncertainty"].update({"views_lower": vlo, "views_upper": vhi, "likes_lower": llo, "likes_upper": lhi})
        result["submodels_used"].extend([v_key, l_key])
        explanation_names.extend([x["feature"] for x in models[v_key].get("top_features", [])])
        result["limitations"].append(
            "YouTube India heads trained on 2017-2018 INvideos.csv (16,307 unique trending videos; 7.78% warm rows have prior trending_dt > current publish_dt)."
        )
        if not is_nowcast:
            result["limitations"].append(
                "Pre-campaign contract excludes post-publish features (log_age_hours, ratings_disabled, comments_disabled)."
            )
        result["input_quality"] = "good" if (hist_views_provided and hist_likes_provided) else "partial"
    else:
        # Primary: Instagram (v5-exp cold-start router + fixed creator-safe sponsored heads)
        if has_followers:
            ig_row, base_l, base_c, ft = _extract_ig_v3_row(features)
            is_sponsored = bool(features.get("is_sponsored", False))
            raw_prior = features.get("prior_post_count", 0)
            try:
                prior_n = int(raw_prior or 0)
            except (TypeError, ValueError):
                prior_n = 0
            if prior_n < 0:
                raise ValueError("`prior_post_count` cannot be negative.")
            valid_base_l = base_l is not None and math.isfinite(base_l)

            if is_sponsored and (followers_val is not None and followers_val < 100_000):
                # Use global independent-cal CQR on sponsored likes (avoids small-n tier_3 Mondrian blowup)
                lp, llo, lhi = _predict_v5_exp_entry(
                    models["instagram_sponsored_likes"], ig_row, None, follower_tier=ft, use_mondrian=False
                )
                cp, clo, chi = _predict_v5_exp_entry(
                    models["instagram_sponsored_comments"], ig_row, None, follower_tier=ft, use_mondrian=False
                )
                result["routing_regime"] = "sponsored_creator_safe_no_id_order"
                result["submodels_used"].extend(["instagram_sponsored_likes", "instagram_sponsored_comments"])
                explanation_names.extend([x["feature"] for x in models["instagram_sponsored_likes"].get("top_features", [])])
                result["limitations"].append(
                    "Creator-safe sponsored model (Zenodo 5082114, stratified creator-disjoint split) uses global independent-cal CQR; excludes media-ID chronological history."
                )
                result["limitations"].append(
                    "Snapshot follower counts reflect collection time; comments interval over-covers (~87%) due to 45.6% zero comments."
                )
            else:
                routed = models["instagram_likes_routed"]
                threshold_k = int(routed["routing_policy"]["threshold_K"])
                if prior_n == 0 or not valid_base_l:
                    lp, llo, lhi = _predict_v5_exp_ridge_meta(routed, ig_row)
                    result["routing_regime"] = "regime_0_cold_start_ridge_meta"
                    result["submodels_used"].append("instagram_likes_routed:ridge_meta_only")
                    explanation_names.extend(routed["meta_feature_cols"][:6])
                    result["limitations"].append(
                        "Cold-start Regime 0 (Ridge metadata-only) used because prior_post_count==0 or historical_avg_likes was absent/non-finite; wide 80% interval reflects cold-start uncertainty."
                    )
                elif prior_n < threshold_k:
                    lp, llo, lhi = _predict_v5_exp_entry(
                        routed["warm_lift_bundle"], ig_row, base_l, follower_tier=ft,
                        use_mondrian=True, force_model_key="catboost",
                    )
                    result["routing_regime"] = f"regime_1_early_history_catboost_lift_lt_{threshold_k}"
                    result["submodels_used"].append("instagram_likes_routed:catboost_lift")
                    explanation_names.extend([x["feature"] for x in routed["warm_lift_bundle"].get("top_features", [])])
                else:
                    lp, llo, lhi = _predict_v5_exp_entry(
                        routed["warm_lift_bundle"], ig_row, base_l, follower_tier=ft, use_mondrian=True
                    )
                    result["routing_regime"] = f"regime_2_sufficient_history_stacked_lift_ge_{threshold_k}"
                    result["submodels_used"].append("instagram_likes_routed:stacked_ridge_gbdt_lift")
                    explanation_names.extend([x["feature"] for x in routed["warm_lift_bundle"].get("top_features", [])])

                # Non-sponsored / macro+ comments head not retrained in v5-exp -> explicit v4 fallback
                v4_models = _get_v4_models()
                cp, clo, chi = _predict_v3_lift_cqr(v4_models["instagram_comments"], ig_row, base_c, follower_tier=ft)
                result["fallback_submodels_used"].append("v4:instagram_comments")
                result["limitations"].append(
                    "instagram_comments was not retrained in v5-exp; delegated cleanly to influencer-intel-v4."
                )
                result["limitations"].append(
                    "Zenodo 18965670 snapshot follower counts reflect collection time; source artists skew larger than Indian micro-creators."
                )

            result["predicted_likes"] = lp
            result["predicted_comments"] = cp
            result["uncertainty"].update({"likes_lower": llo, "likes_upper": lhi, "comments_lower": clo, "comments_upper": chi})
            if followers_val and followers_val > 0:
                result["predicted_engagement_rate"] = round((lp + cp) / followers_val, 6)
        else:
            result["limitations"].append(
                "Follower count not provided; Instagram likes, comments, and engagement rate omitted."
            )

        if has_video_inputs or not has_followers:
            yt_features = dict(features)
            hist_views_provided = np.isfinite(_safe_log1p(features.get("historical_avg_views")))
            yt_row, _, _ = _extract_yt_india_row(yt_features)
            base_v = _safe_log1p(features.get("historical_avg_views")) if hist_views_provided else None
            if not hist_views_provided:
                yt_row["v_last"] = np.nan
                yt_row["v_hist_mean"] = np.nan
                yt_row["v_hist_median"] = np.nan
                yt_row["v_roll3_mean"] = np.nan
                yt_row["v_roll5_med"] = np.nan
                yt_row["v_roll10_med"] = np.nan
                yt_row["v_to_l_past_diff"] = np.nan
            vp, vlo, vhi = _predict_v5_exp_entry(models["youtube_india_views_pre_campaign"], yt_row, base_v, use_mondrian=False)
            result["predicted_views"] = vp
            result["uncertainty"].update({"views_lower": vlo, "views_upper": vhi})
            result["submodels_used"].append("youtube_india_views_pre_campaign")
            result["limitations"].append(
                "Video views estimate uses pre-campaign YouTube India model (no post-publish features) as a cross-platform reach proxy."
            )

        valid_hist_l = np.isfinite(_safe_log1p(features.get("historical_avg_likes")))
        if has_followers and valid_hist_l and (int(features.get("prior_post_count", 0) or 0) > 0):
            result["input_quality"] = "good"
        elif has_followers or has_video_inputs:
            result["input_quality"] = "partial"

    seen: set[str] = set()
    deduped = []
    for f in explanation_names:
        if f not in seen:
            seen.add(f)
            deduped.append(f)
    result["explanation_features"] = deduped[:6]
    return result


def _predict_v3_lift_cqr(
    entry: dict[str, Any],
    row_dict: dict[str, float],
    raw_baseline_log: float | None,
    follower_tier: int | None = None,
    is_log_target: bool = True,
) -> tuple[float | int, float | int, float | int]:
    """Predict lift over creator recent median + Mondrian/Global Split CQR 80% interval."""
    feature_cols = entry["feature_cols"]
    X = pd.DataFrame([{col: row_dict.get(col, np.nan) for col in feature_cols}], columns=feature_cols)

    tier_map: dict[int, float] = entry["tier_prior_map"]
    if raw_baseline_log is not None and np.isfinite(raw_baseline_log):
        base_val = float(raw_baseline_log)
    elif follower_tier is not None and int(follower_tier) in tier_map:
        base_val = float(tier_map[int(follower_tier)])
    else:
        base_val = float(tier_map.get(-1, 5.0 if is_log_target else 0.0))

    mode = entry["point_mode"]
    p_models = entry["point_models"]
    if mode == "weighted_stack":
        keys = entry["model_keys"]
        weights = entry["blend_weights"]
        pred_lift = sum(float(w) * float(p_models[k].predict(X)[0]) for w, k in zip(weights, keys))
    elif mode == "multiquantile_q50":
        pred_lift = float(np.asarray(p_models["multiquantile"].predict(X))[0, 1])
    elif mode == "ensemble":
        pred_lift = float(np.mean([float(m.predict(X)[0]) for m in p_models.values()]))
    else:
        first_model = next(iter(p_models.values()))
        pred_lift = float(first_model.predict(X)[0])

    mq = entry["multiquantile_model"]
    mondrian_map = entry.get("mondrian_cqr_adjustments_log") or {}
    cqr_adj = float(mondrian_map.get(int(follower_tier), entry["cqr_adjustment_log"])) if follower_tier is not None else float(entry["cqr_adjustment_log"])
    q_vals = np.asarray(mq.predict(X), dtype=float)[0]

    pred_raw = base_val + pred_lift
    lo_raw = min(base_val + float(q_vals[0]) - cqr_adj, pred_raw)
    hi_raw = max(base_val + float(q_vals[2]) + cqr_adj, pred_raw)

    if not is_log_target:
        return round(pred_raw, 2), round(lo_raw, 2), round(hi_raw, 2)

    pred_cnt = int(round(float(np.expm1(np.clip(pred_raw, 0.0, 20.0)))))
    lo_cnt = int(round(float(np.expm1(np.clip(lo_raw, 0.0, 20.0)))))
    hi_cnt = int(round(float(np.expm1(np.clip(hi_raw, 0.0, 20.0)))))
    return max(pred_cnt, 0), max(lo_cnt, 0), max(hi_cnt, pred_cnt)


def _extract_ig_v3_row(payload: dict[str, Any]) -> tuple[dict[str, float], float | None, float | None, int]:
    followers = max(float(payload["followers"]), 0.0)
    ft = follower_tier_code(followers)
    hist_l = payload.get("historical_avg_likes")
    med_l = payload.get("historical_median_likes", hist_l)
    hist_c = payload.get("historical_avg_comments")
    med_c = payload.get("historical_median_comments", hist_c)
    last_l = payload.get("last_post_likes", hist_l)
    last_c = payload.get("last_post_comments", hist_c)
    prior_n = float(payload.get("prior_post_count", 0) or 0)

    log_l_mean = _safe_log1p(hist_l)
    log_l_med = _safe_log1p(med_l)
    log_c_mean = _safe_log1p(hist_c)
    log_c_med = _safe_log1p(med_c)
    log_l_last = _safe_log1p(last_l)
    log_c_last = _safe_log1p(last_c)

    er = np.nan
    if followers > 0 and hist_l is not None:
        er = (float(hist_l) + float(hist_c or 0.0)) / followers

    caption = str(payload.get("caption") or payload.get("description") or "")
    hashtags = payload.get("hashtags") or []
    hashtag_count = len(hashtags) if isinstance(hashtags, list) else int(payload.get("hashtag_count", 0) or 0)
    post_hour = int(payload.get("post_hour", 12) or 12)
    post_dow = int(payload.get("post_dayofweek", 2) or 2)
    t_since = payload.get("time_since_last_post_hours")
    has_hist = float(1 if prior_n > 0 or hist_l is not None else 0)
    l_std = float(payload["historical_log_likes_std"]) if payload.get("historical_log_likes_std") is not None else np.nan
    c_std = float(payload["historical_log_comments_std"]) if payload.get("historical_log_comments_std") is not None else np.nan

    row = {
        "log_followers": float(np.log1p(followers)),
        "followers_zero_flag": float(1 if followers == 0 else 0),
        "follower_tier": float(ft),
        "is_sponsored": float(1 if payload.get("is_sponsored", False) else 0),
        "is_video": float(1 if payload.get("is_video", False) or str(payload.get("product_type", "")).lower() in ("clips", "reel", "video") else 0),
        "is_carousel": float(1 if payload.get("is_carousel", False) else 0),
        "log_post_images": float(np.log1p(max(float(payload.get("post_images", 1) or 1), 0.0))),
        "log_caption_len": float(np.log1p(len(caption))),
        "hashtag_count": float(hashtag_count),
        "has_hashtags": float(1 if hashtag_count > 0 else 0),
        "post_hour": float(post_hour),
        "post_dow": float(post_dow),
        "is_weekend": float(1 if post_dow >= 5 else 0),
        "hour_sin": float(np.sin(2 * np.pi * post_hour / 24.0)),
        "hour_cos": float(np.cos(2 * np.pi * post_hour / 24.0)),
        "dow_sin": float(np.sin(2 * np.pi * post_dow / 7.0)),
        "dow_cos": float(np.cos(2 * np.pi * post_dow / 7.0)),
        "prior_post_count": prior_n,
        "has_prior_history": has_hist,
        "log_hours_since_prev": _safe_log1p(t_since) if t_since is not None else np.nan,
        "posting_freq_7d": float(payload["posting_frequency_7d"]) if payload.get("posting_frequency_7d") is not None else np.nan,
        "posting_freq_30d": float(payload["posting_frequency_30d"]) if payload.get("posting_frequency_30d") is not None else np.nan,
        "l_last": log_l_last,
        "l_hist_mean": log_l_mean,
        "l_hist_median": log_l_med,
        "l_hist_std": l_std,
        "l_roll3_mean": log_l_mean,
        "l_roll5_mean": log_l_mean,
        "l_roll5_med": log_l_med,
        "l_roll10_med": log_l_med,
        "l_roll20_mean": log_l_mean,
        "l_roll5_std": l_std,
        "l_roll10_std": l_std,
        "l_roll10_iqr": np.nan,
        "l_momentum_5v20": float(payload.get("likes_momentum", 0.0) or 0.0) if has_hist else np.nan,
        "l_last_vs_med10": (log_l_last - log_l_med) if (np.isfinite(log_l_last) and np.isfinite(log_l_med)) else np.nan,
        "l_fmt_vs_all": 0.0 if has_hist else np.nan,
        "c_last": log_c_last,
        "c_hist_mean": log_c_mean,
        "c_hist_median": log_c_med,
        "c_hist_std": c_std,
        "c_roll5_med": log_c_med,
        "c_roll10_med": log_c_med,
        "c_roll5_std": c_std,
        "c_roll10_std": c_std,
        "c_momentum_5v20": float(payload.get("comments_momentum", 0.0) or 0.0) if has_hist else np.nan,
        "c_fmt_vs_all": 0.0 if has_hist else np.nan,
        "er_hist_mean": er,
        "er_roll5_mean": er,
        "er_last": er,
        "l_c_ratio_past": (log_c_med - log_l_med) if (np.isfinite(log_c_med) and np.isfinite(log_l_med)) else np.nan,
    }
    base_l = log_l_med if np.isfinite(log_l_med) else None
    base_c = log_c_med if np.isfinite(log_c_med) else None
    return row, base_l, base_c, ft


def _extract_yt_india_row(payload: dict[str, Any]) -> tuple[dict[str, float], float | None, float | None]:
    hist_v = payload.get("historical_avg_views")
    if hist_v is None and payload.get("historical_avg_likes") is not None:
        # Rough Indian video view-to-like proxy (~25x) ONLY when views history is omitted
        hist_v = float(payload["historical_avg_likes"]) * 25.0
    hist_l = payload.get("historical_avg_likes")
    title = str(payload.get("title") or payload.get("caption") or "")
    desc = str(payload.get("description") or payload.get("caption") or "")
    hashtags = payload.get("hashtags") or []
    tag_count = len(hashtags) if isinstance(hashtags, list) else int(payload.get("hashtag_count", 0) or 0)
    post_hour = int(payload.get("post_hour", 12) or 12)
    post_dow = int(payload.get("post_dayofweek", 2) or 2)
    age_hrs = float(payload.get("video_age_hours", 48.0) or 48.0)
    prior_n = float(payload.get("prior_post_count", 0) or 0)

    log_v = _safe_log1p(hist_v)
    log_l = _safe_log1p(hist_l)

    row = {
        "log_age_hours": float(np.log1p(max(age_hrs, 1.0))),
        "category_id": float(payload.get("category_id", 26) or 26),  # 26=Howto & Style
        "comments_disabled": float(1 if payload.get("comments_disabled", False) else 0),
        "ratings_disabled": float(1 if payload.get("ratings_disabled", False) else 0),
        "title_char_len": float(len(title)),
        "title_word_count": float(len(title.split())),
        "title_has_caps_ratio": float(sum(1 for c in title if c.isupper()) / max(len(title), 1)),
        "title_has_excl": float(title.count("!")),
        "title_has_indic_script": float(1 if re.search(r"[\u0900-\u0D7F]", title) else 0),
        "log_desc_len": float(np.log1p(len(desc))),
        "desc_has_link": float(1 if "http" in desc.lower() else 0),
        "tag_count": float(tag_count),
        "publish_hour": float(post_hour),
        "publish_dow": float(post_dow),
        "is_weekend": float(1 if post_dow >= 5 else 0),
        "hour_sin": float(np.sin(2 * np.pi * post_hour / 24.0)),
        "hour_cos": float(np.cos(2 * np.pi * post_hour / 24.0)),
        "dow_sin": float(np.sin(2 * np.pi * post_dow / 7.0)),
        "dow_cos": float(np.cos(2 * np.pi * post_dow / 7.0)),
        "prior_post_count": prior_n,
        "has_prior_history": float(1 if prior_n > 0 or hist_v is not None else 0),
        "log_hours_since_prev": _safe_log1p(payload.get("time_since_last_post_hours")) if payload.get("time_since_last_post_hours") is not None else np.nan,
        "v_last": log_v,
        "v_hist_mean": log_v,
        "v_hist_median": log_v,
        "v_hist_std": np.nan,
        "v_roll3_mean": log_v,
        "v_roll5_med": log_v,
        "v_roll10_med": log_v,
        "v_roll5_std": np.nan,
        "v_momentum_5v20": 0.0 if np.isfinite(log_v) else np.nan,
        "l_last": log_l,
        "l_hist_median": log_l,
        "l_roll5_med": log_l,
        "l_roll10_med": log_l,
        "l_roll5_std": np.nan,
        "l_momentum_5v20": 0.0 if np.isfinite(log_l) else np.nan,
        "v_to_l_past_diff": (log_l - log_v) if (np.isfinite(log_l) and np.isfinite(log_v)) else np.nan,
    }
    return row, (log_v if np.isfinite(log_v) else None), (log_l if np.isfinite(log_l) else None)


def _extract_fb_row(payload: dict[str, Any]) -> tuple[dict[str, float], float | None, float | None]:
    stype = str(payload.get("status_type", payload.get("product_type", "photo"))).lower()
    pub_hour = int(payload.get("post_hour", 12) or 12)
    pub_dow = int(payload.get("post_dayofweek", 2) or 2)
    pub_month = int(payload.get("post_month", 6) or 6)
    hist_r = _safe_log1p(payload.get("historical_avg_reactions", payload.get("historical_avg_likes")))
    hist_s = _safe_log1p(payload.get("historical_avg_shares"))
    row = {
        "is_video": float(1 if "video" in stype else 0),
        "is_photo": float(1 if "photo" in stype or "image" in stype else 0),
        "is_link": float(1 if "link" in stype else 0),
        "is_status": float(1 if "status" in stype else 0),
        "pub_hour": float(pub_hour),
        "pub_dow": float(pub_dow),
        "pub_month": float(pub_month),
        "is_weekend": float(1 if pub_dow >= 5 else 0),
        "hour_sin": float(np.sin(2 * np.pi * pub_hour / 24.0)),
        "hour_cos": float(np.cos(2 * np.pi * pub_hour / 24.0)),
        "dow_sin": float(np.sin(2 * np.pi * pub_dow / 7.0)),
        "dow_cos": float(np.cos(2 * np.pi * pub_dow / 7.0)),
        "log_hours_since_prev": np.nan,
        "r_last": hist_r,
        "r_roll5_med": hist_r,
        "r_roll10_med": hist_r,
        "r_roll20_mean": hist_r,
        "r_roll10_std": np.nan,
        "r_momentum_5v20": 0.0 if np.isfinite(hist_r) else np.nan,
        "r_fmt_med": hist_r,
        "s_last": hist_s,
        "s_roll10_med": hist_s,
        "s_roll10_std": np.nan,
        "s_fmt_med": hist_s,
    }
    return row, (hist_r if np.isfinite(hist_r) else None), (hist_s if np.isfinite(hist_s) else None)


def extract_v2_inference_row(payload: dict[str, Any]) -> dict[str, float]:
    """Legacy helper retained for v2 artifact inference."""
    base = extract_zenodo_inference_row(payload)
    caption = str(payload.get("caption") or payload.get("description") or "")
    hashtags = payload.get("hashtags") or []
    hashtag_count = len(hashtags) if isinstance(hashtags, list) else int(payload.get("hashtag_count", 0) or 0)
    post_hour = int(payload.get("post_hour", 12) or 12)
    post_dow = int(payload.get("post_dayofweek", 2) or 2)
    time_since_hrs = payload.get("time_since_last_post_hours")
    log_time_since = float(np.log1p(max(float(time_since_hrs), 0.0))) if time_since_hrs is not None else np.nan
    freq_30d = float(payload.get("posting_frequency_30d", np.nan)) if payload.get("posting_frequency_30d") is not None else np.nan
    return {
        **base,
        "is_carousel": float(1 if payload.get("is_carousel", False) else 0),
        "is_ad": float(1 if payload.get("is_sponsored", False) or payload.get("is_ad", False) else 0),
        "comments_disabled": float(1 if payload.get("comments_disabled", False) else 0),
        "caption_char_len": float(len(caption)),
        "caption_word_count": float(len(caption.split())),
        "has_caption": float(1 if len(caption) > 0 else 0),
        "hashtag_count": float(hashtag_count),
        "mention_count": float(payload.get("mention_count", 0) or 0),
        "tagged_user_count": float(payload.get("tagged_user_count", 0) or 0),
        "post_hour": float(post_hour),
        "post_dayofweek": float(post_dow),
        "is_weekend": float(1 if post_dow >= 5 else 0),
        "hour_sin": float(np.sin(2 * np.pi * post_hour / 24.0)),
        "hour_cos": float(np.cos(2 * np.pi * post_hour / 24.0)),
        "dow_sin": float(np.sin(2 * np.pi * post_dow / 7.0)),
        "dow_cos": float(np.cos(2 * np.pi * post_dow / 7.0)),
        "log_time_since_last_post_hours": log_time_since,
        "posting_frequency_30d": freq_30d,
    }


def _predict_legacy_with_interval(model_entry: dict[str, Any], row_dict: dict[str, float]) -> tuple[int, int, int]:
    feature_cols = model_entry["feature_cols"]
    X = pd.DataFrame([{col: row_dict.get(col, np.nan) for col in feature_cols}], columns=feature_cols)
    pred_log = float(model_entry["pipeline"].predict(X)[0])
    offsets = model_entry["interval_offsets_log"]
    pred_cnt = int(round(float(np.expm1(np.clip(pred_log, 0.0, 20.0)))))
    lo_cnt = int(round(float(np.expm1(np.clip(pred_log + float(offsets["lower_q10"]), 0.0, 20.0)))))
    hi_cnt = int(round(float(np.expm1(np.clip(pred_log + float(offsets["upper_q90"]), 0.0, 20.0)))))
    return max(pred_cnt, 0), max(lo_cnt, 0), max(hi_cnt, pred_cnt)


def predict_post_performance(
    features: dict[str, Any],
    model_version: str = SUPPORTED_MODEL_VERSION,
    artifact_path: Path | None = None,
) -> dict[str, Any]:
    """Predict post performance with creator-specific Split CQR 80% prediction intervals."""
    if not isinstance(features, dict) or not features:
        raise ValueError("`features` must be a non-empty dictionary.")
    if model_version not in SUPPORTED_MODEL_VERSIONS:
        raise ValueError(
            f"Unsupported model_version '{model_version}'. Supported: {sorted(SUPPORTED_MODEL_VERSIONS)}."
        )

    resolved_path = artifact_path or SUPPORTED_MODEL_VERSIONS[model_version]
    if model_version == "influencer-intel-v5-exp" and not resolved_path.exists():
        fb_res = predict_post_performance(features, model_version="influencer-intel-v4")
        fb_res["requested_model_version"] = "influencer-intel-v5-exp"
        fb_res["fallback_submodels_used"] = list(fb_res.get("submodels_used", []))
        fb_res["limitations"] = [
            f"v5-exp artifact not found at '{resolved_path}'; fell back to influencer-intel-v4.",
            *fb_res.get("limitations", []),
        ]
        return fb_res

    bundle = load_artifact_bundle(str(resolved_path))
    models = bundle["models"]
    platform = str(features.get("platform") or "instagram").lower()

    has_followers = features.get("followers") is not None
    if has_followers:
        if isinstance(features["followers"], bool):
            raise ValueError("`followers` must be numeric when provided.")
        try:
            followers_val = float(features["followers"])
        except (TypeError, ValueError) as exc:
            raise ValueError("`followers` must be numeric when provided.") from exc
        if not math.isfinite(followers_val):
            raise ValueError("`followers` must be finite when provided.")
        if followers_val < 0:
            raise ValueError("`followers` cannot be negative.")
    else:
        followers_val = None

    has_history = (
        features.get("historical_avg_likes") is not None
        or features.get("historical_avg_views") is not None
        or features.get("prior_post_count") is not None
    )
    has_video_inputs = any(
        features.get(k) is not None
        for k in ("caption", "description", "hashtags", "hashtag_count", "length_sec", "product_type", "historical_avg_views", "title")
    )

    if not has_followers and not has_video_inputs and platform not in ("facebook", "youtube_india"):
        raise ValueError(
            "Insufficient input features: provide `followers` (for Instagram likes/comments) "
            "and/or content/history features (for YouTube India views or Facebook engagement)."
        )

    # Experimental v5-exp path (explicit opt-in; v4 remains default)
    if bundle["model_version"] == "influencer-intel-v5-exp":
        return _predict_v5_exp_post_performance(
            features=features,
            bundle=bundle,
            platform=platform,
            has_followers=has_followers,
            followers_val=followers_val,
            has_history=has_history,
            has_video_inputs=has_video_inputs,
        )

    # Legacy v1/v2 path
    if bundle["model_version"] not in ("influencer-intel-v3", "influencer-intel-v4"):
        result: dict[str, Any] = {
            "predicted_views": None,
            "predicted_likes": None,
            "predicted_comments": None,
            "predicted_engagement_rate": None,
            "model_version": bundle["model_version"],
            "input_quality": "good" if (has_followers and has_history) else "partial",
            "uncertainty": {},
            "explanation_features": [],
            "limitations": [],
        }
        if has_followers and "zenodo_likes" in models and "zenodo_comments" in models:
            rfn = extract_v2_inference_row if bundle["model_version"] == "influencer-intel-v2" else extract_zenodo_inference_row
            zr = rfn(features)
            lp, llo, lhi = _predict_legacy_with_interval(models["zenodo_likes"], zr)
            cp, clo, chi = _predict_legacy_with_interval(models["zenodo_comments"], zr)
            result.update({"predicted_likes": lp, "predicted_comments": cp})
            result["uncertainty"].update({"likes_lower": llo, "likes_upper": lhi, "comments_lower": clo, "comments_upper": chi})
            if followers_val and followers_val > 0:
                result["predicted_engagement_rate"] = round((lp + cp) / followers_val, 6)
            result["explanation_features"] = [x["feature"] for x in models["zenodo_likes"].get("top_features", [])][:6]
        if "reels_views" in models and (has_video_inputs or not has_followers):
            rr = extract_reels_inference_row(features)
            vp, vlo, vhi = _predict_legacy_with_interval(models["reels_views"], rr)
            result["predicted_views"] = vp
            result["uncertainty"].update({"views_lower": vlo, "views_upper": vhi})
        return result

    # v3 India-first CQR path (Instagram, YouTube India, Facebook; zero TikTok)
    result = {
        "predicted_views": None,
        "predicted_likes": None,
        "predicted_comments": None,
        "predicted_shares": None,
        "predicted_engagement_rate": None,
        "platform_routed": platform,
        "uncertainty_method": "split_cqr_multiquantile_80pct",
        "model_version": bundle["model_version"],
        "input_quality": "limited",
        "uncertainty": {},
        "explanation_features": [],
        "submodels_used": [],
        "limitations": [],
    }
    explanation_names: list[str] = []

    if platform == "facebook":
        fb_row, base_r, base_s = _extract_fb_row(features)
        rp, rlo, rhi = _predict_v3_lift_cqr(models["facebook_reactions"], fb_row, base_r)
        sp, slo, shi = _predict_v3_lift_cqr(models["facebook_shares"], fb_row, base_s)
        result["predicted_likes"] = rp
        result["predicted_shares"] = sp
        result["uncertainty"].update({"likes_lower": rlo, "likes_upper": rhi, "shares_lower": slo, "shares_upper": shi})
        result["submodels_used"].extend(["facebook_reactions", "facebook_shares"])
        if followers_val and followers_val > 0:
            result["predicted_engagement_rate"] = round((rp + sp) / followers_val, 6)
        explanation_names.extend([x["feature"] for x in models["facebook_shares"].get("top_features", [])])
        result["limitations"].append(
            "Facebook model trained on UCI Facebook Live Sellers (7,050 fashion/cosmetic posts); Paid lift from UCI Facebook Metrics."
        )
    elif platform == "youtube_shorts" and "youtube_shorts_2026_views" in models:
        hist_v = _safe_log1p(features.get("historical_avg_views"))
        title = str(features.get("title") or features.get("caption") or "")
        s_row = {
            "log_duration": float(np.log1p(max(float(features.get("length_sec", 38.0) or 38.0), 1.0))),
            "fps": float(features.get("fps", 30.0) or 30.0),
            "title_len": float(len(title)),
            "title_words": float(len(title.split())),
            "has_excl": float(title.count("!")),
            "has_hash": float(title.count("#")),
            "dow": float(features.get("post_dayofweek", 2) or 2),
            "month_sin": float(np.sin(2 * np.pi * float(features.get("post_month", 6) or 6) / 12.0)),
            "month_cos": float(np.cos(2 * np.pi * float(features.get("post_month", 6) or 6) / 12.0)),
            "cat_code": float(features.get("cat_code", 0.0) or 0.0),
            "prior_post_count": float(features.get("prior_post_count", 0) or 0),
            "v_last": hist_v, "v_hist_mean": hist_v, "v_hist_median": hist_v,
            "v_roll5_med": hist_v, "v_roll10_med": hist_v, "v_roll5_std": np.nan,
        }
        vp, vlo, vhi = _predict_v3_lift_cqr(models["youtube_shorts_2026_views"], s_row, hist_v if np.isfinite(hist_v) else None)
        result["predicted_views"] = vp
        result["uncertainty"].update({"views_lower": vlo, "views_upper": vhi})
        result["submodels_used"].append("youtube_shorts_2026_views")
        result["limitations"].append("2025-2026 YouTube Shorts vertical views model (mxmprhd, CC-BY-4.0, 1,077 Shorts; small sample).")
    elif platform == "instagram_growth" and "instagram_follower_growth_2027" in models:
        f_val = max(float(features.get("followers") or 100_000.0), 1.0)
        ft = follower_tier_code(f_val)
        p7 = float(features.get("past_7d_bps", 0.0) or 0.0)
        p14 = float(features.get("past_14d_bps", p7) or p7)
        g_row = {
            "log_followers": float(np.log1p(f_val)), "follower_tier": float(ft),
            "is_india": float(1 if features.get("is_india", True) else 0),
            "is_person": float(1 if features.get("is_person", True) else 0),
            "cat_code": float(features.get("cat_code", 0.0) or 0.0),
            "past_3d_bps": float(features.get("past_3d_bps", p7) or p7),
            "past_7d_bps": p7, "past_14d_bps": p14,
            "past_vol_bps": float(features.get("past_vol_bps", 10.0) or 10.0),
            "dow": float(features.get("post_dayofweek", 2) or 2),
        }
        gp, glo, ghi = _predict_v3_lift_cqr(models["instagram_follower_growth_2027"], g_row, p14, follower_tier=ft, is_log_target=False)
        result["predicted_follower_growth_14d_bps"] = gp
        result["uncertainty"].update({"growth_14d_bps_lower": glo, "growth_14d_bps_upper": ghi})
        result["submodels_used"].append("instagram_follower_growth_2027")
        result["limitations"].append("Follower growth model trained on FastSocialCo daily readings (2026-09-25 to 2027-01-01, CC-BY-4.0, top accounts).")
    elif platform == "youtube_india":
        yt_row, base_v, base_l = _extract_yt_india_row(features)
        vp, vlo, vhi = _predict_v3_lift_cqr(models["youtube_india_views"], yt_row, base_v)
        lp, llo, lhi = _predict_v3_lift_cqr(models["youtube_india_likes"], yt_row, base_l)
        result["predicted_views"] = vp
        result["predicted_likes"] = lp
        result["uncertainty"].update({"views_lower": vlo, "views_upper": vhi, "likes_lower": llo, "likes_upper": lhi})
        result["submodels_used"].extend(["youtube_india_views", "youtube_india_likes"])
        explanation_names.extend([x["feature"] for x in models["youtube_india_views"].get("top_features", [])])
        result["limitations"].append(
            "YouTube India model trained on INvideos.csv (16,307 unique Indian trending videos; skews toward high-reach channels)."
        )
    else:
        # Primary: Instagram
        if has_followers:
            ig_row, base_l, base_c, ft = _extract_ig_v3_row(features)
            is_sponsored = bool(features.get("is_sponsored", False))
            # Route sponsored nano/micro/mid creators to Zenodo 5082114 (50.6% sponsored, broad tiers);
            # route macro+ or organic/rich-metadata creators to Zenodo 18965670 (2023-2024 timestamped IG)
            if is_sponsored and (followers_val is not None and followers_val < 100_000):
                l_key, c_key = "instagram_sponsored_likes", "instagram_sponsored_comments"
                result["limitations"].append(
                    "Sponsored micro/nano Instagram forecast uses Zenodo 5082114 (57,840 posts, 50.6% sponsored); follower counts are snapshots."
                )
            else:
                l_key, c_key = "instagram_likes", "instagram_comments"
                result["limitations"].append(
                    "Instagram forecast uses Zenodo 18965670 (34,811 posts, 2023-2024); source artists skew larger than Indian micro-creators."
                )

            lp, llo, lhi = _predict_v3_lift_cqr(models[l_key], ig_row, base_l, follower_tier=ft)
            cp, clo, chi = _predict_v3_lift_cqr(models[c_key], ig_row, base_c, follower_tier=ft)
            result["predicted_likes"] = lp
            result["predicted_comments"] = cp
            result["uncertainty"].update({"likes_lower": llo, "likes_upper": lhi, "comments_lower": clo, "comments_upper": chi})
            result["submodels_used"].extend([l_key, c_key])
            if followers_val and followers_val > 0:
                result["predicted_engagement_rate"] = round((lp + cp) / followers_val, 6)
            explanation_names.extend([x["feature"] for x in models[l_key].get("top_features", [])])
        else:
            result["limitations"].append(
                "Follower count not provided; Instagram likes, comments, and engagement rate omitted."
            )

        # Supplement video views using real Indian YouTube views model (replaces broken v1 Reels views model!)
        if has_video_inputs or not has_followers:
            yt_row, base_v, _ = _extract_yt_india_row(features)
            vp, vlo, vhi = _predict_v3_lift_cqr(models["youtube_india_views"], yt_row, base_v)
            result["predicted_views"] = vp
            result["uncertainty"].update({"views_lower": vlo, "views_upper": vhi})
            result["submodels_used"].append("youtube_india_views")
            explanation_names.extend([x["feature"] for x in models["youtube_india_views"].get("top_features", [])[:2]])
            result["limitations"].append(
                "Video views estimate uses the Indian YouTube model (log_R2=0.6866, zero TikTok) as a cross-platform reach proxy."
            )

    if (has_followers and has_history) or (platform in ("youtube_india", "facebook") and has_history):
        result["input_quality"] = "good"
    elif has_followers or has_video_inputs:
        result["input_quality"] = "partial"

    seen: set[str] = set()
    deduped = []
    for f in explanation_names:
        if f not in seen:
            seen.add(f)
            deduped.append(f)
    result["explanation_features"] = deduped[:6]
    return result


def main() -> None:
    parser = argparse.ArgumentParser(description="Run a sample prediction with Influencer Intel v3.")
    parser.add_argument(
        "--features-json",
        type=str,
        default='{"platform": "instagram", "followers": 50000, "is_sponsored": true, "historical_avg_likes": 1200, "historical_avg_comments": 45, "prior_post_count": 10, "hashtag_count": 6}',
    )
    parser.add_argument("--model-version", type=str, default=SUPPORTED_MODEL_VERSION)
    args = parser.parse_args()
    payload = json.loads(args.features_json)
    print(json.dumps(predict_post_performance(payload, model_version=args.model_version), indent=2))


if __name__ == "__main__":
    main()
