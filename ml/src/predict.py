"""Inference service for SpendWise Influencer Intel.

Supports `influencer-intel-v2` (default, trained on 57,902 timestamped posts)
and `influencer-intel-v1`. Validates inputs, applies training-time pipelines,
and returns predictions with 80% empirical residual intervals and limitations.
"""

from __future__ import annotations

import argparse
import json
from functools import lru_cache
from pathlib import Path
from typing import Any

import joblib
import numpy as np
import pandas as pd

try:
    from ml.src.features import (
        REELS_FEATURE_COLS,
        ZENODO_FEATURE_COLS,
        _follower_tier,
        extract_reels_inference_row,
        extract_zenodo_inference_row,
    )
except ImportError:
    from features import (
        REELS_FEATURE_COLS,
        ZENODO_FEATURE_COLS,
        _follower_tier,
        extract_reels_inference_row,
        extract_zenodo_inference_row,
    )

DEFAULT_ARTIFACT_V1 = Path("ml/artifacts/influencer_intel_v1.joblib")
DEFAULT_ARTIFACT_V2 = Path("ml/artifacts/influencer_intel_v2.joblib")
SUPPORTED_MODEL_VERSIONS = {
    "influencer-intel-v2": DEFAULT_ARTIFACT_V2,
    "influencer-intel-v1": DEFAULT_ARTIFACT_V1,
}
SUPPORTED_MODEL_VERSION = "influencer-intel-v2"


@lru_cache(maxsize=4)
def load_artifact_bundle(artifact_path: str) -> dict[str, Any]:
    """Load and cache a trained Influencer Intel joblib artifact."""
    path = Path(artifact_path)
    if not path.exists():
        raise FileNotFoundError(
            f"Model artifact not found at '{path}'. Run ml/src/train_v2.py or ml/src/train.py first."
        )
    bundle = joblib.load(path)
    if "models" not in bundle or "model_version" not in bundle:
        raise ValueError(f"Invalid model artifact structure in '{path}'.")
    return bundle


def extract_v2_inference_row(payload: dict[str, Any]) -> dict[str, float]:
    """Convert a single inference payload into v2 feature dict."""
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


def _predict_with_interval(
    model_entry: dict[str, Any],
    row_dict: dict[str, float],
) -> tuple[int, int, int]:
    """Run pipeline prediction in log1p space and invert to count + 80% interval."""
    feature_cols = model_entry["feature_cols"]
    X = pd.DataFrame([{col: row_dict.get(col, np.nan) for col in feature_cols}], columns=feature_cols)
    pred_log = float(model_entry["pipeline"].predict(X)[0])
    offsets = model_entry["interval_offsets_log"]
    lo_log = pred_log + float(offsets["lower_q10"])
    hi_log = pred_log + float(offsets["upper_q90"])

    pred_cnt = int(round(float(np.expm1(np.clip(pred_log, 0.0, 20.0)))))
    lo_cnt = int(round(float(np.expm1(np.clip(lo_log, 0.0, 20.0)))))
    hi_cnt = int(round(float(np.expm1(np.clip(hi_log, 0.0, 20.0)))))
    return max(pred_cnt, 0), max(lo_cnt, 0), max(hi_cnt, pred_cnt)


def predict_post_performance(
    features: dict[str, Any],
    model_version: str = SUPPORTED_MODEL_VERSION,
    artifact_path: Path | None = None,
) -> dict[str, Any]:
    """Predict post performance (views, likes, comments, engagement rate) with uncertainty."""
    if not isinstance(features, dict) or not features:
        raise ValueError("`features` must be a non-empty dictionary.")
    if model_version not in SUPPORTED_MODEL_VERSIONS:
        raise ValueError(
            f"Unsupported model_version '{model_version}'. Supported: {sorted(SUPPORTED_MODEL_VERSIONS)}."
        )

    resolved_path = artifact_path or SUPPORTED_MODEL_VERSIONS[model_version]
    bundle = load_artifact_bundle(str(resolved_path))
    models = bundle["models"]

    has_followers = features.get("followers") is not None
    if has_followers:
        try:
            followers_val = float(features["followers"])
        except (TypeError, ValueError) as exc:
            raise ValueError("`followers` must be numeric when provided.") from exc
        if followers_val < 0:
            raise ValueError("`followers` cannot be negative.")
    else:
        followers_val = None

    has_history = (
        features.get("historical_avg_likes") is not None
        or features.get("prior_post_count") is not None
    )
    has_reels_inputs = any(
        features.get(k) is not None
        for k in ("caption", "description", "hashtags", "hashtag_count", "length_sec", "product_type")
    )

    if not has_followers and not has_reels_inputs:
        raise ValueError(
            "Insufficient input features: provide `followers` (for likes/comments) "
            "and/or Reels content features (`caption`, `hashtags`, `length_sec`, etc. for views)."
        )

    result: dict[str, Any] = {
        "predicted_views": None,
        "predicted_likes": None,
        "predicted_comments": None,
        "predicted_engagement_rate": None,
        "model_version": bundle["model_version"],
        "input_quality": "limited",
        "uncertainty": {},
        "explanation_features": [],
        "limitations": [],
    }
    explanation_names: list[str] = []

    if has_followers and "zenodo_likes" in models and "zenodo_comments" in models:
        row_fn = extract_v2_inference_row if bundle["model_version"] == "influencer-intel-v2" else extract_zenodo_inference_row
        z_row = row_fn(features)
        likes_pred, likes_lo, likes_hi = _predict_with_interval(models["zenodo_likes"], z_row)
        comm_pred, comm_lo, comm_hi = _predict_with_interval(models["zenodo_comments"], z_row)

        result["predicted_likes"] = likes_pred
        result["predicted_comments"] = comm_pred
        result["uncertainty"]["likes_lower"] = likes_lo
        result["uncertainty"]["likes_upper"] = likes_hi
        result["uncertainty"]["comments_lower"] = comm_lo
        result["uncertainty"]["comments_upper"] = comm_hi
        if followers_val and followers_val > 0:
            result["predicted_engagement_rate"] = round((likes_pred + comm_pred) / followers_val, 6)

        for item in models["zenodo_likes"].get("top_features", []):
            if item["feature"] not in explanation_names:
                explanation_names.append(item["feature"])

        if not has_history:
            result["limitations"].append(
                "No creator historical likes/comments provided; predictions rely on follower count and metadata."
            )
    else:
        result["limitations"].append(
            "Follower count not provided; likes, comments, and engagement rate predictions are omitted."
        )

    if "reels_views" in models and (has_reels_inputs or not has_followers):
        r_row = extract_reels_inference_row(features)
        views_pred, views_lo, views_hi = _predict_with_interval(models["reels_views"], r_row)
        result["predicted_views"] = views_pred
        result["uncertainty"]["views_lower"] = views_lo
        result["uncertainty"]["views_upper"] = views_hi
        for item in models["reels_views"].get("top_features", []):
            if item["feature"] not in explanation_names:
                explanation_names.append(item["feature"])
        result["limitations"].append(
            "Views model was trained on 1,000 Reels without follower counts or post-age timestamps."
        )

    if has_followers and has_history:
        result["input_quality"] = "good"
    elif has_followers or has_reels_inputs:
        result["input_quality"] = "partial"

    result["explanation_features"] = explanation_names[:6]
    return result


def main() -> None:
    parser = argparse.ArgumentParser(description="Run a sample prediction with Influencer Intel.")
    parser.add_argument(
        "--features-json",
        type=str,
        default='{"followers": 50000, "is_sponsored": true, "historical_avg_likes": 1200, "historical_avg_comments": 45, "prior_post_count": 10, "length_sec": 30, "hashtag_count": 6}',
    )
    parser.add_argument("--model-version", type=str, default=SUPPORTED_MODEL_VERSION)
    args = parser.parse_args()
    payload = json.loads(args.features_json)
    print(json.dumps(predict_post_performance(payload, model_version=args.model_version), indent=2))


if __name__ == "__main__":
    main()
