"""Inference service for SpendWise Influencer Intel.

Provides `predict_post_performance(features, model_version)` with:
- Input validation and missing-value safety
- Exact training-time preprocessing pipelines (loaded from joblib artifact)
- Prediction uncertainty intervals (80% empirical residual bounds)
- Explicit input quality and model limitation reporting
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
        extract_reels_inference_row,
        extract_zenodo_inference_row,
    )
except ImportError:
    from features import (
        REELS_FEATURE_COLS,
        ZENODO_FEATURE_COLS,
        extract_reels_inference_row,
        extract_zenodo_inference_row,
    )

DEFAULT_ARTIFACT_PATH = Path("ml/artifacts/influencer_intel_v1.joblib")
SUPPORTED_MODEL_VERSION = "influencer-intel-v1"


@lru_cache(maxsize=2)
def load_artifact_bundle(artifact_path: str = str(DEFAULT_ARTIFACT_PATH)) -> dict[str, Any]:
    """Load and cache the trained Influencer Intel joblib artifact."""
    path = Path(artifact_path)
    if not path.exists():
        raise FileNotFoundError(
            f"Model artifact not found at '{path}'. Run ml/src/train.py first."
        )
    bundle = joblib.load(path)
    if "models" not in bundle or "model_version" not in bundle:
        raise ValueError(f"Invalid model artifact structure in '{path}'.")
    return bundle


def _predict_with_interval(
    model_entry: dict[str, Any],
    row_dict: dict[str, float],
    feature_cols: list[str],
) -> tuple[int, int, int]:
    """Run pipeline prediction in log1p space and invert to count + 80% interval."""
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
    artifact_path: Path = DEFAULT_ARTIFACT_PATH,
) -> dict[str, Any]:
    """Predict post performance (views, likes, comments, engagement rate) with uncertainty."""
    if not isinstance(features, dict) or not features:
        raise ValueError("`features` must be a non-empty dictionary.")
    if model_version != SUPPORTED_MODEL_VERSION:
        raise ValueError(
            f"Unsupported model_version '{model_version}'. Supported: '{SUPPORTED_MODEL_VERSION}'."
        )

    bundle = load_artifact_bundle(str(artifact_path))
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
        z_row = extract_zenodo_inference_row(features)
        likes_pred, likes_lo, likes_hi = _predict_with_interval(
            models["zenodo_likes"], z_row, ZENODO_FEATURE_COLS
        )
        comm_pred, comm_lo, comm_hi = _predict_with_interval(
            models["zenodo_comments"], z_row, ZENODO_FEATURE_COLS
        )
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
                "No creator historical likes/comments provided; predictions rely on follower count and sponsorship status."
            )
    else:
        result["limitations"].append(
            "Follower count not provided; likes, comments, and engagement rate predictions are omitted."
        )

    if "reels_views" in models and (has_reels_inputs or not has_followers):
        r_row = extract_reels_inference_row(features)
        views_pred, views_lo, views_hi = _predict_with_interval(
            models["reels_views"], r_row, REELS_FEATURE_COLS
        )
        result["predicted_views"] = views_pred
        result["uncertainty"]["views_lower"] = views_lo
        result["uncertainty"]["views_upper"] = views_hi
        for item in models["reels_views"].get("top_features", []):
            if item["feature"] not in explanation_names:
                explanation_names.append(item["feature"])
        result["limitations"].append(
            "Views model was trained on 1,000 Reels without follower counts or post-age timestamps."
        )

    # Determine input quality
    if has_followers and has_history and has_reels_inputs:
        result["input_quality"] = "good"
    elif has_followers and has_history:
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
    args = parser.parse_args()
    payload = json.loads(args.features_json)
    print(json.dumps(predict_post_performance(payload), indent=2))


if __name__ == "__main__":
    main()
