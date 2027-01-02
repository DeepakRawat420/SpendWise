"""Unit tests for SpendWise Influencer Intel ML pipeline."""

from __future__ import annotations

import numpy as np
import pandas as pd
import pytest

from ml.src.features import build_zenodo_features
from ml.src.predict import SUPPORTED_MODEL_VERSION, predict_post_performance


def test_zenodo_features_have_no_future_leakage() -> None:
    """Modifying a future post's likes must not alter earlier posts' historical features."""
    base_df = pd.DataFrame(
        {
            "user_id": [101, 101, 101],
            "user_followers": [1000.0, 1000.0, 1000.0],
            "likes": [10, 20, 30],
            "comments": [1, 2, 3],
            "id": [1001, 1002, 1003],
            "is_sponsored": [0, 0, 1],
            "engagement_rate": [0.011, 0.022, 0.033],
        }
    )
    perturbed_df = base_df.copy()
    perturbed_df.loc[2, "likes"] = 999999
    perturbed_df.loc[2, "engagement_rate"] = 999.999

    f_base = build_zenodo_features(base_df)
    f_pert = build_zenodo_features(perturbed_df)

    # First post must have 0 prior posts and NaN history
    assert f_base.loc[0, "creator_prior_post_count"] == 0
    assert np.isnan(f_base.loc[0, "creator_hist_mean_log_likes"])

    # Rows 0 and 1 must be identical even though row 2 changed massively
    cols = [
        "creator_prior_post_count",
        "creator_hist_mean_log_likes",
        "creator_hist_median_log_likes",
        "creator_last_log_likes",
        "creator_hist_mean_eng_rate",
    ]
    pd.testing.assert_frame_equal(f_base.loc[[0, 1], cols], f_pert.loc[[0, 1], cols])


def test_predict_post_performance_valid_payload() -> None:
    """Valid follower + history + reels payload returns structured predictions and bounds."""
    res = predict_post_performance(
        {
            "followers": 50000,
            "is_sponsored": True,
            "historical_avg_likes": 1200,
            "historical_avg_comments": 45,
            "prior_post_count": 10,
            "length_sec": 30,
            "hashtag_count": 6,
        }
    )
    assert res["model_version"] == SUPPORTED_MODEL_VERSION
    assert res["input_quality"] == "good"
    assert res["predicted_likes"] is not None and res["predicted_likes"] >= 0
    assert res["predicted_comments"] is not None and res["predicted_comments"] >= 0
    assert res["predicted_views"] is not None and res["predicted_views"] >= 0
    assert res["uncertainty"]["likes_lower"] <= res["predicted_likes"] <= res["uncertainty"]["likes_upper"]
    assert res["uncertainty"]["comments_lower"] <= res["predicted_comments"] <= res["uncertainty"]["comments_upper"]
    assert res["uncertainty"]["views_lower"] <= res["predicted_views"] <= res["uncertainty"]["views_upper"]
    assert len(res["explanation_features"]) > 0


def test_predict_post_performance_rejects_invalid_inputs() -> None:
    """Unsupported model versions, empty dicts, and negative followers must raise ValueError."""
    with pytest.raises(ValueError, match="non-empty"):
        predict_post_performance({})

    with pytest.raises(ValueError, match="Unsupported model_version"):
        predict_post_performance({"followers": 1000}, model_version="invalid-v99")

    with pytest.raises(ValueError, match="negative"):
        predict_post_performance({"followers": -10})


def test_predict_multiplatform_india_first_routes() -> None:
    """Verify YouTube India and Facebook routes return valid CQR 80% intervals."""
    yt = predict_post_performance(
        {
            "platform": "youtube_india",
            "historical_avg_views": 180000,
            "historical_avg_likes": 9500,
            "prior_post_count": 12,
            "title": "Best Sunscreen for Indian Summer!",
            "hashtag_count": 5,
        }
    )
    assert yt["model_version"] == "influencer-intel-v4"
    assert yt["uncertainty_method"] == "split_cqr_multiquantile_80pct"
    assert yt["uncertainty"]["views_lower"] <= yt["predicted_views"] <= yt["uncertainty"]["views_upper"]
    assert yt["uncertainty"]["likes_lower"] <= yt["predicted_likes"] <= yt["uncertainty"]["likes_upper"]
    assert "youtube_india_views" in yt["submodels_used"]

    fb = predict_post_performance(
        {
            "platform": "facebook",
            "status_type": "video",
            "historical_avg_reactions": 240,
            "historical_avg_shares": 18,
            "prior_post_count": 15,
        }
    )
    assert fb["model_version"] == "influencer-intel-v4"
    assert fb["uncertainty"]["likes_lower"] <= fb["predicted_likes"] <= fb["uncertainty"]["likes_upper"]
    assert fb["uncertainty"]["shares_lower"] <= fb["predicted_shares"] <= fb["uncertainty"]["shares_upper"]
    assert "facebook_shares" in fb["submodels_used"]

    sh = predict_post_performance(
        {
            "platform": "youtube_shorts",
            "historical_avg_views": 250000,
            "length_sec": 38,
            "title": "Summer Sunscreen Routine #skincare",
            "prior_post_count": 6,
        }
    )
    assert sh["model_version"] == "influencer-intel-v4"
    assert sh["uncertainty"]["views_lower"] <= sh["predicted_views"] <= sh["uncertainty"]["views_upper"]
    assert "youtube_shorts_2026_views" in sh["submodels_used"]

    gr = predict_post_performance(
        {
            "platform": "instagram_growth",
            "followers": 250000,
            "past_7d_bps": 18.0,
            "past_14d_bps": 32.0,
            "prior_post_count": 10,
        }
    )
    assert gr["model_version"] == "influencer-intel-v4"
    assert gr["uncertainty"]["growth_14d_bps_lower"] <= gr["predicted_follower_growth_14d_bps"] <= gr["uncertainty"]["growth_14d_bps_upper"]
    assert "instagram_follower_growth_2027" in gr["submodels_used"]
