"""Feature engineering & training for SpendWise Influencer Intel v2.

Combines Zenodo `user_followers` with full timestamps, captions, hashtags,
media type, posting frequency, time-since-previous-post, and strictly
past-only creator historical stats from `json_zenodo_matched.csv`.

Saves `ml/artifacts/influencer_intel_v2.joblib` and
`ml/reports/evaluation_report_v2.json`.
"""

from __future__ import annotations

import argparse
import json
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

import joblib
import numpy as np
import pandas as pd

from clean import assign_chronological_split
from evaluate import save_evaluation_report
from features import _follower_tier
from train import train_target_suite

DEFAULT_MATCHED_PATH = Path("ml/data/processed/json_zenodo_matched.csv")
DEFAULT_FEATURES_OUT = Path("ml/data/processed/json_zenodo_v2_features.csv")
DEFAULT_ARTIFACT_V1 = Path("ml/artifacts/influencer_intel_v1.joblib")
DEFAULT_ARTIFACT_V2 = Path("ml/artifacts/influencer_intel_v2.joblib")
DEFAULT_REPORT_V2 = Path("ml/reports/evaluation_report_v2.json")
MODEL_VERSION_V2 = "influencer-intel-v2"

V2_FEATURE_COLS = [
    "log_followers",
    "followers_zero_flag",
    "follower_tier",
    "is_carousel",
    "is_ad",
    "comments_disabled",
    "caption_char_len",
    "caption_word_count",
    "has_caption",
    "hashtag_count",
    "mention_count",
    "tagged_user_count",
    "post_hour",
    "post_dayofweek",
    "is_weekend",
    "hour_sin",
    "hour_cos",
    "dow_sin",
    "dow_cos",
    "creator_prior_post_count",
    "has_prior_history",
    "log_time_since_last_post_hours",
    "posting_frequency_30d",
    "creator_hist_mean_log_likes",
    "creator_hist_median_log_likes",
    "creator_hist_mean_log_comments",
    "creator_hist_median_log_comments",
    "creator_hist_mean_eng_rate",
    "creator_last_log_likes",
    "creator_last_log_comments",
]


def _compute_30d_prior_frequency(timestamps: np.ndarray) -> np.ndarray:
    """Count strictly prior posts within the last 30 days (2,592,000s) for a sorted creator."""
    window = 30 * 24 * 3600
    n = len(timestamps)
    freq = np.zeros(n, dtype=float)
    left = 0
    for right in range(n):
        while timestamps[right] - timestamps[left] > window:
            left += 1
        freq[right] = float(right - left)
    return freq


def build_v2_features(df: pd.DataFrame) -> pd.DataFrame:
    """Build chronological, leakage-free v2 features on matched JSON+Zenodo posts."""
    df = df.drop_duplicates(subset=["post_id"]).copy()
    df = df.sort_values(["taken_at_timestamp", "post_id"], kind="mergesort").reset_index(drop=True)
    df["split"] = assign_chronological_split(len(df))

    df["log_followers"] = np.log1p(df["user_followers"].clip(lower=0))
    df["followers_zero_flag"] = (df["user_followers"] == 0).astype(int)
    df["follower_tier"] = df["user_followers"].apply(_follower_tier)
    df["is_carousel"] = (df["typename"] == "GraphSidecar").astype(int)
    df["has_caption"] = (df["caption_char_len"] > 0).astype(int)

    dt = pd.to_datetime(df["taken_at_timestamp"], unit="s", utc=True)
    df["post_hour"] = dt.dt.hour
    df["post_dayofweek"] = dt.dt.day_of_week
    df["is_weekend"] = (df["post_dayofweek"] >= 5).astype(int)
    df["hour_sin"] = np.sin(2 * np.pi * df["post_hour"] / 24.0)
    df["hour_cos"] = np.cos(2 * np.pi * df["post_hour"] / 24.0)
    df["dow_sin"] = np.sin(2 * np.pi * df["post_dayofweek"] / 7.0)
    df["dow_cos"] = np.cos(2 * np.pi * df["post_dayofweek"] / 7.0)

    df["target_log_likes"] = np.log1p(df["likes"].clip(lower=0))
    df["target_log_comments"] = np.log1p(df["comments"].clip(lower=0))
    df["engagement_rate"] = np.where(
        df["user_followers"] > 0,
        (df["likes"] + df["comments"]) / df["user_followers"],
        np.nan,
    )

    # Strictly past-only creator history using shift(1) within each user_id
    grp = df.groupby("user_id", sort=False)
    df["creator_prior_post_count"] = grp.cumcount()
    df["has_prior_history"] = (df["creator_prior_post_count"] > 0).astype(int)

    prev_ts = grp["taken_at_timestamp"].shift(1)
    time_diff_hrs = (df["taken_at_timestamp"] - prev_ts) / 3600.0
    df["log_time_since_last_post_hours"] = np.log1p(time_diff_hrs.clip(lower=0))

    # 30-day prior posting frequency per creator (data is already sorted by taken_at_timestamp)
    freq_series = pd.Series(0.0, index=df.index)
    for _, idx in grp.groups.items():
        ts_arr = df.loc[idx, "taken_at_timestamp"].to_numpy()
        freq_series.loc[idx] = _compute_30d_prior_frequency(ts_arr)
    df["posting_frequency_30d"] = freq_series

    shifted_likes = grp["target_log_likes"].shift(1)
    shifted_comments = grp["target_log_comments"].shift(1)
    shifted_eng = grp["engagement_rate"].shift(1)

    df["creator_hist_mean_log_likes"] = shifted_likes.groupby(df["user_id"]).expanding().mean().reset_index(level=0, drop=True)
    df["creator_hist_median_log_likes"] = shifted_likes.groupby(df["user_id"]).expanding().median().reset_index(level=0, drop=True)
    df["creator_hist_mean_log_comments"] = shifted_comments.groupby(df["user_id"]).expanding().mean().reset_index(level=0, drop=True)
    df["creator_hist_median_log_comments"] = shifted_comments.groupby(df["user_id"]).expanding().median().reset_index(level=0, drop=True)
    df["creator_hist_mean_eng_rate"] = shifted_eng.groupby(df["user_id"]).expanding().mean().reset_index(level=0, drop=True)
    df["creator_last_log_likes"] = shifted_likes
    df["creator_last_log_comments"] = shifted_comments

    return df


def train_v2(
    matched_path: Path = DEFAULT_MATCHED_PATH,
    features_out: Path = DEFAULT_FEATURES_OUT,
    artifact_v1_path: Path = DEFAULT_ARTIFACT_V1,
    artifact_v2_path: Path = DEFAULT_ARTIFACT_V2,
    report_v2_path: Path = DEFAULT_REPORT_V2,
) -> dict[str, Any]:
    """Build v2 features, train & evaluate v2 models, and carry over reels_views from v1."""
    raw_df = pd.read_csv(matched_path, low_memory=False)
    feat_df = build_v2_features(raw_df)
    features_out.parent.mkdir(parents=True, exist_ok=True)
    feat_df.to_csv(features_out, index=False)

    models_bundle: dict[str, Any] = {}
    eval_report: dict[str, Any] = {
        "model_version": MODEL_VERSION_V2,
        "trained_at_utc": datetime.now(timezone.utc).isoformat(),
        "dataset_rows": int(len(feat_df)),
        "unique_creators": int(feat_df["user_id"].nunique()),
        "creators_with_ge_2_posts": int((feat_df["user_id"].value_counts() >= 2).sum()),
        "date_range_utc": {
            "min": str(pd.to_datetime(feat_df["taken_at_timestamp"].min(), unit="s", utc=True)),
            "max": str(pd.to_datetime(feat_df["taken_at_timestamp"].max(), unit="s", utc=True)),
        },
        "tasks": {},
    }

    for task_name, target_col in [
        ("zenodo_likes", "target_log_likes"),
        ("zenodo_comments", "target_log_comments"),
    ]:
        art, rep = train_target_suite(feat_df, V2_FEATURE_COLS, target_col, task_name)
        models_bundle[task_name] = art
        eval_report["tasks"][task_name] = rep

    # Preserve reels_views model from v1 if present
    if artifact_v1_path.exists():
        v1_bundle = joblib.load(artifact_v1_path)
        if "reels_views" in v1_bundle.get("models", {}):
            models_bundle["reels_views"] = v1_bundle["models"]["reels_views"]

    artifact_v2_path.parent.mkdir(parents=True, exist_ok=True)
    joblib.dump(
        {
            "model_version": MODEL_VERSION_V2,
            "trained_at_utc": eval_report["trained_at_utc"],
            "models": models_bundle,
        },
        artifact_v2_path,
    )
    save_evaluation_report(eval_report, report_v2_path)
    return eval_report


def main() -> None:
    parser = argparse.ArgumentParser(description="Train SpendWise Influencer Intel v2.")
    parser.add_argument("--input", type=Path, default=DEFAULT_MATCHED_PATH)
    args = parser.parse_args()

    report = train_v2(matched_path=args.input)
    print(f"Dataset: {report['dataset_rows']} rows, {report['unique_creators']} creators ({report['creators_with_ge_2_posts']} with >=2 posts)")
    print(f"Date range: {report['date_range_utc']}")
    for task, info in report["tasks"].items():
        print(f"\n=== V2 {task.upper()} (selected: {info['selected_model']}) ===")
        print("Test metrics:", json.dumps(info["test_selected_metrics"], indent=2))
        print("Top features:", info["top_features"])


if __name__ == "__main__":
    main()
