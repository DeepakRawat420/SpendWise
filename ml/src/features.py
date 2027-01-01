"""Leakage-free feature engineering for SpendWise Influencer Intel.

Builds:
1. Zenodo follower + strictly past-only creator history features (`zenodo_features.csv`).
2. Bright Data Reels content, metadata, and temporal features (`reels_features.csv`).

Also provides single-record feature extraction helpers shared with `predict.py`.
"""

from __future__ import annotations

import argparse
import json
import re
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd

DEFAULT_PROCESSED_DIR = Path("ml/data/processed")

CTA_PATTERN = re.compile(
    r"\b(?:link in bio|comment|follow|share|save|subscribe|dm|tag|shop|click)\b",
    flags=re.IGNORECASE,
)

ZENODO_FEATURE_COLS = [
    "log_followers",
    "followers_zero_flag",
    "is_sponsored",
    "follower_tier",
    "creator_prior_post_count",
    "has_prior_history",
    "creator_hist_mean_log_likes",
    "creator_hist_median_log_likes",
    "creator_hist_mean_log_comments",
    "creator_hist_median_log_comments",
    "creator_hist_mean_eng_rate",
    "creator_last_log_likes",
    "creator_last_log_comments",
]

REELS_FEATURE_COLS = [
    "is_verified_flag",
    "is_paid_partnership_flag",
    "product_type_clips",
    "product_type_feed",
    "product_type_igtv",
    "log_length_sec",
    "caption_char_len",
    "caption_word_count",
    "has_caption",
    "caption_question_count",
    "caption_exclam_count",
    "caption_has_cta",
    "hashtag_count",
    "has_hashtags",
    "coauthor_count",
    "has_coauthor",
    "tagged_user_count",
    "has_tagged_users",
    "has_audio",
    "post_hour",
    "post_dayofweek",
    "is_weekend",
    "post_month",
    "hour_sin",
    "hour_cos",
    "dow_sin",
    "dow_cos",
]


def _parse_json_list_len(val: Any) -> int:
    """Safely parse a JSON-encoded list string and return its length."""
    if val is None or (isinstance(val, float) and np.isnan(val)):
        return 0
    if isinstance(val, list):
        return len(val)
    text = str(val).strip()
    if not text or text == "nan":
        return 0
    try:
        parsed = json.loads(text)
        return len(parsed) if isinstance(parsed, list) else 0
    except (json.JSONDecodeError, TypeError):
        return 0


def _follower_tier(followers: float) -> int:
    if followers < 1_000:
        return 0
    if followers < 10_000:
        return 1
    if followers < 100_000:
        return 2
    if followers < 1_000_000:
        return 3
    return 4


def build_zenodo_features(df: pd.DataFrame) -> pd.DataFrame:
    """Build strictly past-only creator historical features on sorted Zenodo data."""
    df = df.sort_values(["id", "user_id"], kind="mergesort").reset_index(drop=True).copy()

    df["log_followers"] = np.log1p(df["user_followers"].clip(lower=0))
    df["followers_zero_flag"] = (df["user_followers"] == 0).astype(int)
    df["follower_tier"] = df["user_followers"].apply(_follower_tier)

    df["target_log_likes"] = np.log1p(df["likes"].clip(lower=0))
    df["target_log_comments"] = np.log1p(df["comments"].clip(lower=0))

    # Strictly past-only creator history: shift(1) within each user_id before expanding
    grp = df.groupby("user_id", sort=False)
    df["creator_prior_post_count"] = grp.cumcount()
    df["has_prior_history"] = (df["creator_prior_post_count"] > 0).astype(int)

    shifted_log_likes = grp["target_log_likes"].shift(1)
    shifted_log_comments = grp["target_log_comments"].shift(1)
    shifted_eng_rate = grp["engagement_rate"].shift(1)

    df["creator_hist_mean_log_likes"] = shifted_log_likes.groupby(df["user_id"]).expanding().mean().reset_index(level=0, drop=True)
    df["creator_hist_median_log_likes"] = shifted_log_likes.groupby(df["user_id"]).expanding().median().reset_index(level=0, drop=True)
    df["creator_hist_mean_log_comments"] = shifted_log_comments.groupby(df["user_id"]).expanding().mean().reset_index(level=0, drop=True)
    df["creator_hist_median_log_comments"] = shifted_log_comments.groupby(df["user_id"]).expanding().median().reset_index(level=0, drop=True)
    df["creator_hist_mean_eng_rate"] = shifted_eng_rate.groupby(df["user_id"]).expanding().mean().reset_index(level=0, drop=True)

    df["creator_last_log_likes"] = shifted_log_likes
    df["creator_last_log_comments"] = shifted_log_comments

    return df


def build_reels_features(df: pd.DataFrame) -> pd.DataFrame:
    """Build content, collaboration, and temporal features on sorted Reels data."""
    df = df.sort_values(["date_posted_utc", "post_id"], kind="mergesort").reset_index(drop=True).copy()

    dt = pd.to_datetime(df["date_posted_utc"], utc=True)
    df["post_hour"] = dt.dt.hour
    df["post_dayofweek"] = dt.dt.day_of_week
    df["is_weekend"] = (df["post_dayofweek"] >= 5).astype(int)
    df["post_month"] = dt.dt.month
    df["hour_sin"] = np.sin(2 * np.pi * df["post_hour"] / 24.0)
    df["hour_cos"] = np.cos(2 * np.pi * df["post_hour"] / 24.0)
    df["dow_sin"] = np.sin(2 * np.pi * df["post_dayofweek"] / 7.0)
    df["dow_cos"] = np.cos(2 * np.pi * df["post_dayofweek"] / 7.0)

    ptype = df["product_type"].fillna("clips").astype(str).str.lower()
    df["product_type_clips"] = (ptype == "clips").astype(int)
    df["product_type_feed"] = (ptype == "feed").astype(int)
    df["product_type_igtv"] = (ptype == "igtv").astype(int)

    df["log_length_sec"] = np.log1p(pd.to_numeric(df["length"], errors="coerce").clip(lower=0))

    desc = df["description"].fillna("").astype(str)
    df["caption_char_len"] = desc.str.len()
    df["caption_word_count"] = desc.str.split().str.len()
    df["has_caption"] = (df["caption_char_len"] > 0).astype(int)
    df["caption_question_count"] = desc.str.count(r"\?")
    df["caption_exclam_count"] = desc.str.count(r"!")
    df["caption_has_cta"] = desc.str.contains(CTA_PATTERN, regex=True).astype(int)

    df["hashtag_count"] = df["hashtags"].apply(_parse_json_list_len)
    df["has_hashtags"] = (df["hashtag_count"] > 0).astype(int)
    df["coauthor_count"] = df["coauthor_producers"].apply(_parse_json_list_len)
    df["has_coauthor"] = (df["coauthor_count"] > 0).astype(int)
    df["tagged_user_count"] = df["tagged_users"].apply(_parse_json_list_len)
    df["has_tagged_users"] = (df["tagged_user_count"] > 0).astype(int)
    df["has_audio"] = df["audio_url"].notna().astype(int)

    df["target_log_views"] = np.log1p(pd.to_numeric(df["views"], errors="coerce").clip(lower=0))
    df["target_log_plays"] = np.log1p(pd.to_numeric(df["video_play_count"], errors="coerce").clip(lower=0))
    df["target_log_likes"] = np.log1p(pd.to_numeric(df["likes"], errors="coerce").clip(lower=0))
    df["target_log_comments"] = np.log1p(pd.to_numeric(df["num_comments"], errors="coerce").clip(lower=0))

    return df


def extract_zenodo_inference_row(payload: dict[str, Any]) -> dict[str, float]:
    """Convert a single inference payload into Zenodo model feature dict."""
    followers = float(payload["followers"])
    hist_likes = payload.get("historical_avg_likes")
    hist_med_likes = payload.get("historical_median_likes", hist_likes)
    hist_comments = payload.get("historical_avg_comments")
    hist_med_comments = payload.get("historical_median_comments", hist_comments)
    prior_count = float(payload.get("prior_post_count", 0) or 0)

    def _safe_log(v: Any) -> float:
        return float(np.log1p(max(float(v), 0.0))) if v is not None else np.nan

    hist_eng = np.nan
    if followers > 0 and hist_likes is not None:
        c_val = float(hist_comments or 0.0)
        hist_eng = (float(hist_likes) + c_val) / followers

    return {
        "log_followers": float(np.log1p(max(followers, 0.0))),
        "followers_zero_flag": float(1 if followers == 0 else 0),
        "is_sponsored": float(1 if payload.get("is_sponsored", False) else 0),
        "follower_tier": float(_follower_tier(followers)),
        "creator_prior_post_count": prior_count,
        "has_prior_history": float(1 if prior_count > 0 or hist_likes is not None else 0),
        "creator_hist_mean_log_likes": _safe_log(hist_likes),
        "creator_hist_median_log_likes": _safe_log(hist_med_likes),
        "creator_hist_mean_log_comments": _safe_log(hist_comments),
        "creator_hist_median_log_comments": _safe_log(hist_med_comments),
        "creator_hist_mean_eng_rate": hist_eng,
        "creator_last_log_likes": _safe_log(payload.get("last_post_likes", hist_likes)),
        "creator_last_log_comments": _safe_log(payload.get("last_post_comments", hist_comments)),
    }


def extract_reels_inference_row(payload: dict[str, Any]) -> dict[str, float]:
    """Convert a single inference payload into Reels views model feature dict."""
    caption = str(payload.get("caption") or payload.get("description") or "")
    hashtags = payload.get("hashtags") or []
    hashtag_count = len(hashtags) if isinstance(hashtags, list) else int(payload.get("hashtag_count", 0) or 0)
    length_sec = float(payload.get("length_sec", 30.0) or 30.0)
    post_hour = int(payload.get("post_hour", 12) or 12)
    post_dow = int(payload.get("post_dayofweek", 2) or 2)
    post_month = int(payload.get("post_month", 6) or 6)
    ptype = str(payload.get("product_type", "clips")).lower()

    coauthor_count = int(payload.get("coauthor_count", 0) or 0)
    tagged_count = int(payload.get("tagged_user_count", 0) or 0)

    return {
        "is_verified_flag": float(1 if payload.get("is_verified", False) else 0),
        "is_paid_partnership_flag": float(1 if payload.get("is_sponsored", False) or payload.get("is_paid_partnership", False) else 0),
        "product_type_clips": float(1 if ptype == "clips" else 0),
        "product_type_feed": float(1 if ptype == "feed" else 0),
        "product_type_igtv": float(1 if ptype == "igtv" else 0),
        "log_length_sec": float(np.log1p(max(length_sec, 0.0))),
        "caption_char_len": float(len(caption)),
        "caption_word_count": float(len(caption.split())),
        "has_caption": float(1 if len(caption) > 0 else 0),
        "caption_question_count": float(caption.count("?")),
        "caption_exclam_count": float(caption.count("!")),
        "caption_has_cta": float(1 if CTA_PATTERN.search(caption) else 0),
        "hashtag_count": float(hashtag_count),
        "has_hashtags": float(1 if hashtag_count > 0 else 0),
        "coauthor_count": float(coauthor_count),
        "has_coauthor": float(1 if coauthor_count > 0 else 0),
        "tagged_user_count": float(tagged_count),
        "has_tagged_users": float(1 if tagged_count > 0 else 0),
        "has_audio": float(1 if payload.get("has_audio", True) else 0),
        "post_hour": float(post_hour),
        "post_dayofweek": float(post_dow),
        "is_weekend": float(1 if post_dow >= 5 else 0),
        "post_month": float(post_month),
        "hour_sin": float(np.sin(2 * np.pi * post_hour / 24.0)),
        "hour_cos": float(np.cos(2 * np.pi * post_hour / 24.0)),
        "dow_sin": float(np.sin(2 * np.pi * post_dow / 7.0)),
        "dow_cos": float(np.cos(2 * np.pi * post_dow / 7.0)),
    }


def main() -> None:
    parser = argparse.ArgumentParser(description="Build ML features for SpendWise.")
    parser.add_argument("--processed-dir", type=Path, default=DEFAULT_PROCESSED_DIR)
    args = parser.parse_args()

    zenodo_in = args.processed_dir / "zenodo_clean.csv"
    if zenodo_in.exists():
        z_df = pd.read_csv(zenodo_in, low_memory=False)
        z_feat = build_zenodo_features(z_df)
        z_out = args.processed_dir / "zenodo_features.csv"
        z_feat.to_csv(z_out, index=False)
        print(f"Saved Zenodo features: {z_out} ({z_feat.shape})")

    reels_in = args.processed_dir / "reels_clean.csv"
    if reels_in.exists():
        r_df = pd.read_csv(reels_in, low_memory=False)
        r_feat = build_reels_features(r_df)
        r_out = args.processed_dir / "reels_features.csv"
        r_feat.to_csv(r_out, index=False)
        print(f"Saved Reels features: {r_out} ({r_feat.shape})")


if __name__ == "__main__":
    main()
