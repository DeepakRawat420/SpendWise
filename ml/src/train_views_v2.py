"""Self-contained training & evaluation for `views_v2` on `synthetic_instagram_posts_20000.csv`.

Builds chronological splits on `date_posted`, computes `post_age_hours` from
`scraped_at - date_posted`, computes strictly past-only creator history
(`shift(1)`), compares Ridge baseline vs RandomForest / HistGB / CatBoost,
and saves `ml/artifacts/views_v2_synthetic.joblib` and
`ml/reports/evaluation_report_views_v2.json`.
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
from catboost import CatBoostRegressor
from sklearn.ensemble import HistGradientBoostingRegressor, RandomForestRegressor
from sklearn.impute import SimpleImputer
from sklearn.linear_model import Ridge
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler

from clean import assign_chronological_split
from evaluate import (
    add_baseline_comparison,
    compute_residual_interval_offsets,
    evaluate_log_predictions,
    save_evaluation_report,
)
from features import _follower_tier

DEFAULT_INPUT_PATH = Path("ml/data/raw/synthetic_instagram_posts_20000.csv")
DEFAULT_ARTIFACT_OUT = Path("ml/artifacts/views_v2_synthetic.joblib")
DEFAULT_REPORT_PATH = Path("ml/reports/evaluation_report_views_v2.json")
RANDOM_STATE = 42

VIEWS_V2_FEATURE_COLS = [
    "log_followers",
    "follower_tier",
    "log_post_age_hours",
    "is_reel",
    "is_video",
    "is_carousel",
    "is_sponsored",
    "hashtag_count",
    "log_length_sec",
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
    "creator_hist_mean_log_views",
    "creator_hist_median_log_views",
    "creator_last_log_views",
    "creator_hist_mean_log_likes",
    "creator_hist_mean_log_comments",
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


def build_views_v2_features(df: pd.DataFrame) -> pd.DataFrame:
    """Build chronological, leakage-free features for views prediction."""
    work = df.drop_duplicates(subset=["post_id"]).copy()
    work["date_posted_utc"] = pd.to_datetime(work["date_posted"], utc=True)
    work["scraped_at_utc"] = pd.to_datetime(work["scraped_at"], utc=True)

    work = work.sort_values(["date_posted_utc", "post_id"], kind="mergesort").reset_index(drop=True)
    work["split"] = assign_chronological_split(len(work))

    work["log_followers"] = np.log1p(pd.to_numeric(work["followers"], errors="coerce").clip(lower=0))
    work["follower_tier"] = work["followers"].apply(_follower_tier)

    age_hrs = (work["scraped_at_utc"] - work["date_posted_utc"]).dt.total_seconds() / 3600.0
    work["log_post_age_hours"] = np.log1p(age_hrs.clip(lower=0))

    ptype = work["post_type"].fillna("").astype(str).str.lower()
    work["is_reel"] = (ptype == "reel").astype(int)
    work["is_video"] = (ptype == "video").astype(int)
    work["is_carousel"] = (ptype == "carousel").astype(int)
    work["is_sponsored"] = work["is_sponsored"].astype(int)

    work["hashtag_count"] = pd.to_numeric(work["hashtag_count"], errors="coerce").fillna(0)
    work["log_length_sec"] = np.log1p(
        pd.to_numeric(work["avg_reel_length_sec"], errors="coerce").clip(lower=0)
    )

    dt = work["date_posted_utc"]
    work["post_hour"] = dt.dt.hour
    work["post_dayofweek"] = dt.dt.day_of_week
    work["is_weekend"] = (work["post_dayofweek"] >= 5).astype(int)
    work["hour_sin"] = np.sin(2 * np.pi * work["post_hour"] / 24.0)
    work["hour_cos"] = np.cos(2 * np.pi * work["post_hour"] / 24.0)
    work["dow_sin"] = np.sin(2 * np.pi * work["post_dayofweek"] / 7.0)
    work["dow_cos"] = np.cos(2 * np.pi * work["post_dayofweek"] / 7.0)

    work["target_log_views"] = np.log1p(pd.to_numeric(work["views"], errors="coerce").clip(lower=0))
    work["log_likes_raw"] = np.log1p(pd.to_numeric(work["likes"], errors="coerce").clip(lower=0))
    work["log_comments_raw"] = np.log1p(pd.to_numeric(work["num_comments"], errors="coerce").clip(lower=0))

    grp = work.groupby("creator_id", sort=False)
    work["creator_prior_post_count"] = grp.cumcount()
    work["has_prior_history"] = (work["creator_prior_post_count"] > 0).astype(int)

    ts_sec = work["date_posted_utc"].astype("int64") // 10**9
    work["_ts_sec"] = ts_sec
    prev_ts = work.groupby("creator_id", sort=False)["_ts_sec"].shift(1)
    work["log_time_since_last_post_hours"] = np.log1p(((ts_sec - prev_ts) / 3600.0).clip(lower=0))

    freq_series = pd.Series(0.0, index=work.index)
    for _, idx in grp.groups.items():
        freq_series.loc[idx] = _compute_30d_prior_frequency(work.loc[idx, "_ts_sec"].to_numpy())
    work["posting_frequency_30d"] = freq_series

    shifted_views = grp["target_log_views"].shift(1)
    shifted_likes = grp["log_likes_raw"].shift(1)
    shifted_comments = grp["log_comments_raw"].shift(1)

    work["creator_hist_mean_log_views"] = shifted_views.groupby(work["creator_id"]).expanding().mean().reset_index(level=0, drop=True)
    work["creator_hist_median_log_views"] = shifted_views.groupby(work["creator_id"]).expanding().median().reset_index(level=0, drop=True)
    work["creator_last_log_views"] = shifted_views
    work["creator_hist_mean_log_likes"] = shifted_likes.groupby(work["creator_id"]).expanding().mean().reset_index(level=0, drop=True)
    work["creator_hist_mean_log_comments"] = shifted_comments.groupby(work["creator_id"]).expanding().mean().reset_index(level=0, drop=True)

    return work


def _build_candidates() -> dict[str, Pipeline]:
    return {
        "linear_regression": Pipeline(
            [
                ("imputer", SimpleImputer(strategy="median")),
                ("scaler", StandardScaler()),
                ("model", Ridge(alpha=1.0)),
            ]
        ),
        "random_forest": Pipeline(
            [
                ("imputer", SimpleImputer(strategy="median")),
                (
                    "model",
                    RandomForestRegressor(
                        n_estimators=150,
                        max_depth=12,
                        min_samples_leaf=5,
                        n_jobs=-1,
                        random_state=RANDOM_STATE,
                    ),
                ),
            ]
        ),
        "hist_gradient_boosting": Pipeline(
            [
                ("imputer", SimpleImputer(strategy="median")),
                (
                    "model",
                    HistGradientBoostingRegressor(
                        max_iter=300,
                        learning_rate=0.05,
                        max_depth=6,
                        random_state=RANDOM_STATE,
                    ),
                ),
            ]
        ),
        "catboost": Pipeline(
            [
                ("imputer", SimpleImputer(strategy="median")),
                (
                    "model",
                    CatBoostRegressor(
                        iterations=400,
                        learning_rate=0.05,
                        depth=6,
                        random_seed=RANDOM_STATE,
                        verbose=0,
                    ),
                ),
            ]
        ),
    }


def train_views_v2(
    input_path: Path = DEFAULT_INPUT_PATH,
    artifact_out: Path = DEFAULT_ARTIFACT_OUT,
    report_path: Path = DEFAULT_REPORT_PATH,
) -> dict[str, Any]:
    """Train and evaluate views_v2 model on chronological splits."""
    df = pd.read_csv(input_path, low_memory=False)
    feat_df = build_views_v2_features(df)

    train_df = feat_df[feat_df["split"] == "train"]
    val_df = feat_df[feat_df["split"] == "val"]
    test_df = feat_df[feat_df["split"] == "test"]

    X_train, y_train = train_df[VIEWS_V2_FEATURE_COLS], train_df["target_log_views"].to_numpy()
    X_val, y_val = val_df[VIEWS_V2_FEATURE_COLS], val_df["target_log_views"].to_numpy()
    X_test, y_test = test_df[VIEWS_V2_FEATURE_COLS], test_df["target_log_views"].to_numpy()

    candidates = _build_candidates()
    val_results: dict[str, dict[str, float]] = {}
    fitted: dict[str, Pipeline] = {}

    for name, pipe in candidates.items():
        pipe.fit(X_train, y_train)
        fitted[name] = pipe
        val_results[name] = evaluate_log_predictions(y_val, pipe.predict(X_val))

    base_val = val_results["linear_regression"]
    for name in val_results:
        val_results[name] = add_baseline_comparison(val_results[name], base_val)

    best_name = min(val_results, key=lambda k: val_results[k]["log_rmse"])
    best_pipe = fitted[best_name]
    lo_off, hi_off = compute_residual_interval_offsets(y_val, best_pipe.predict(X_val), 0.10, 0.90)

    base_test_metrics = evaluate_log_predictions(y_test, fitted["linear_regression"].predict(X_test))
    best_test_metrics = add_baseline_comparison(
        evaluate_log_predictions(y_test, best_pipe.predict(X_test), lo_off, hi_off),
        base_test_metrics,
    )

    est = best_pipe.named_steps["model"]
    top_features: list[dict[str, Any]] = []
    if hasattr(est, "feature_importances_"):
        imp = np.asarray(est.feature_importances_, dtype=float)
        total = float(imp.sum()) or 1.0
        for idx in np.argsort(imp)[::-1][:6]:
            top_features.append({"feature": VIEWS_V2_FEATURE_COLS[idx], "importance": round(float(imp[idx] / total), 4)})

    artifact_out.parent.mkdir(parents=True, exist_ok=True)
    joblib.dump(
        {
            "model_version": "views-v2-synthetic",
            "is_synthetic_data": True,
            "source_dataset": str(input_path),
            "feature_cols": VIEWS_V2_FEATURE_COLS,
            "selected_model": best_name,
            "pipeline": best_pipe,
            "interval_offsets_log": {"lower_q10": lo_off, "upper_q90": hi_off},
            "top_features": top_features,
        },
        artifact_out,
    )

    report = {
        "model_version": "views-v2-synthetic",
        "source_dataset": str(input_path),
        "is_synthetic_data": True,
        "trained_at_utc": datetime.now(timezone.utc).isoformat(),
        "rows": int(len(feat_df)),
        "unique_creators": int(feat_df["creator_id"].nunique()),
        "splits": {"train": int(len(train_df)), "val": int(len(val_df)), "test": int(len(test_df))},
        "validation_comparison": val_results,
        "selected_model": best_name,
        "test_baseline_metrics": base_test_metrics,
        "test_selected_metrics": best_test_metrics,
        "top_features": top_features,
    }
    save_evaluation_report(report, report_path)
    return report


def main() -> None:
    parser = argparse.ArgumentParser(description="Train SpendWise views_v2 model.")
    parser.add_argument("--input", type=Path, default=DEFAULT_INPUT_PATH)
    args = parser.parse_args()

    report = train_views_v2(input_path=args.input)
    print(f"Trained views-v2-synthetic on {report['rows']} rows ({report['unique_creators']} creators)")
    print(f"Selected: {report['selected_model']}")
    print("Test metrics:", json.dumps(report["test_selected_metrics"], indent=2))
    print("Top features:", report["top_features"])


if __name__ == "__main__":
    main()
