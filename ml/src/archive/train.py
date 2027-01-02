"""Model training & comparison for SpendWise Influencer Intel.

Trains and compares Linear Regression (baseline), Random Forest, LightGBM,
and CatBoost across chronological train/val/test splits for:
1. Zenodo `likes` (`target_log_likes`)
2. Zenodo `comments` (`target_log_comments`)
3. Reels `views` (`target_log_views`)

Selects the best model per target by validation `log_rmse`, calibrates 80%
prediction interval offsets on validation residuals, evaluates on the held-out
chronological test split, and saves the artifact bundle.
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

try:
    from lightgbm import LGBMRegressor
except (ImportError, OSError):
    LGBMRegressor = None

from evaluate import (
    add_baseline_comparison,
    compute_residual_interval_offsets,
    evaluate_log_predictions,
    save_evaluation_report,
)
from features import REELS_FEATURE_COLS, ZENODO_FEATURE_COLS

DEFAULT_PROCESSED_DIR = Path("ml/data/processed")
DEFAULT_ARTIFACT_PATH = Path("ml/artifacts/influencer_intel_v1.joblib")
DEFAULT_REPORT_PATH = Path("ml/reports/evaluation_report.json")
MODEL_VERSION = "influencer-intel-v1"
RANDOM_STATE = 42


def _build_candidates() -> dict[str, Pipeline]:
    """Return candidate scikit-learn Pipelines with train-only imputation."""
    candidates: dict[str, Pipeline] = {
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
    if LGBMRegressor is not None:
        candidates["lightgbm"] = Pipeline(
            [
                ("imputer", SimpleImputer(strategy="median")),
                (
                    "model",
                    LGBMRegressor(
                        n_estimators=300,
                        learning_rate=0.05,
                        num_leaves=31,
                        subsample_for_bin=50000,
                        random_state=RANDOM_STATE,
                        verbose=-1,
                    ),
                ),
            ]
        )
    return candidates


def _extract_top_features(pipeline: Pipeline, feature_cols: list[str], top_k: int = 5) -> list[dict[str, Any]]:
    """Extract top important features from the fitted estimator."""
    estimator = pipeline.named_steps["model"]
    if hasattr(estimator, "feature_importances_"):
        importances = np.asarray(estimator.feature_importances_, dtype=float)
    elif hasattr(estimator, "coef_"):
        importances = np.abs(np.asarray(estimator.coef_, dtype=float))
    else:
        return []

    total = float(importances.sum()) or 1.0
    order = np.argsort(importances)[::-1][:top_k]
    return [
        {"feature": feature_cols[idx], "importance": round(float(importances[idx] / total), 4)}
        for idx in order
    ]


def train_target_suite(
    df: pd.DataFrame,
    feature_cols: list[str],
    target_col: str,
    task_name: str,
) -> tuple[dict[str, Any], dict[str, Any]]:
    """Train and compare all candidates for a single target on chronological splits."""
    sub = df.dropna(subset=[target_col]).copy()
    train_df = sub[sub["split"] == "train"]
    val_df = sub[sub["split"] == "val"]
    test_df = sub[sub["split"] == "test"]

    X_train, y_train = train_df[feature_cols], train_df[target_col].to_numpy()
    X_val, y_val = val_df[feature_cols], val_df[target_col].to_numpy()
    X_test, y_test = test_df[feature_cols], test_df[target_col].to_numpy()

    candidates = _build_candidates()
    val_results: dict[str, dict[str, float]] = {}
    fitted: dict[str, Pipeline] = {}

    for name, pipe in candidates.items():
        pipe.fit(X_train, y_train)
        fitted[name] = pipe
        val_pred = pipe.predict(X_val)
        val_results[name] = evaluate_log_predictions(y_val, val_pred)

    baseline_val = val_results["linear_regression"]
    for name in val_results:
        val_results[name] = add_baseline_comparison(val_results[name], baseline_val)

    best_name = min(val_results, key=lambda k: val_results[k]["log_rmse"])
    best_pipe = fitted[best_name]

    # Calibrate 80% prediction interval offsets on validation residuals
    best_val_pred = best_pipe.predict(X_val)
    lo_off, hi_off = compute_residual_interval_offsets(y_val, best_val_pred, 0.10, 0.90)

    # Evaluate baseline and best model on chronological test split
    base_test_pred = fitted["linear_regression"].predict(X_test)
    base_test_metrics = evaluate_log_predictions(y_test, base_test_pred)

    best_test_pred = best_pipe.predict(X_test)
    best_test_metrics = evaluate_log_predictions(y_test, best_test_pred, lo_off, hi_off)
    best_test_metrics = add_baseline_comparison(best_test_metrics, base_test_metrics)

    top_features = _extract_top_features(best_pipe, feature_cols)

    artifact_entry = {
        "task_name": task_name,
        "target_col": target_col,
        "feature_cols": feature_cols,
        "best_model_name": best_name,
        "pipeline": best_pipe,
        "interval_offsets_log": {"lower_q10": lo_off, "upper_q90": hi_off},
        "top_features": top_features,
    }

    report_entry = {
        "splits": {"train": int(len(train_df)), "val": int(len(val_df)), "test": int(len(test_df))},
        "validation_comparison": val_results,
        "selected_model": best_name,
        "interval_offsets_log": {"lower_q10": round(lo_off, 4), "upper_q90": round(hi_off, 4)},
        "test_baseline_metrics": base_test_metrics,
        "test_selected_metrics": best_test_metrics,
        "top_features": top_features,
    }
    return artifact_entry, report_entry


def train_all(
    processed_dir: Path = DEFAULT_PROCESSED_DIR,
    artifact_path: Path = DEFAULT_ARTIFACT_PATH,
    report_path: Path = DEFAULT_REPORT_PATH,
) -> dict[str, Any]:
    """Train all Influencer Intel models and save artifacts + evaluation report."""
    models_bundle: dict[str, Any] = {}
    eval_report: dict[str, Any] = {
        "model_version": MODEL_VERSION,
        "trained_at_utc": datetime.now(timezone.utc).isoformat(),
        "tasks": {},
    }

    zenodo_path = processed_dir / "zenodo_features.csv"
    if zenodo_path.exists():
        z_df = pd.read_csv(zenodo_path, low_memory=False)
        for task_name, target_col in [
            ("zenodo_likes", "target_log_likes"),
            ("zenodo_comments", "target_log_comments"),
        ]:
            art, rep = train_target_suite(z_df, ZENODO_FEATURE_COLS, target_col, task_name)
            models_bundle[task_name] = art
            eval_report["tasks"][task_name] = rep

    reels_path = processed_dir / "reels_features.csv"
    if reels_path.exists():
        r_df = pd.read_csv(reels_path, low_memory=False)
        art, rep = train_target_suite(r_df, REELS_FEATURE_COLS, "target_log_views", "reels_views")
        models_bundle["reels_views"] = art
        eval_report["tasks"]["reels_views"] = rep

    artifact_path.parent.mkdir(parents=True, exist_ok=True)
    joblib.dump(
        {
            "model_version": MODEL_VERSION,
            "trained_at_utc": eval_report["trained_at_utc"],
            "models": models_bundle,
        },
        artifact_path,
    )
    save_evaluation_report(eval_report, report_path)
    return eval_report


def main() -> None:
    parser = argparse.ArgumentParser(description="Train SpendWise Influencer Intel models.")
    parser.add_argument("--processed-dir", type=Path, default=DEFAULT_PROCESSED_DIR)
    parser.add_argument("--artifact-path", type=Path, default=DEFAULT_ARTIFACT_PATH)
    parser.add_argument("--report-path", type=Path, default=DEFAULT_REPORT_PATH)
    args = parser.parse_args()

    report = train_all(args.processed_dir, args.artifact_path, args.report_path)
    for task, info in report["tasks"].items():
        print(f"\n=== {task.upper()} (selected: {info['selected_model']}) ===")
        print("Test metrics:", json.dumps(info["test_selected_metrics"], indent=2))
        print("Top features:", info["top_features"])


if __name__ == "__main__":
    main()
