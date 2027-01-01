"""Evaluation utilities for SpendWise Influencer Intel models.

Computes metrics in both log1p space and original count space, baseline
improvements, and empirical prediction interval coverage.
"""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any

import numpy as np
from sklearn.metrics import mean_absolute_error, median_absolute_error, r2_score, root_mean_squared_error


def evaluate_log_predictions(
    y_true_log: np.ndarray,
    y_pred_log: np.ndarray,
    lower_offset_log: float | None = None,
    upper_offset_log: float | None = None,
) -> dict[str, float]:
    """Evaluate predictions made in log1p space on both log and original count scales."""
    y_true_log = np.asarray(y_true_log, dtype=float)
    y_pred_log = np.asarray(y_pred_log, dtype=float)

    log_mae = float(mean_absolute_error(y_true_log, y_pred_log))
    log_rmse = float(root_mean_squared_error(y_true_log, y_pred_log))
    log_r2 = float(r2_score(y_true_log, y_pred_log))

    y_true_cnt = np.expm1(np.clip(y_true_log, 0.0, 20.0))
    y_pred_cnt = np.expm1(np.clip(y_pred_log, 0.0, 20.0))

    mae = float(mean_absolute_error(y_true_cnt, y_pred_cnt))
    rmse = float(root_mean_squared_error(y_true_cnt, y_pred_cnt))
    med_ae = float(median_absolute_error(y_true_cnt, y_pred_cnt))

    metrics: dict[str, float] = {
        "log_mae": round(log_mae, 4),
        "log_rmse": round(log_rmse, 4),
        "log_r2": round(log_r2, 4),
        "mae": round(mae, 2),
        "rmse": round(rmse, 2),
        "median_ae": round(med_ae, 2),
    }

    if lower_offset_log is not None and upper_offset_log is not None:
        lo = y_pred_log + lower_offset_log
        hi = y_pred_log + upper_offset_log
        covered = (y_true_log >= lo) & (y_true_log <= hi)
        metrics["interval_80_coverage"] = round(float(np.mean(covered)), 4)

    return metrics


def compute_residual_interval_offsets(
    y_val_log: np.ndarray,
    y_val_pred_log: np.ndarray,
    lower_q: float = 0.10,
    upper_q: float = 0.90,
) -> tuple[float, float]:
    """Compute empirical residual quantiles on validation data for prediction intervals."""
    residuals = np.asarray(y_val_log, dtype=float) - np.asarray(y_val_pred_log, dtype=float)
    return float(np.quantile(residuals, lower_q)), float(np.quantile(residuals, upper_q))


def add_baseline_comparison(
    model_metrics: dict[str, float],
    baseline_metrics: dict[str, float],
) -> dict[str, float]:
    """Add percentage improvement over baseline for log_rmse and log_mae."""
    out = dict(model_metrics)
    base_rmse = baseline_metrics["log_rmse"]
    base_mae = baseline_metrics["log_mae"]
    out["log_rmse_improvement_pct"] = round((base_rmse - out["log_rmse"]) / max(base_rmse, 1e-9) * 100, 2)
    out["log_mae_improvement_pct"] = round((base_mae - out["log_mae"]) / max(base_mae, 1e-9) * 100, 2)
    return out


def save_evaluation_report(report: dict[str, Any], path: Path) -> None:
    """Persist evaluation report JSON."""
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(report, indent=2), encoding="utf-8")
