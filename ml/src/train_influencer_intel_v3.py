"""Train SpendWise Influencer Intel v3 (India-first, zero TikTok).

Multi-platform, strictly chronological, leakage-free suite:
1. Instagram Primary (`Zenodo 18965670`, 34,811 timestamped 2023-2024 posts, 309 creators)
   - Targets: `likes` and `comments` formulated as LIFT over creator's recent median
   - Features: Strictly past-only rolling windows (last 3/5/10/20), EWM momentum,
     volatility (std/IQR), format-specific history (video/carousel/image), cadence, metadata
   - Uncertainty: Split Conformalized Multi-Quantile Regression (CatBoost MultiQuantile + CQR)
     for creator-specific, volatility-aware 80% intervals
   - Baselines: Pure Recent-Average (mandatory brief baseline), Follower-Tier Median,
     Ridge Linear, Random Forest, HistGBR, LightGBM, CatBoost, and Blended Ensemble
2. Instagram Sponsored Adjustment (`Zenodo 5082114`, 57,840 posts, 50.6% sponsored)
   - Dedicated CQR models + empirical sponsored-vs-organic lift ratios by follower tier
3. YouTube India (`INvideos.csv`, 16,307 unique Indian videos, 1,426 Indian channels)
   - Replaces broken `reels_views` (`log_R2 = -0.7793`) with real Indian YouTube views & likes
     prediction + CQR 80% intervals using strictly past-only channel history
4. Facebook Brand/Page (`UCI Facebook Live Sellers`, 7,050 fashion/cosmetics posts +
   `UCI Facebook Metrics`, 500 cosmetic posts for Paid-vs-Organic lift)
   - Reactions & shares models + CQR 80% intervals

Also runs a real **Time Machine Portfolio Backtest** on the held-out future splits of
Instagram and YouTube India comparing SpendWise (MILP + CQR uncertainty penalty) vs.
Most-Followed vs. Recent-Average across 3 simulated fee presets.

Saves `ml/artifacts/influencer_intel_v3.joblib` and
`ml/reports/evaluation_report_v3.json`.
"""

from __future__ import annotations

import json
import re
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

import joblib
import numpy as np
import pandas as pd
from catboost import CatBoostRegressor
from scipy.optimize import Bounds, LinearConstraint, milp
from sklearn.ensemble import HistGradientBoostingRegressor, RandomForestRegressor
from sklearn.impute import SimpleImputer
from sklearn.linear_model import Ridge
from sklearn.metrics import mean_absolute_error, median_absolute_error, r2_score, root_mean_squared_error
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler

try:
    from lightgbm import LGBMRegressor
except (ImportError, OSError):
    LGBMRegressor = None

GRAMMY_IG_PATH = Path("ml/data/raw/zenodo_18965670/Grammy_IG_posts_v2.csv")
ZENODO_SP_PATH = Path("ml/data/raw/zenodo_5082114/sponsored_posts.csv")
ZENODO_UN_PATH = Path("ml/data/raw/zenodo_5082114/unsponsored_posts.csv")
YT_INDIA_PATH = Path("ml/data/raw/youtube_india/INvideos.csv")
FB_LIVE_PATH = Path("ml/data/raw/facebook/live_sellers/Live_20210128.csv")
FB_METRICS_PATH = Path("ml/data/raw/facebook/metrics/dataset_Facebook.csv")

ARTIFACT_OUT = Path("ml/artifacts/influencer_intel_v3.joblib")
REPORT_OUT = Path("ml/reports/evaluation_report_v3.json")
MODEL_VERSION = "influencer-intel-v3"
RANDOM_STATE = 42


def follower_tier_code(followers: float) -> int:
    if followers < 1_000:
        return 0
    if followers < 10_000:
        return 1
    if followers < 100_000:
        return 2
    if followers < 1_000_000:
        return 3
    if followers < 10_000_000:
        return 4
    return 5


def follower_tier_name(followers: float) -> str:
    if followers < 10_000:
        return "nano_under_10k"
    if followers < 100_000:
        return "micro_10k_100k"
    if followers < 1_000_000:
        return "macro_100k_1m"
    if followers < 10_000_000:
        return "mega_1m_10m"
    return "celebrity_10m_plus"


def assign_chronological_split(n: int, train_frac: float = 0.70, val_frac: float = 0.15) -> list[str]:
    t_end = int(n * train_frac)
    v_end = int(n * (train_frac + val_frac))
    return ["train" if i < t_end else ("val" if i < v_end else "test") for i in range(n)]


def compute_metrics(
    y_true_log: np.ndarray,
    y_pred_log: np.ndarray,
    lo_log: np.ndarray | None = None,
    hi_log: np.ndarray | None = None,
    alpha: float = 0.20,
) -> dict[str, float]:
    yt = np.asarray(y_true_log, dtype=float)
    yp = np.asarray(y_pred_log, dtype=float)
    log_mae = float(mean_absolute_error(yt, yp))
    log_rmse = float(root_mean_squared_error(yt, yp))
    log_r2 = float(r2_score(yt, yp))

    yc = np.expm1(np.clip(yt, 0.0, 20.0))
    pc = np.expm1(np.clip(yp, 0.0, 20.0))
    mae = float(mean_absolute_error(yc, pc))
    rmse = float(root_mean_squared_error(yc, pc))
    med_ae = float(median_absolute_error(yc, pc))
    wmape = float(np.sum(np.abs(yc - pc)) / max(float(np.sum(yc)), 1.0))

    # Spearman-like rank correlation on log scale (crucial for portfolio ranking!)
    rank_corr = float(pd.Series(yt).corr(pd.Series(yp), method="spearman"))
    if np.isnan(rank_corr):
        rank_corr = 0.0

    out: dict[str, float] = {
        "log_mae": round(log_mae, 4),
        "log_rmse": round(log_rmse, 4),
        "log_r2": round(log_r2, 4),
        "spearman_r": round(rank_corr, 4),
        "mae": round(mae, 2),
        "rmse": round(rmse, 2),
        "median_ae": round(med_ae, 2),
        "wmape": round(wmape, 4),
    }
    if lo_log is not None and hi_log is not None:
        lo = np.asarray(lo_log, dtype=float)
        hi = np.asarray(hi_log, dtype=float)
        covered = (yt >= lo) & (yt <= hi)
        width = hi - lo
        # Winkler score (lower is better: penalizes width + miscoverage)
        below = np.maximum(0.0, lo - yt)
        above = np.maximum(0.0, yt - hi)
        winkler = width + (2.0 / alpha) * (below + above)
        out["interval_80_coverage"] = round(float(np.mean(covered)), 4)
        out["mean_interval_width_log"] = round(float(np.mean(width)), 4)
        out["median_interval_width_log"] = round(float(np.median(width)), 4)
        out["winkler_score_80"] = round(float(np.mean(winkler)), 4)
    return out


def compute_cqr_adjustment(
    y_val: np.ndarray,
    q10_val: np.ndarray,
    q90_val: np.ndarray,
    alpha: float = 0.20,
) -> float:
    """Split Conformalized Quantile Regression (Romano et al., 2019) finite-sample adjustment."""
    scores = np.maximum(q10_val - y_val, y_val - q90_val)
    n = len(scores)
    q_level = min(1.0, np.ceil((n + 1) * (1.0 - alpha)) / max(n, 1))
    return float(np.quantile(scores, q_level))


def _rolling_past_stats(
    df: pd.DataFrame,
    group_col: str,
    val_col: str,
    prefix: str,
) -> pd.DataFrame:
    """Strictly past-only rolling stats (shift(1) inside each creator/channel group)."""
    out = pd.DataFrame(index=df.index)
    shifted = df.groupby(group_col, sort=False)[val_col].shift(1)
    g = shifted.groupby(df[group_col], sort=False)

    out[f"{prefix}_last"] = shifted
    out[f"{prefix}_hist_mean"] = g.expanding(min_periods=1).mean().reset_index(level=0, drop=True)
    out[f"{prefix}_hist_median"] = g.expanding(min_periods=1).median().reset_index(level=0, drop=True)
    out[f"{prefix}_hist_std"] = g.expanding(min_periods=2).std().reset_index(level=0, drop=True)

    for w in (3, 5, 10, 20):
        out[f"{prefix}_roll{w}_mean"] = (
            g.rolling(window=w, min_periods=1).mean().reset_index(level=0, drop=True)
        )
        out[f"{prefix}_roll{w}_med"] = (
            g.rolling(window=w, min_periods=1).median().reset_index(level=0, drop=True)
        )
    out[f"{prefix}_roll5_std"] = (
        g.rolling(window=5, min_periods=2).std().reset_index(level=0, drop=True)
    )
    out[f"{prefix}_roll10_std"] = (
        g.rolling(window=10, min_periods=2).std().reset_index(level=0, drop=True)
    )
    out[f"{prefix}_roll10_iqr"] = (
        g.rolling(window=10, min_periods=3).quantile(0.75).reset_index(level=0, drop=True)
        - g.rolling(window=10, min_periods=3).quantile(0.25).reset_index(level=0, drop=True)
    )
    # Exponentially weighted momentum: short vs long memory
    out[f"{prefix}_ewm5"] = g.transform(lambda s: s.ewm(span=5, min_periods=1).mean())
    out[f"{prefix}_ewm20"] = g.transform(lambda s: s.ewm(span=20, min_periods=1).mean())
    out[f"{prefix}_momentum_5v20"] = out[f"{prefix}_ewm5"] - out[f"{prefix}_ewm20"]
    out[f"{prefix}_last_vs_med10"] = out[f"{prefix}_last"] - out[f"{prefix}_roll10_med"]
    return out


def _compute_window_post_counts(timestamps: np.ndarray, window_days: int) -> np.ndarray:
    """Count strictly prior posts within the last `window_days` days."""
    window_sec = window_days * 24 * 3600
    n = len(timestamps)
    counts = np.zeros(n, dtype=float)
    left = 0
    for right in range(n):
        while timestamps[right] - timestamps[left] > window_sec:
            left += 1
        counts[right] = float(right - left)
    return counts


def _fit_tier_prior_map(train_df: pd.DataFrame, target_col: str) -> dict[int, float]:
    """Fit cold-start fallback medians strictly on the training split."""
    global_med = float(train_df[target_col].median())
    tier_map: dict[int, float] = {-1: global_med}
    for code, grp in train_df.groupby("follower_tier"):
        tier_map[int(code)] = float(grp[target_col].median()) if len(grp) >= 5 else global_med
    return tier_map


def _apply_tier_prior(df: pd.DataFrame, tier_map: dict[int, float]) -> np.ndarray:
    fallback = tier_map.get(-1, 5.0)
    return df["follower_tier"].map(lambda c: tier_map.get(int(c), fallback)).to_numpy(dtype=float)


def _train_quantile_lift_task(
    df: pd.DataFrame,
    feature_cols: list[str],
    target_col: str,
    baseline_col: str,
    task_name: str,
    use_tier_fallback: bool = True,
    alpha: float = 0.20,
) -> tuple[dict[str, Any], dict[str, Any]]:
    """Train residual/lift models with Conformalized Multi-Quantile Regression (CQR)."""
    sub = df.dropna(subset=[target_col]).copy().reset_index(drop=True)
    train_mask = (sub["split"] == "train").to_numpy()
    val_mask = (sub["split"] == "val").to_numpy()
    test_mask = (sub["split"] == "test").to_numpy()

    train_df = sub[train_mask]
    val_df = sub[val_mask]
    test_df = sub[test_mask]

    # Cold-start baseline fit strictly on train split
    if use_tier_fallback and "follower_tier" in sub.columns:
        tier_map = _fit_tier_prior_map(train_df, target_col)
        prior_all = _apply_tier_prior(sub, tier_map)
    else:
        global_med = float(train_df[target_col].median())
        tier_map = {-1: global_med}
        prior_all = np.full(len(sub), global_med, dtype=float)

    base_raw = sub[baseline_col].to_numpy(dtype=float) if baseline_col in sub.columns else np.full(len(sub), np.nan)
    base_all = np.where(np.isfinite(base_raw), base_raw, prior_all)

    y_all = sub[target_col].to_numpy(dtype=float)
    lift_all = y_all - base_all

    X_train, y_train, b_train, l_train = sub.loc[train_mask, feature_cols], y_all[train_mask], base_all[train_mask], lift_all[train_mask]
    X_val, y_val, b_val, l_val = sub.loc[val_mask, feature_cols], y_all[val_mask], base_all[val_mask], lift_all[val_mask]
    X_test, y_test, b_test = sub.loc[test_mask, feature_cols], y_all[test_mask], base_all[test_mask]

    # Mandatory baselines on Val & Test
    recent_avg_val_metrics = compute_metrics(y_val, b_val)
    recent_avg_test_metrics = compute_metrics(y_test, b_test)

    tier_only_test = prior_all[test_mask]
    tier_test_metrics = compute_metrics(y_test, tier_only_test)

    # Candidate point-lift models
    point_candidates: dict[str, Any] = {
        "ridge_lift": Pipeline(
            [
                ("imputer", SimpleImputer(strategy="median")),
                ("scaler", StandardScaler()),
                ("model", Ridge(alpha=10.0)),
            ]
        ),
        "hist_gbr_lift": HistGradientBoostingRegressor(
            max_iter=500,
            learning_rate=0.04,
            max_depth=6,
            l2_regularization=2.0,
            early_stopping=True,
            validation_fraction=0.12,
            random_state=RANDOM_STATE,
        ),
        "catboost_lift": CatBoostRegressor(
            iterations=1200,
            learning_rate=0.04,
            depth=6,
            l2_leaf_reg=5.0,
            loss_function="RMSE",
            random_seed=RANDOM_STATE,
            verbose=0,
        ),
        "random_forest_lift": Pipeline(
            [
                ("imputer", SimpleImputer(strategy="median")),
                (
                    "model",
                    RandomForestRegressor(
                        n_estimators=160,
                        max_depth=12,
                        min_samples_leaf=8,
                        n_jobs=-1,
                        random_state=RANDOM_STATE,
                    ),
                ),
            ]
        ),
    }
    if LGBMRegressor is not None:
        point_candidates["lightgbm_lift"] = LGBMRegressor(
            n_estimators=600,
            learning_rate=0.035,
            num_leaves=31,
            min_child_samples=25,
            subsample=0.8,
            colsample_bytree=0.8,
            reg_lambda=2.0,
            random_state=RANDOM_STATE,
            verbose=-1,
        )

    val_comparison: dict[str, dict[str, float]] = {
        "recent_median_baseline": recent_avg_val_metrics,
    }
    fitted_point: dict[str, Any] = {}
    val_preds_lift: dict[str, np.ndarray] = {}
    test_preds_lift: dict[str, np.ndarray] = {}

    for name, model in point_candidates.items():
        if name == "catboost_lift":
            model.fit(X_train, l_train, eval_set=(X_val, l_val), early_stopping_rounds=80, verbose=False)
        else:
            model.fit(X_train, l_train)
        vp = model.predict(X_val)
        tp = model.predict(X_test)
        fitted_point[name] = model
        val_preds_lift[name] = vp
        test_preds_lift[name] = tp
        val_comparison[name] = compute_metrics(y_val, b_val + vp)

    # Also build an equal-weight GBDT ensemble (CatBoost + LightGBM + HistGBR)
    gbdt_keys = [k for k in ("catboost_lift", "lightgbm_lift", "hist_gbr_lift") if k in fitted_point]
    if len(gbdt_keys) >= 2:
        ens_val_lift = np.mean([val_preds_lift[k] for k in gbdt_keys], axis=0)
        ens_test_lift = np.mean([test_preds_lift[k] for k in gbdt_keys], axis=0)
        val_comparison["gbdt_ensemble_lift"] = compute_metrics(y_val, b_val + ens_val_lift)
    else:
        ens_val_lift = None
        ens_test_lift = None

    # Train CatBoost MultiQuantile (q10, q50, q90) on LIFT for creator-specific intervals!
    mq_model = CatBoostRegressor(
        iterations=1200,
        learning_rate=0.04,
        depth=6,
        l2_leaf_reg=5.0,
        loss_function="MultiQuantile:alpha=0.1,0.5,0.9",
        random_seed=RANDOM_STATE,
        verbose=0,
    )
    mq_model.fit(X_train, l_train, eval_set=(X_val, l_val), early_stopping_rounds=80, verbose=False)
    mq_val = np.asarray(mq_model.predict(X_val), dtype=float)
    mq_test = np.asarray(mq_model.predict(X_test), dtype=float)

    q10_val, q50_val, q90_val = b_val + mq_val[:, 0], b_val + mq_val[:, 1], b_val + mq_val[:, 2]
    q10_test, q50_test, q90_test = b_test + mq_test[:, 0], b_test + mq_test[:, 1], b_test + mq_test[:, 2]

    # Split Conformalized Quantile Regression (CQR) adjustment calibrated strictly on val!
    cqr_adj = compute_cqr_adjustment(y_val, q10_val, q90_val, alpha=alpha)
    cqr_lo_test = q10_test - cqr_adj
    cqr_hi_test = np.maximum(q90_test + cqr_adj, cqr_lo_test)
    val_comparison["catboost_multiquantile_cqr"] = compute_metrics(y_val, q50_val, q10_val - cqr_adj, q90_val + cqr_adj)

    # Pick best point predictor by validation log_rmse
    selectable = [k for k in val_comparison if k != "recent_median_baseline"]
    best_name = min(selectable, key=lambda k: val_comparison[k]["log_rmse"])

    if best_name == "gbdt_ensemble_lift" and ens_test_lift is not None:
        best_test_pred = b_test + ens_test_lift
        best_val_pred = b_val + ens_val_lift
        point_models_saved = {k: fitted_point[k] for k in gbdt_keys}
        point_mode = "ensemble"
    elif best_name == "catboost_multiquantile_cqr":
        best_test_pred = q50_test
        best_val_pred = q50_val
        point_models_saved = {"multiquantile": mq_model}
        point_mode = "multiquantile_q50"
    else:
        best_test_pred = b_test + test_preds_lift[best_name]
        best_val_pred = b_val + val_preds_lift[best_name]
        point_models_saved = {best_name: fitted_point[best_name]}
        point_mode = "single"

    # Ensure monotonic interval bounds around point prediction
    final_lo_test = np.minimum(cqr_lo_test, best_test_pred)
    final_hi_test = np.maximum(cqr_hi_test, best_test_pred)

    # Compare CQR intervals against naive constant global residual interval
    val_resid = y_val - best_val_pred
    const_lo_off = float(np.quantile(val_resid, alpha / 2.0))
    const_hi_off = float(np.quantile(val_resid, 1.0 - alpha / 2.0))
    const_test_metrics = compute_metrics(
        y_test, best_test_pred, best_test_pred + const_lo_off, best_test_pred + const_hi_off
    )

    test_selected_cqr = compute_metrics(y_test, best_test_pred, final_lo_test, final_hi_test)
    ridge_test_metrics = compute_metrics(y_test, b_test + test_preds_lift["ridge_lift"])

    def _pct_gain(base_v: float, model_v: float) -> float:
        return round((base_v - model_v) / max(base_v, 1e-9) * 100.0, 2)

    test_selected_cqr["vs_recent_median_rmse_pct"] = _pct_gain(recent_avg_test_metrics["log_rmse"], test_selected_cqr["log_rmse"])
    test_selected_cqr["vs_recent_median_mae_pct"] = _pct_gain(recent_avg_test_metrics["log_mae"], test_selected_cqr["log_mae"])
    test_selected_cqr["vs_tier_only_rmse_pct"] = _pct_gain(tier_test_metrics["log_rmse"], test_selected_cqr["log_rmse"])
    test_selected_cqr["vs_ridge_rmse_pct"] = _pct_gain(ridge_test_metrics["log_rmse"], test_selected_cqr["log_rmse"])

    # Failure-mode breakdown on test split (warm vs cold, video vs image, follower tiers)
    failure_slices: dict[str, dict[str, float]] = {}
    if "prior_post_count" in test_df.columns:
        pc_arr = test_df["prior_post_count"].to_numpy()
        for label, m in [
            ("cold_start_0_posts", pc_arr == 0),
            ("early_1_to_4_posts", (pc_arr >= 1) & (pc_arr <= 4)),
            ("established_5_to_19_posts", (pc_arr >= 5) & (pc_arr <= 19)),
            ("mature_20plus_posts", pc_arr >= 20),
        ]:
            if m.sum() >= 15:
                failure_slices[label] = {
                    "n": int(m.sum()),
                    **compute_metrics(y_test[m], best_test_pred[m], final_lo_test[m], final_hi_test[m]),
                }
    if "follower_tier" in test_df.columns:
        ft_arr = test_df["follower_tier"].to_numpy()
        for code in sorted(np.unique(ft_arr)):
            m = ft_arr == code
            if m.sum() >= 20:
                failure_slices[f"tier_{int(code)}"] = {
                    "n": int(m.sum()),
                    **compute_metrics(y_test[m], best_test_pred[m], final_lo_test[m], final_hi_test[m]),
                }
    if "is_video" in test_df.columns:
        v_arr = test_df["is_video"].to_numpy()
        for label, m in [("format_video", v_arr == 1), ("format_image_or_carousel", v_arr == 0)]:
            if m.sum() >= 20:
                failure_slices[label] = {
                    "n": int(m.sum()),
                    **compute_metrics(y_test[m], best_test_pred[m], final_lo_test[m], final_hi_test[m]),
                }

    # Feature importances from CatBoost lift model (or MultiQuantile)
    cb_ref = fitted_point["catboost_lift"]
    imps = np.asarray(cb_ref.get_feature_importance(), dtype=float)
    total_imp = float(imps.sum()) or 1.0
    order = np.argsort(imps)[::-1][:10]
    top_features = [
        {"feature": feature_cols[idx], "importance": round(float(imps[idx] / total_imp), 4)}
        for idx in order
    ]

    artifact_entry = {
        "task_name": task_name,
        "target_col": target_col,
        "baseline_col": baseline_col,
        "feature_cols": feature_cols,
        "selected_model_name": best_name,
        "point_mode": point_mode,
        "point_models": point_models_saved,
        "multiquantile_model": mq_model,
        "cqr_adjustment_log": round(cqr_adj, 5),
        "tier_prior_map": tier_map,
        "const_interval_offsets_log": {"lower_q10": round(const_lo_off, 5), "upper_q90": round(const_hi_off, 5)},
        "top_features": top_features,
    }

    report_entry = {
        "splits": {"train": int(train_mask.sum()), "val": int(val_mask.sum()), "test": int(test_mask.sum())},
        "validation_comparison": val_comparison,
        "selected_model": best_name,
        "cqr_adjustment_log": round(cqr_adj, 5),
        "test_baselines": {
            "tier_median_only": tier_test_metrics,
            "recent_median_baseline": recent_avg_test_metrics,
            "ridge_lift": ridge_test_metrics,
        },
        "test_selected_cqr": test_selected_cqr,
        "test_selected_constant_interval": const_test_metrics,
        "failure_mode_slices": failure_slices,
        "top_features": top_features,
        "test_predictions_df": pd.DataFrame(
            {
                "y_true_log": y_test,
                "y_pred_log": best_test_pred,
                "lo_log": final_lo_test,
                "hi_log": final_hi_test,
                "recent_med_log": b_test,
            },
            index=test_df.index,
        ),
    }
    return artifact_entry, report_entry


def build_grammy_instagram_features() -> tuple[pd.DataFrame, list[str]]:
    """Load & engineer strictly past-only features on Zenodo 18965670 (34,811 IG posts)."""
    df = pd.read_csv(GRAMMY_IG_PATH, sep=";", low_memory=False)
    df["post_dt"] = pd.to_datetime(df["post_time"], format="%Y-%m-%d_%H-%M-%S_UTC", utc=True, errors="coerce")
    df = df.dropna(subset=["post_dt", "likes", "comments", "followers"]).copy()
    df["ts"] = (df["post_dt"] - pd.Timestamp("1970-01-01", tz="UTC")).dt.total_seconds().astype("int64")
    df = df.sort_values(["ts", "user"], kind="mergesort").reset_index(drop=True)
    df["split"] = assign_chronological_split(len(df))

    df["likes"] = pd.to_numeric(df["likes"], errors="coerce").clip(lower=0)
    df["comments"] = pd.to_numeric(df["comments"], errors="coerce").clip(lower=0)
    df["followers"] = pd.to_numeric(df["followers"], errors="coerce").clip(lower=1)
    df["target_log_likes"] = np.log1p(df["likes"])
    df["target_log_comments"] = np.log1p(df["comments"])
    df["eng_rate"] = (df["likes"] + df["comments"]) / df["followers"]

    df["log_followers"] = np.log1p(df["followers"])
    df["follower_tier"] = df["followers"].apply(follower_tier_code)
    df["is_video"] = pd.to_numeric(df["video"], errors="coerce").fillna(0).astype(int)
    df["is_carousel"] = pd.to_numeric(df["carousel"], errors="coerce").fillna(0).astype(int)
    df["log_post_images"] = np.log1p(pd.to_numeric(df["post_images"], errors="coerce").fillna(1).clip(lower=0))
    df["log_caption_len"] = np.log1p(pd.to_numeric(df["length_caption"], errors="coerce").fillna(0).clip(lower=0))
    df["hashtag_count"] = pd.to_numeric(df["number_hashtags"], errors="coerce").fillna(0).clip(lower=0)
    df["has_hashtags"] = (df["hashtag_count"] > 0).astype(int)
    df["log_awards"] = np.log1p(pd.to_numeric(df["awards"], errors="coerce").fillna(0).clip(lower=0))

    df["post_hour"] = df["post_dt"].dt.hour
    df["post_dow"] = df["post_dt"].dt.day_of_week
    df["is_weekend"] = (df["post_dow"] >= 5).astype(int)
    df["hour_sin"] = np.sin(2 * np.pi * df["post_hour"] / 24.0)
    df["hour_cos"] = np.cos(2 * np.pi * df["post_hour"] / 24.0)
    df["dow_sin"] = np.sin(2 * np.pi * df["post_dow"] / 7.0)
    df["dow_cos"] = np.cos(2 * np.pi * df["post_dow"] / 7.0)

    grp = df.groupby("user", sort=False)
    df["prior_post_count"] = grp.cumcount()
    df["has_prior_history"] = (df["prior_post_count"] > 0).astype(int)
    prev_ts = grp["ts"].shift(1)
    df["log_hours_since_prev"] = np.log1p(((df["ts"] - prev_ts) / 3600.0).clip(lower=0))

    freq7 = pd.Series(0.0, index=df.index)
    freq30 = pd.Series(0.0, index=df.index)
    for _, idx in grp.groups.items():
        ts_arr = df.loc[idx, "ts"].to_numpy(dtype=np.int64)
        freq7.loc[idx] = _compute_window_post_counts(ts_arr, 7)
        freq30.loc[idx] = _compute_window_post_counts(ts_arr, 30)
    df["posting_freq_7d"] = freq7
    df["posting_freq_30d"] = freq30

    # Strictly past-only rolling history for likes, comments, and engagement rate
    likes_hist = _rolling_past_stats(df, "user", "target_log_likes", "l")
    comm_hist = _rolling_past_stats(df, "user", "target_log_comments", "c")
    eng_hist = _rolling_past_stats(df, "user", "eng_rate", "er")[["er_hist_mean", "er_roll5_mean", "er_last"]]
    df = pd.concat([df, likes_hist, comm_hist, eng_hist], axis=1)

    # Strictly past-only format-specific median (video vs image/carousel)
    df["user_fmt_key"] = df["user"].astype(str) + "_" + df["is_video"].astype(str)
    df["l_fmt_med"] = (
        df.groupby("user_fmt_key", sort=False)["target_log_likes"]
        .shift(1)
        .groupby(df["user_fmt_key"], sort=False)
        .expanding(min_periods=1)
        .median()
        .reset_index(level=0, drop=True)
    )
    df["c_fmt_med"] = (
        df.groupby("user_fmt_key", sort=False)["target_log_comments"]
        .shift(1)
        .groupby(df["user_fmt_key"], sort=False)
        .expanding(min_periods=1)
        .median()
        .reset_index(level=0, drop=True)
    )
    df["l_fmt_vs_all"] = df["l_fmt_med"] - df["l_roll10_med"]
    df["c_fmt_vs_all"] = df["c_fmt_med"] - df["c_roll10_med"]
    df["l_c_ratio_past"] = df["c_roll10_med"] - df["l_roll10_med"]

    feature_cols = [
        "log_followers",
        "follower_tier",
        "is_video",
        "is_carousel",
        "log_post_images",
        "log_caption_len",
        "hashtag_count",
        "has_hashtags",
        "post_hour",
        "post_dow",
        "is_weekend",
        "hour_sin",
        "hour_cos",
        "dow_sin",
        "dow_cos",
        "prior_post_count",
        "has_prior_history",
        "log_hours_since_prev",
        "posting_freq_7d",
        "posting_freq_30d",
        "l_last",
        "l_hist_mean",
        "l_hist_median",
        "l_hist_std",
        "l_roll3_mean",
        "l_roll5_mean",
        "l_roll5_med",
        "l_roll10_med",
        "l_roll20_mean",
        "l_roll5_std",
        "l_roll10_std",
        "l_roll10_iqr",
        "l_momentum_5v20",
        "l_last_vs_med10",
        "l_fmt_vs_all",
        "c_last",
        "c_hist_mean",
        "c_hist_median",
        "c_hist_std",
        "c_roll5_med",
        "c_roll10_med",
        "c_roll5_std",
        "c_roll10_std",
        "c_momentum_5v20",
        "c_fmt_vs_all",
        "er_hist_mean",
        "er_roll5_mean",
        "er_last",
        "l_c_ratio_past",
    ]
    return df, feature_cols


def build_zenodo_sponsored_features() -> tuple[pd.DataFrame, list[str], dict[str, Any]]:
    """Load Zenodo 5082114 (57,840 IG posts, 50.6% sponsored) & compute sponsored lift stats."""
    sp = pd.read_csv(ZENODO_SP_PATH)
    un = pd.read_csv(ZENODO_UN_PATH)
    df = pd.concat([sp.assign(is_sponsored=1), un.assign(is_sponsored=0)], ignore_index=True)
    df = df.dropna(subset=["user_followers", "likes", "comments"]).copy()
    df["user_followers"] = df["user_followers"].clip(lower=0)
    df["likes"] = df["likes"].clip(lower=0)
    df["comments"] = df["comments"].clip(lower=0)
    df = df.sort_values(["id", "user_id"], kind="mergesort").reset_index(drop=True)
    df["split"] = assign_chronological_split(len(df))

    df["target_log_likes"] = np.log1p(df["likes"])
    df["target_log_comments"] = np.log1p(df["comments"])
    df["log_followers"] = np.log1p(df["user_followers"])
    df["followers_zero_flag"] = (df["user_followers"] == 0).astype(int)
    df["follower_tier"] = df["user_followers"].apply(follower_tier_code)
    df["eng_rate"] = np.where(df["user_followers"] > 0, (df["likes"] + df["comments"]) / df["user_followers"], np.nan)

    grp = df.groupby("user_id", sort=False)
    df["prior_post_count"] = grp.cumcount()
    df["has_prior_history"] = (df["prior_post_count"] > 0).astype(int)
    lh = _rolling_past_stats(df, "user_id", "target_log_likes", "l")
    ch = _rolling_past_stats(df, "user_id", "target_log_comments", "c")
    eh = _rolling_past_stats(df, "user_id", "eng_rate", "er")[["er_hist_mean", "er_last"]]
    df = pd.concat([df, lh, ch, eh], axis=1)

    # Empirical sponsored vs organic ratio computed strictly on train split
    train_pos = df[(df["split"] == "train") & (df["user_followers"] > 0)]
    sponsored_lift: dict[str, Any] = {}
    for code, g in train_pos.groupby("follower_tier"):
        g_sp = g[g["is_sponsored"] == 1]["target_log_likes"]
        g_un = g[g["is_sponsored"] == 0]["target_log_likes"]
        if len(g_sp) >= 30 and len(g_un) >= 30:
            delta_log = float(g_sp.median() - g_un.median())
            sponsored_lift[f"tier_{int(code)}"] = {
                "sponsored_n": int(len(g_sp)),
                "unsponsored_n": int(len(g_un)),
                "median_likes_ratio": round(float(np.exp(delta_log)), 3),
                "median_log_delta": round(delta_log, 4),
            }

    feature_cols = [
        "log_followers",
        "followers_zero_flag",
        "follower_tier",
        "is_sponsored",
        "prior_post_count",
        "has_prior_history",
        "l_last",
        "l_hist_mean",
        "l_hist_median",
        "l_hist_std",
        "l_roll5_med",
        "l_roll10_med",
        "l_momentum_5v20",
        "c_last",
        "c_hist_mean",
        "c_hist_median",
        "c_roll5_med",
        "er_hist_mean",
        "er_last",
    ]
    return df, feature_cols, sponsored_lift


def build_youtube_india_features() -> tuple[pd.DataFrame, list[str]]:
    """Load INvideos.csv (real Indian YouTube Trending) and build leak-free channel features."""
    raw = pd.read_csv(YT_INDIA_PATH, low_memory=False)
    raw["publish_dt"] = pd.to_datetime(raw["publish_time"], utc=True, errors="coerce")
    raw["trending_dt"] = pd.to_datetime(raw["trending_date"], format="%y.%d.%m", utc=True, errors="coerce")
    raw = raw.dropna(subset=["publish_dt", "trending_dt", "views", "likes"]).copy()
    # Keep each video's earliest trending snapshot to avoid multi-day duplicates leaking
    raw = raw.sort_values(["video_id", "trending_dt"], kind="mergesort").drop_duplicates("video_id", keep="first")
    raw = raw.sort_values(["publish_dt", "video_id"], kind="mergesort").reset_index(drop=True)
    raw["split"] = assign_chronological_split(len(raw))

    raw["views"] = pd.to_numeric(raw["views"], errors="coerce").clip(lower=0)
    raw["likes"] = pd.to_numeric(raw["likes"], errors="coerce").clip(lower=0)
    raw["comment_count"] = pd.to_numeric(raw["comment_count"], errors="coerce").fillna(0).clip(lower=0)
    raw["target_log_views"] = np.log1p(raw["views"])
    raw["target_log_likes"] = np.log1p(raw["likes"])

    raw["age_hours"] = ((raw["trending_dt"] - raw["publish_dt"]).dt.total_seconds() / 3600.0).clip(lower=1.0, upper=24 * 365)
    raw["log_age_hours"] = np.log1p(raw["age_hours"])
    raw["category_id"] = pd.to_numeric(raw["category_id"], errors="coerce").fillna(0).astype(int)
    raw["comments_disabled"] = raw["comments_disabled"].astype(int)
    raw["ratings_disabled"] = raw["ratings_disabled"].astype(int)

    title = raw["title"].fillna("").astype(str)
    desc = raw["description"].fillna("").astype(str)
    tags = raw["tags"].fillna("").astype(str)

    raw["title_char_len"] = title.str.len()
    raw["title_word_count"] = title.str.split().str.len()
    raw["title_has_caps_ratio"] = title.apply(lambda s: sum(1 for c in s if c.isupper()) / max(len(s), 1))
    raw["title_has_excl"] = title.str.count(r"!")
    raw["title_has_indic_script"] = title.apply(lambda s: int(bool(re.search(r"[\u0900-\u0D7F]", s))))
    raw["desc_char_len"] = desc.str.len()
    raw["log_desc_len"] = np.log1p(raw["desc_char_len"])
    raw["desc_has_link"] = desc.str.contains(r"https?://", regex=True).astype(int)
    raw["tag_count"] = tags.apply(lambda s: 0 if s in ("[none]", "") else len(s.split("|")))

    raw["publish_hour"] = raw["publish_dt"].dt.hour
    raw["publish_dow"] = raw["publish_dt"].dt.day_of_week
    raw["is_weekend"] = (raw["publish_dow"] >= 5).astype(int)
    raw["hour_sin"] = np.sin(2 * np.pi * raw["publish_hour"] / 24.0)
    raw["hour_cos"] = np.cos(2 * np.pi * raw["publish_hour"] / 24.0)
    raw["dow_sin"] = np.sin(2 * np.pi * raw["publish_dow"] / 7.0)
    raw["dow_cos"] = np.cos(2 * np.pi * raw["publish_dow"] / 7.0)

    raw["ts"] = (raw["publish_dt"] - pd.Timestamp("1970-01-01", tz="UTC")).dt.total_seconds().astype("int64")
    grp = raw.groupby("channel_title", sort=False)
    raw["prior_post_count"] = grp.cumcount()
    raw["has_prior_history"] = (raw["prior_post_count"] > 0).astype(int)
    raw["log_hours_since_prev"] = np.log1p(((raw["ts"] - grp["ts"].shift(1)) / 3600.0).clip(lower=0))

    vh = _rolling_past_stats(raw, "channel_title", "target_log_views", "v")
    lh = _rolling_past_stats(raw, "channel_title", "target_log_likes", "l")
    ch = _rolling_past_stats(raw, "channel_title", "comment_count", "cm")[["cm_hist_mean"]]
    raw = pd.concat([raw, vh, lh, ch], axis=1)
    raw["v_to_l_past_diff"] = raw["l_roll10_med"] - raw["v_roll10_med"]

    feature_cols = [
        "log_age_hours",
        "category_id",
        "comments_disabled",
        "ratings_disabled",
        "title_char_len",
        "title_word_count",
        "title_has_caps_ratio",
        "title_has_excl",
        "title_has_indic_script",
        "log_desc_len",
        "desc_has_link",
        "tag_count",
        "publish_hour",
        "publish_dow",
        "is_weekend",
        "hour_sin",
        "hour_cos",
        "dow_sin",
        "dow_cos",
        "prior_post_count",
        "has_prior_history",
        "log_hours_since_prev",
        "v_last",
        "v_hist_mean",
        "v_hist_median",
        "v_hist_std",
        "v_roll3_mean",
        "v_roll5_med",
        "v_roll10_med",
        "v_roll5_std",
        "v_momentum_5v20",
        "l_last",
        "l_hist_median",
        "l_roll5_med",
        "l_roll10_med",
        "l_roll5_std",
        "l_momentum_5v20",
        "v_to_l_past_diff",
    ]
    return raw, feature_cols


def build_facebook_features() -> tuple[pd.DataFrame, list[str], dict[str, Any]]:
    """Load UCI Facebook Live Sellers (7,050 fashion/cosmetics posts) + Paid lift stats."""
    df = pd.read_csv(FB_LIVE_PATH)
    df["pub_dt"] = pd.to_datetime(df["status_published"], format="%m/%d/%Y %H:%M", errors="coerce")
    df = df.dropna(subset=["pub_dt", "num_reactions"]).copy()
    df = df.sort_values(["pub_dt", "status_id"], kind="mergesort").reset_index(drop=True)
    df["split"] = assign_chronological_split(len(df))

    df["target_log_reactions"] = np.log1p(pd.to_numeric(df["num_reactions"], errors="coerce").clip(lower=0))
    df["target_log_shares"] = np.log1p(pd.to_numeric(df["num_shares"], errors="coerce").clip(lower=0))

    stype = df["status_type"].fillna("photo").astype(str).str.lower()
    df["is_video"] = (stype == "video").astype(int)
    df["is_photo"] = (stype == "photo").astype(int)
    df["is_link"] = (stype == "link").astype(int)
    df["is_status"] = (stype == "status").astype(int)

    df["pub_hour"] = df["pub_dt"].dt.hour
    df["pub_dow"] = df["pub_dt"].dt.day_of_week
    df["pub_month"] = df["pub_dt"].dt.month
    df["is_weekend"] = (df["pub_dow"] >= 5).astype(int)
    df["hour_sin"] = np.sin(2 * np.pi * df["pub_hour"] / 24.0)
    df["hour_cos"] = np.cos(2 * np.pi * df["pub_hour"] / 24.0)
    df["dow_sin"] = np.sin(2 * np.pi * df["pub_dow"] / 7.0)
    df["dow_cos"] = np.cos(2 * np.pi * df["pub_dow"] / 7.0)

    df["page_group"] = "fb_brand_pool"
    df["ts"] = (df["pub_dt"] - pd.Timestamp("1970-01-01")).dt.total_seconds().astype("int64")
    df["prior_post_count"] = np.arange(len(df))
    df["log_hours_since_prev"] = np.log1p((df["ts"].diff() / 3600.0).clip(lower=0))

    rh = _rolling_past_stats(df, "page_group", "target_log_reactions", "r")
    sh = _rolling_past_stats(df, "page_group", "target_log_shares", "s")
    df = pd.concat([df, rh, sh], axis=1)

    # Format-specific rolling median
    df["r_fmt_med"] = (
        df.groupby("status_type", sort=False)["target_log_reactions"]
        .shift(1)
        .groupby(df["status_type"], sort=False)
        .rolling(20, min_periods=1)
        .median()
        .reset_index(level=0, drop=True)
    )
    df["s_fmt_med"] = (
        df.groupby("status_type", sort=False)["target_log_shares"]
        .shift(1)
        .groupby(df["status_type"], sort=False)
        .rolling(20, min_periods=1)
        .median()
        .reset_index(level=0, drop=True)
    )

    # Paid vs Organic lift from UCI Facebook Metrics (500 cosmetic brand posts)
    fb_m = pd.read_csv(FB_METRICS_PATH, sep=";")
    fb_m = fb_m.dropna(subset=["Paid", "Lifetime Post Total Reach", "Total Interactions"]).copy()
    paid = fb_m[fb_m["Paid"] == 1]
    org = fb_m[fb_m["Paid"] == 0]
    paid_summary = {
        "source": "UCI Facebook Metrics (500 cosmetic brand posts)",
        "paid_n": int(len(paid)),
        "organic_n": int(len(org)),
        "paid_median_reach": float(paid["Lifetime Post Total Reach"].median()),
        "organic_median_reach": float(org["Lifetime Post Total Reach"].median()),
        "reach_lift_ratio": round(
            float(paid["Lifetime Post Total Reach"].median() / max(org["Lifetime Post Total Reach"].median(), 1.0)), 3
        ),
        "paid_median_interactions": float(paid["Total Interactions"].median()),
        "organic_median_interactions": float(org["Total Interactions"].median()),
        "interactions_lift_ratio": round(
            float(paid["Total Interactions"].median() / max(org["Total Interactions"].median(), 1.0)), 3
        ),
    }

    feature_cols = [
        "is_video",
        "is_photo",
        "is_link",
        "is_status",
        "pub_hour",
        "pub_dow",
        "pub_month",
        "is_weekend",
        "hour_sin",
        "hour_cos",
        "dow_sin",
        "dow_cos",
        "log_hours_since_prev",
        "r_last",
        "r_roll5_med",
        "r_roll10_med",
        "r_roll20_mean",
        "r_roll10_std",
        "r_momentum_5v20",
        "r_fmt_med",
        "s_last",
        "s_roll10_med",
        "s_roll10_std",
        "s_fmt_med",
    ]
    return df, feature_cols, paid_summary


def _solve_knapsack(values: np.ndarray, costs: np.ndarray, budget: float) -> list[int]:
    n = len(values)
    if n == 0 or budget <= 0:
        return []
    res = milp(
        c=-np.maximum(values, 0.0),
        integrality=np.ones(n, dtype=int),
        bounds=Bounds(lb=np.zeros(n), ub=np.ones(n)),
        constraints=LinearConstraint(costs.reshape(1, -1), lb=-np.inf, ub=budget),
    )
    if not res.success or res.x is None:
        return []
    return [i for i, v in enumerate(res.x) if v > 0.5]


def run_time_machine_backtest(
    test_meta_df: pd.DataFrame,
    pred_df: pd.DataFrame,
    entity_col: str,
    size_col: str | None,
    budget_inr: float = 1_000_000.0,
    fee_presets: dict[str, float] | None = None,
) -> dict[str, Any]:
    """Backtest SpendWise (MILP + CQR penalty) vs. Most-Followed vs. Recent-Average on REAL held-out posts."""
    if fee_presets is None:
        fee_presets = {"lean": 0.75, "standard": 1.0, "premium": 1.30}

    joined = test_meta_df.loc[pred_df.index].copy()
    for col in ("y_true_log", "y_pred_log", "lo_log", "hi_log", "recent_med_log"):
        joined[col] = pred_df[col].to_numpy()
    joined["actual_result"] = np.expm1(np.clip(joined["y_true_log"], 0.0, 20.0))
    joined["pred_result"] = np.expm1(np.clip(joined["y_pred_log"], 0.0, 20.0))
    joined["recent_med_result"] = np.expm1(np.clip(joined["recent_med_log"], 0.0, 20.0))
    joined["rel_width"] = (
        np.expm1(np.clip(joined["hi_log"], 0.0, 20.0)) - np.expm1(np.clip(joined["lo_log"], 0.0, 20.0))
    ) / np.maximum(joined["pred_result"], 1.0)

    # One held-out post per creator/channel (earliest unseen future post in test window)
    pool = joined.sort_index().groupby(entity_col, sort=False).first().reset_index()
    if len(pool) < 10:
        return {"status": "insufficient_entities", "n_entities": int(len(pool))}

    # Simulated Indian rate card (sub-linear in followers/prior scale — transparently labeled!)
    if size_col and size_col in pool.columns:
        scale = np.maximum(pool[size_col].to_numpy(dtype=float), 1_000.0)
    else:
        scale = np.maximum(pool["recent_med_result"].to_numpy(dtype=float) * 20.0, 5_000.0)
    base_cost = np.clip(np.round((2.2 * (scale ** 0.72)) / 1_000.0) * 1_000.0, 5_000.0, budget_inr * 0.35)

    # Set budget realistically relative to median cost (~12 creators worth)
    eff_budget = float(np.median(base_cost) * 12.0)

    scenarios: dict[str, Any] = {}
    for preset_name, mult in fee_presets.items():
        costs = np.round(base_cost * mult / 1_000.0) * 1_000.0
        # 1. SpendWise: MILP maximizing E[Result] / (1 + 0.12 * rel_width)
        sw_val = pool["pred_result"].to_numpy() / (1.0 + 0.12 * np.clip(pool["rel_width"].to_numpy(), 0.0, 10.0))
        sw_idx = _solve_knapsack(sw_val, costs, eff_budget)

        # 2. Recent-Average Greedy / MILP
        ra_val = pool["recent_med_result"].to_numpy()
        ra_idx = _solve_knapsack(ra_val, costs, eff_budget)

        # 3. Naive Most-Followed / Largest-Scale Greedy
        order = np.argsort(scale)[::-1]
        mf_idx: list[int] = []
        rem = eff_budget
        for i in order:
            if costs[i] <= rem:
                mf_idx.append(int(i))
                rem -= costs[i]

        sw_actual = float(pool.iloc[sw_idx]["actual_result"].sum())
        ra_actual = float(pool.iloc[ra_idx]["actual_result"].sum())
        mf_actual = float(pool.iloc[mf_idx]["actual_result"].sum())

        scenarios[preset_name] = {
            "budget_inr_simulated": round(eff_budget, 0),
            "spendwise_ml_cqr": {
                "selected_count": len(sw_idx),
                "allocated": round(float(costs[sw_idx].sum()), 0),
                "realized_actual_total": round(sw_actual, 0),
            },
            "recent_average_milp": {
                "selected_count": len(ra_idx),
                "allocated": round(float(costs[ra_idx].sum()), 0),
                "realized_actual_total": round(ra_actual, 0),
            },
            "most_followed_baseline": {
                "selected_count": len(mf_idx),
                "allocated": round(float(costs[mf_idx].sum()), 0),
                "realized_actual_total": round(mf_actual, 0),
            },
            "spendwise_vs_most_followed_pct": round((sw_actual - mf_actual) / max(mf_actual, 1.0) * 100.0, 2),
            "spendwise_vs_recent_avg_pct": round((sw_actual - ra_actual) / max(ra_actual, 1.0) * 100.0, 2),
        }

    return {
        "n_candidate_entities": int(len(pool)),
        "note": "Simulated sub-linear rate-card fees evaluated against REAL held-out future post outcomes.",
        "scenarios": scenarios,
    }


def main() -> None:
    print("Building features for Influencer Intel v3 (India-first, zero TikTok)...")
    ig_df, ig_cols = build_grammy_instagram_features()
    print(f"  Instagram 2023-2024 (Zenodo 18965670): {ig_df.shape}, features={len(ig_cols)}")

    sp_df, sp_cols, sponsored_lift = build_zenodo_sponsored_features()
    print(f"  Instagram Sponsored (Zenodo 5082114):  {sp_df.shape}, features={len(sp_cols)}")

    yt_df, yt_cols = build_youtube_india_features()
    print(f"  YouTube India (INvideos.csv):          {yt_df.shape}, features={len(yt_cols)}")

    fb_df, fb_cols, fb_paid_summary = build_facebook_features()
    print(f"  Facebook (UCI Live Sellers):           {fb_df.shape}, features={len(fb_cols)}")

    artifacts: dict[str, Any] = {}
    reports: dict[str, Any] = {}
    backtests: dict[str, Any] = {}

    tasks = [
        ("instagram_likes", ig_df, ig_cols, "target_log_likes", "l_roll10_med", True),
        ("instagram_comments", ig_df, ig_cols, "target_log_comments", "c_roll10_med", True),
        ("instagram_sponsored_likes", sp_df, sp_cols, "target_log_likes", "l_roll10_med", True),
        ("instagram_sponsored_comments", sp_df, sp_cols, "target_log_comments", "c_roll10_med", True),
        ("youtube_india_views", yt_df, yt_cols, "target_log_views", "v_roll10_med", False),
        ("youtube_india_likes", yt_df, yt_cols, "target_log_likes", "l_roll10_med", False),
        ("facebook_reactions", fb_df, fb_cols, "target_log_reactions", "r_roll10_med", False),
        ("facebook_shares", fb_df, fb_cols, "target_log_shares", "s_roll10_med", False),
    ]

    for task_name, df, cols, target, base_col, use_tier in tasks:
        print(f"\nTraining [{task_name}]...")
        art, rep = _train_quantile_lift_task(df, cols, target, base_col, task_name, use_tier_fallback=use_tier)
        test_df_preds = rep.pop("test_predictions_df")
        artifacts[task_name] = art
        reports[task_name] = rep
        m = rep["test_selected_cqr"]
        print(
            f"  BEST={rep['selected_model']} | log_RMSE={m['log_rmse']} (vs recent_med {m['vs_recent_median_rmse_pct']:+.2f}%, "
            f"vs ridge {m['vs_ridge_rmse_pct']:+.2f}%) | log_R2={m['log_r2']} | spearman={m['spearman_r']} | "
            f"CQR_80_cov={m['interval_80_coverage']*100:.2f}% | winkler={m['winkler_score_80']}"
        )

        if task_name == "instagram_likes":
            backtests["instagram_2023_2024"] = run_time_machine_backtest(
                ig_df, test_df_preds, entity_col="user", size_col="followers"
            )
        elif task_name == "youtube_india_views":
            backtests["youtube_india_views"] = run_time_machine_backtest(
                yt_df, test_df_preds, entity_col="channel_title", size_col=None
            )

    bundle = {
        "model_version": MODEL_VERSION,
        "trained_at_utc": datetime.now(timezone.utc).isoformat(),
        "market_focus": "India-first (Instagram, Facebook, YouTube India; zero TikTok)",
        "models": artifacts,
        "empirical_lifts": {
            "instagram_sponsored_vs_organic": sponsored_lift,
            "facebook_paid_vs_organic": fb_paid_summary,
        },
    }
    ARTIFACT_OUT.parent.mkdir(parents=True, exist_ok=True)
    joblib.dump(bundle, ARTIFACT_OUT, compress=3)

    report = {
        "model_version": MODEL_VERSION,
        "trained_at_utc": bundle["trained_at_utc"],
        "market_focus": bundle["market_focus"],
        "datasets": {
            "instagram_primary": {
                "source": "Zenodo 18965670 (CC-BY-4.0)",
                "rows": int(len(ig_df)),
                "unique_creators": int(ig_df["user"].nunique()),
                "date_range_utc": [str(ig_df["post_dt"].min()), str(ig_df["post_dt"].max())],
            },
            "instagram_sponsored": {
                "source": "Zenodo 5082114 (CC-BY-4.0)",
                "rows": int(len(sp_df)),
                "unique_creators": int(sp_df["user_id"].nunique()),
                "sponsored_share": round(float(sp_df["is_sponsored"].mean()), 4),
            },
            "youtube_india": {
                "source": "INvideos.csv (YouTube Trending India)",
                "rows": int(len(yt_df)),
                "unique_channels": int(yt_df["channel_title"].nunique()),
                "date_range_utc": [str(yt_df["publish_dt"].min()), str(yt_df["publish_dt"].max())],
            },
            "facebook": {
                "source": "UCI Facebook Live Sellers (7,050) + UCI Facebook Metrics (500)",
                "rows": int(len(fb_df)),
                "date_range": [str(fb_df["pub_dt"].min()), str(fb_df["pub_dt"].max())],
            },
        },
        "empirical_lifts": bundle["empirical_lifts"],
        "tasks": reports,
        "time_machine_backtests": backtests,
        "limitations": [
            "Follower counts in Instagram datasets are snapshots, not historical follower counts at each post timestamp.",
            "Creator fee cards in Time Machine portfolio backtests are simulated (sub-linear in follower/recent scale); outcomes are REAL held-out future posts.",
            "Zenodo 18965670 covers Grammy-awarded music artists (skewing larger than Indian micro-creators); Zenodo 5082114 provides broad nano-to-mega sponsored/organic coverage.",
            "INvideos.csv covers trending Indian YouTube videos (selection bias toward high-reach channels).",
            "No TikTok data is used anywhere in this pipeline (banned in India).",
        ],
    }
    REPORT_OUT.parent.mkdir(parents=True, exist_ok=True)
    REPORT_OUT.write_text(json.dumps(report, indent=2), encoding="utf-8")
    print(f"\nSaved artifact -> {ARTIFACT_OUT} ({ARTIFACT_OUT.stat().st_size / 1e6:.2f} MB)")
    print(f"Saved report   -> {REPORT_OUT}")


if __name__ == "__main__":
    main()
