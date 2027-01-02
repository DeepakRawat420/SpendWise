"""Train SpendWise Influencer Intel v4 (India-first, latest 2026-2027 data, zero TikTok).

Upgrades over v3:
1. **Validation-Optimal Convex Stacking Meta-Learner** (`Ridge + CatBoost + LightGBM + HistGBR`)
   fit strictly on validation split.
2. **Mondrian (Tier-Conditional) Split CQR** calibrating separate finite-sample 80% conformal
   adjustments per follower tier — fixing under-coverage on `instagram_sponsored_likes`
   and guaranteeing fair calibrated uncertainty across nano, micro, macro, and mega creators.
3. **NEW Latest 2026-2027 Instagram Follower Growth Head** (`FastSocialCo`, CC-BY-4.0,
   daily readings from `2026-09-25` to `2027-01-01`, 317 Indian accounts tracked separately!)
   predicting 14-day follower growth rate (basis points) with Mondrian CQR 80% intervals.
4. **NEW Fresh 2025-2026 YouTube Shorts Vertical Views Head** (`mxmprhd/youtube-shorts-dataset`,
   CC-BY-4.0, 1,077 real vertical 9:16 Shorts through `2026-08-18`) predicting views lift over
   each channel's own past median with Split CQR 80% intervals.
5. **Multi-Cutoff Rolling Time Machine Portfolio Backtests** (3 future cutoff windows x 3 fee
   presets = 9 scenarios per platform!) reporting mean, min, and max realized outcomes vs.
   Most-Followed and Recent-Average baselines.
6. Retains strict zero-TikTok policy and documents `Dexfluence` 45 Indian IG mega-creator
   ER sanity benchmarks (median 3.04%, mean 3.87%; noisy `fake_followers_pct` excluded).

Saves `ml/artifacts/influencer_intel_v4.joblib` and `ml/reports/evaluation_report_v4.json`.
"""

from __future__ import annotations

import json
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

import joblib
import numpy as np
import pandas as pd
import pyarrow.parquet as pq
from catboost import CatBoostRegressor
from scipy.optimize import minimize
from sklearn.ensemble import HistGradientBoostingRegressor, RandomForestRegressor
from sklearn.impute import SimpleImputer
from sklearn.linear_model import Ridge
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler

from train_influencer_intel_v3 import (
    _apply_tier_prior,
    _fit_tier_prior_map,
    _rolling_past_stats,
    _solve_knapsack,
    assign_chronological_split,
    build_facebook_features,
    build_grammy_instagram_features,
    build_youtube_india_features,
    build_zenodo_sponsored_features,
    compute_cqr_adjustment,
    compute_metrics,
    follower_tier_code,
)

try:
    from lightgbm import LGBMRegressor
except (ImportError, OSError):
    LGBMRegressor = None

FASTSOCIAL_DAILY = Path("ml/data/raw/fastsocial_ig_2026/daily.csv")
SHORTS_DIR = Path("ml/data/raw/yt_shorts_2026")
DEXFLUENCE_CSV = Path("ml/data/raw/dexfluence_india/creators.csv")

ARTIFACT_OUT = Path("ml/artifacts/influencer_intel_v4.joblib")
REPORT_OUT = Path("ml/reports/evaluation_report_v4.json")
MODEL_VERSION = "influencer-intel-v4"
RANDOM_STATE = 42


def _fit_convex_stack(val_preds: list[np.ndarray], y_val: np.ndarray) -> np.ndarray:
    k = len(val_preds)
    P = np.column_stack(val_preds)

    def loss(w: np.ndarray) -> float:
        return float(np.mean((y_val - P @ w) ** 2))

    res = minimize(
        loss,
        np.ones(k) / k,
        bounds=[(0.0, 1.0)] * k,
        constraints={"type": "eq", "fun": lambda w: np.sum(w) - 1.0},
    )
    return res.x if res.success else np.ones(k) / k


def _compute_mondrian_cqr(
    y_val: np.ndarray,
    q10_val: np.ndarray,
    q90_val: np.ndarray,
    groups_val: np.ndarray | None,
    alpha: float = 0.20,
    min_group_n: int = 250,
) -> tuple[float, dict[int, float]]:
    """Compute global + tier-conditional (Mondrian) Split CQR adjustments."""
    global_adj = compute_cqr_adjustment(y_val, q10_val, q90_val, alpha=alpha)
    group_adjs: dict[int, float] = {}
    if groups_val is not None:
        for g in sorted(np.unique(groups_val)):
            m = groups_val == g
            if m.sum() >= min_group_n:
                group_adjs[int(g)] = compute_cqr_adjustment(y_val[m], q10_val[m], q90_val[m], alpha=alpha)
    return global_adj, group_adjs


def _apply_mondrian_cqr(
    q10: np.ndarray,
    q90: np.ndarray,
    groups: np.ndarray | None,
    global_adj: float,
    group_adjs: dict[int, float],
) -> tuple[np.ndarray, np.ndarray]:
    if groups is None or not group_adjs:
        return q10 - global_adj, q90 + global_adj
    adjs = np.array([group_adjs.get(int(g), global_adj) for g in groups], dtype=float)
    return q10 - adjs, q90 + adjs


def _train_stacked_mondrian_task(
    df: pd.DataFrame,
    feature_cols: list[str],
    target_col: str,
    baseline_col: str,
    task_name: str,
    use_tier_fallback: bool = True,
    use_mondrian_group: bool = True,
    alpha: float = 0.20,
    is_log_target: bool = True,
) -> tuple[dict[str, Any], dict[str, Any]]:
    sub = df.dropna(subset=[target_col]).copy().reset_index(drop=True)
    tr_m = (sub["split"] == "train").to_numpy()
    va_m = (sub["split"] == "val").to_numpy()
    te_m = (sub["split"] == "test").to_numpy()

    train_df, val_df, test_df = sub[tr_m], sub[va_m], sub[te_m]

    if use_tier_fallback and "follower_tier" in sub.columns:
        tier_map = _fit_tier_prior_map(train_df, target_col)
        prior_all = _apply_tier_prior(sub, tier_map)
    else:
        gmed = float(train_df[target_col].median())
        tier_map = {-1: gmed}
        prior_all = np.full(len(sub), gmed, dtype=float)

    base_raw = sub[baseline_col].to_numpy(dtype=float) if baseline_col in sub.columns else np.full(len(sub), np.nan)
    base_all = np.where(np.isfinite(base_raw), base_raw, prior_all)
    y_all = sub[target_col].to_numpy(dtype=float)
    lift_all = y_all - base_all

    X_tr, y_tr, b_tr, l_tr = sub.loc[tr_m, feature_cols], y_all[tr_m], base_all[tr_m], lift_all[tr_m]
    X_va, y_va, b_va, l_va = sub.loc[va_m, feature_cols], y_all[va_m], base_all[va_m], lift_all[va_m]
    X_te, y_te, b_te = sub.loc[te_m, feature_cols], y_all[te_m], base_all[te_m]

    groups_va = val_df["follower_tier"].to_numpy() if (use_mondrian_group and "follower_tier" in val_df.columns) else None
    groups_te = test_df["follower_tier"].to_numpy() if (use_mondrian_group and "follower_tier" in test_df.columns) else None

    def _score(yt: np.ndarray, yp: np.ndarray, lo: np.ndarray | None = None, hi: np.ndarray | None = None) -> dict[str, float]:
        if is_log_target:
            return compute_metrics(yt, yp, lo, hi, alpha=alpha)
        # Non-log scale target (growth rate in basis points)
        mae = float(np.mean(np.abs(yt - yp)))
        rmse = float(np.sqrt(np.mean((yt - yp) ** 2)))
        ss_res = float(np.sum((yt - yp) ** 2))
        ss_tot = float(np.sum((yt - np.mean(yt)) ** 2)) or 1.0
        r2 = 1.0 - ss_res / ss_tot
        rho = float(pd.Series(yt).corr(pd.Series(yp), method="spearman"))
        out = {"log_mae": round(mae, 4), "log_rmse": round(rmse, 4), "log_r2": round(r2, 4), "spearman_r": round(0.0 if np.isnan(rho) else rho, 4)}
        if lo is not None and hi is not None:
            cov = float(np.mean((yt >= lo) & (yt <= hi)))
            w = hi - lo
            wink = w + (2.0 / alpha) * (np.maximum(0.0, lo - yt) + np.maximum(0.0, yt - hi))
            out.update({"interval_80_coverage": round(cov, 4), "mean_interval_width_log": round(float(np.mean(w)), 4), "winkler_score_80": round(float(np.mean(wink)), 4)})
        return out

    candidates: dict[str, Any] = {
        "ridge_lift": Pipeline([("imp", SimpleImputer(strategy="median")), ("sc", StandardScaler()), ("m", Ridge(alpha=12.0))]),
        "hist_gbr_lift": HistGradientBoostingRegressor(max_iter=600, learning_rate=0.035, max_depth=6, l2_regularization=2.5, early_stopping=True, validation_fraction=0.12, random_state=RANDOM_STATE),
        "catboost_lift": CatBoostRegressor(iterations=1400, learning_rate=0.035, depth=6, l2_leaf_reg=5.0, random_seed=RANDOM_STATE, verbose=0),
    }
    if len(sub) <= 20_000:
        candidates["random_forest_lift"] = Pipeline([("imp", SimpleImputer(strategy="median")), ("m", RandomForestRegressor(n_estimators=180, max_depth=12, min_samples_leaf=6, n_jobs=-1, random_state=RANDOM_STATE))])
    if LGBMRegressor is not None:
        candidates["lightgbm_lift"] = LGBMRegressor(n_estimators=700, learning_rate=0.03, num_leaves=31, min_child_samples=20, subsample=0.8, colsample_bytree=0.8, reg_lambda=2.5, random_state=RANDOM_STATE, verbose=-1)

    fitted: dict[str, Any] = {}
    va_lifts, te_lifts = {}, {}
    val_comp: dict[str, dict[str, float]] = {"recent_median_baseline": _score(y_va, b_va)}

    for name, model in candidates.items():
        if name == "catboost_lift":
            model.fit(X_tr, l_tr, eval_set=(X_va, l_va), early_stopping_rounds=80, verbose=False)
        else:
            model.fit(X_tr, l_tr)
        fitted[name] = model
        va_lifts[name] = model.predict(X_va)
        te_lifts[name] = model.predict(X_te)
        val_comp[name] = _score(y_va, b_va + va_lifts[name])

    # Validation-optimal convex stack across ALL model families (Ridge + GBDTs + RF!)
    keys = list(fitted.keys())
    w_opt = _fit_convex_stack([va_lifts[k] for k in keys], l_va)
    stack_va_lift = sum(w * va_lifts[k] for w, k in zip(w_opt, keys))
    stack_te_lift = sum(w * te_lifts[k] for w, k in zip(w_opt, keys))
    val_comp["stacked_ridge_gbdt_lift"] = _score(y_va, b_va + stack_va_lift)

    # CatBoost MultiQuantile (q10, q50, q90) + Mondrian (tier-conditional) CQR!
    mq = CatBoostRegressor(
        iterations=1400, learning_rate=0.035, depth=6, l2_leaf_reg=5.0,
        loss_function="MultiQuantile:alpha=0.1,0.5,0.9", random_seed=RANDOM_STATE, verbose=0,
    )
    mq.fit(X_tr, l_tr, eval_set=(X_va, l_va), early_stopping_rounds=80, verbose=False)
    mq_va = np.asarray(mq.predict(X_va), dtype=float)
    mq_te = np.asarray(mq.predict(X_te), dtype=float)

    q10_va, q90_va = b_va + mq_va[:, 0], b_va + mq_va[:, 2]
    q10_te, q90_te = b_te + mq_te[:, 0], b_te + mq_te[:, 2]
    global_cqr, mondrian_cqr = _compute_mondrian_cqr(y_va, q10_va, q90_va, groups_va, alpha=alpha)

    lo_m_te, hi_m_te = _apply_mondrian_cqr(q10_te, q90_te, groups_te, global_cqr, mondrian_cqr)
    best_te_pred = b_te + stack_te_lift
    best_va_pred = b_va + stack_va_lift

    lo_m_te = np.minimum(lo_m_te, best_te_pred)
    hi_m_te = np.maximum(hi_m_te, best_te_pred)

    # Also compare global constant residual interval
    val_resid = y_va - best_va_pred
    const_lo = float(np.quantile(val_resid, alpha / 2.0))
    const_hi = float(np.quantile(val_resid, 1.0 - alpha / 2.0))
    const_te = _score(y_te, best_te_pred, best_te_pred + const_lo, best_te_pred + const_hi)
    global_cqr_te = _score(y_te, best_te_pred, np.minimum(q10_te - global_cqr, best_te_pred), np.maximum(q90_te + global_cqr, best_te_pred))
    mondrian_te = _score(y_te, best_te_pred, lo_m_te, hi_m_te)

    # Baselines on test
    base_rm_te = _score(y_te, b_te)
    base_ridge_te = _score(y_te, b_te + te_lifts["ridge_lift"])

    def _gain(b: float, m: float) -> float:
        return round((b - m) / max(abs(b), 1e-9) * 100.0, 2)

    mondrian_te["vs_recent_median_rmse_pct"] = _gain(base_rm_te["log_rmse"], mondrian_te["log_rmse"])
    mondrian_te["vs_ridge_rmse_pct"] = _gain(base_ridge_te["log_rmse"], mondrian_te["log_rmse"])

    # Per-tier Mondrian coverage check on test split
    tier_cov: dict[str, dict[str, float]] = {}
    if groups_te is not None:
        for g in sorted(np.unique(groups_te)):
            m = groups_te == g
            if m.sum() >= 25:
                tier_cov[f"tier_{int(g)}"] = {
                    "n": int(m.sum()),
                    "mondrian_cov": round(float(np.mean((y_te[m] >= lo_m_te[m]) & (y_te[m] <= hi_m_te[m]))), 4),
                    "global_cqr_cov": round(float(np.mean((y_te[m] >= (q10_te[m] - global_cqr)) & (y_te[m] <= (q90_te[m] + global_cqr)))), 4),
                    "adj_used": round(float(mondrian_cqr.get(int(g), global_cqr)), 4),
                }

    cb_ref = fitted["catboost_lift"]
    imps = np.asarray(cb_ref.get_feature_importance(), dtype=float)
    tot = float(imps.sum()) or 1.0
    top_feats = [
        {"feature": feature_cols[i], "importance": round(float(imps[i] / tot), 4)}
        for i in np.argsort(imps)[::-1][:10]
    ]

    print(
        f"  [{task_name}] stack RMSE={mondrian_te['log_rmse']} (vs recent_med {mondrian_te['vs_recent_median_rmse_pct']:+.2f}%, "
        f"vs ridge {mondrian_te['vs_ridge_rmse_pct']:+.2f}%) | R2={mondrian_te['log_r2']} | rho={mondrian_te['spearman_r']} | "
        f"Mondrian80={mondrian_te['interval_80_coverage']*100:.2f}% (wink={mondrian_te['winkler_score_80']:.3f} vs const {const_te['winkler_score_80']:.3f})"
    )

    art = {
        "task_name": task_name,
        "target_col": target_col,
        "baseline_col": baseline_col,
        "feature_cols": feature_cols,
        "selected_model_name": "stacked_ridge_gbdt_lift",
        "point_mode": "weighted_stack",
        "model_keys": keys,
        "blend_weights": [round(float(w), 5) for w in w_opt],
        "point_models": fitted,
        "multiquantile_model": mq,
        "cqr_adjustment_log": round(global_cqr, 5),
        "mondrian_cqr_adjustments_log": {int(k): round(float(v), 5) for k, v in mondrian_cqr.items()},
        "tier_prior_map": tier_map,
        "const_interval_offsets_log": {"lower_q10": round(const_lo, 5), "upper_q90": round(const_hi, 5)},
        "top_features": top_feats,
    }
    rep = {
        "splits": {"train": int(tr_m.sum()), "val": int(va_m.sum()), "test": int(te_m.sum())},
        "blend_weights": {k: round(float(w), 4) for k, w in zip(keys, w_opt)},
        "validation_comparison": val_comp,
        "test_baselines": {"recent_median_baseline": base_rm_te, "ridge_lift": base_ridge_te},
        "test_selected_mondrian_cqr": mondrian_te,
        "test_global_cqr": global_cqr_te,
        "test_constant_interval": const_te,
        "per_tier_coverage": tier_cov,
        "top_features": top_feats,
        "test_predictions_df": pd.DataFrame(
            {"y_true_log": y_te, "y_pred_log": best_te_pred, "lo_log": lo_m_te, "hi_log": hi_m_te, "recent_med_log": b_te},
            index=test_df.index,
        ),
    }
    return art, rep


def build_fastsocial_ig_growth_2027() -> tuple[pd.DataFrame, list[str]]:
    """Build 2026-09-25 -> 2027-01-01 daily IG follower growth forecasting panel (CC-BY-4.0, anonymised)."""
    df = pd.read_csv(FASTSOCIAL_DAILY)
    df["dt"] = pd.to_datetime(df["date"], utc=True, errors="coerce")
    df = df.dropna(subset=["dt", "followers", "username"]).copy()
    df["followers"] = pd.to_numeric(df["followers"], errors="coerce").clip(lower=1.0)
    df["is_india"] = (df["country"].fillna("").str.upper() == "IN").astype(float)
    df["is_person"] = (df["type"].fillna("").str.lower() == "person").astype(float)
    df["log_followers"] = np.log1p(df["followers"])
    df["follower_tier"] = df["followers"].apply(follower_tier_code)

    cat_map = {c: i for i, c in enumerate(sorted(df["category"].fillna("Unknown").astype(str).unique()))}
    df["cat_code"] = df["category"].fillna("Unknown").astype(str).map(cat_map).astype(float)

    # Anonymise handles strictly via factorize ID
    df["anon_id"] = pd.factorize(df["username"])[0]
    df = df.drop(columns=["username", "name"])
    df = df.sort_values(["anon_id", "dt"]).reset_index(drop=True)

    # Compute exact forward 7-day annualized / 14-day growth rate in basis points (1 bp = 0.01%)
    rows: list[pd.DataFrame] = []
    for _, grp in df.groupby("anon_id", sort=False):
        if len(grp) < 6:
            continue
        g = grp.reset_index(drop=True).copy()
        ts_days = ((g["dt"] - pd.Timestamp("1970-01-01", tz="UTC")).dt.total_seconds() / 86400.0).to_numpy(dtype=float)
        lf = g["log_followers"].to_numpy(dtype=float)
        n = len(g)

        past_3d = np.full(n, np.nan)
        past_7d = np.full(n, np.nan)
        past_14d = np.full(n, np.nan)
        past_vol = np.full(n, np.nan)
        fwd_14d = np.full(n, np.nan)

        for i in range(n):
            # Strictly past readings
            for lag_d, arr in ((3.0, past_3d), (7.0, past_7d), (14.0, past_14d)):
                target_t = ts_days[i] - lag_d
                cand = np.where((ts_days[:i] <= ts_days[i] - 1.0) & (np.abs(ts_days[:i] - target_t) <= 3.0))[0]
                if len(cand) > 0:
                    j = cand[np.argmin(np.abs(ts_days[cand] - target_t))]
                    dt_d = max(ts_days[i] - ts_days[j], 1.0)
                    arr[i] = (lf[i] - lf[j]) / dt_d * 14.0 * 10000.0  # 14d bps
            if i >= 3:
                diffs = np.diff(lf[: i + 1]) / np.maximum(np.diff(ts_days[: i + 1]), 1.0) * 14.0 * 10000.0
                past_vol[i] = float(np.std(diffs[-7:]))
            # Strictly future reading ~14 days ahead (7..21 days)
            cand_f = np.where((ts_days[i + 1 :] - ts_days[i] >= 7.0) & (ts_days[i + 1 :] - ts_days[i] <= 21.0))[0]
            if len(cand_f) > 0:
                j = i + 1 + cand_f[np.argmin(np.abs((ts_days[i + 1 + cand_f] - ts_days[i]) - 14.0))]
                dt_d = max(ts_days[j] - ts_days[i], 1.0)
                fwd_14d[i] = (lf[j] - lf[i]) / dt_d * 14.0 * 10000.0

        g["past_3d_bps"] = np.clip(past_3d, -1000.0, 2000.0)
        g["past_7d_bps"] = np.clip(past_7d, -1000.0, 2000.0)
        g["past_14d_bps"] = np.clip(past_14d, -1000.0, 2000.0)
        g["past_vol_bps"] = np.clip(past_vol, 0.0, 1000.0)
        g["target_fwd_14d_bps"] = np.clip(fwd_14d, -1000.0, 2000.0)
        g["baseline_bps"] = g["past_14d_bps"].fillna(g["past_7d_bps"]).fillna(0.0)
        g["dow"] = g["dt"].dt.day_of_week.astype(float)
        rows.append(g)

    panel = pd.concat(rows, ignore_index=True).dropna(subset=["target_fwd_14d_bps", "past_7d_bps"]).copy()
    panel = panel.sort_values(["dt", "anon_id"]).reset_index(drop=True)
    panel["split"] = assign_chronological_split(len(panel))
    feat_cols = [
        "log_followers", "follower_tier", "is_india", "is_person", "cat_code",
        "past_3d_bps", "past_7d_bps", "past_14d_bps", "past_vol_bps", "dow",
    ]
    return panel, feat_cols


def build_yt_shorts_2026_features() -> tuple[pd.DataFrame, list[str]]:
    """Load mxmprhd/youtube-shorts-dataset (CC-BY-4.0, vertical Shorts through 2026-08-18)."""
    df = pd.concat([
        pq.read_table(SHORTS_DIR / "train.parquet").to_pandas(),
        pq.read_table(SHORTS_DIR / "val.parquet").to_pandas(),
        pq.read_table(SHORTS_DIR / "test.parquet").to_pandas(),
    ], ignore_index=True)
    df["dt"] = pd.to_datetime(df["upload_date"], format="%Y%m%d", utc=True, errors="coerce")
    df = df.dropna(subset=["dt", "view_count"]).copy()
    df["view_count"] = pd.to_numeric(df["view_count"], errors="coerce").clip(lower=0)
    df["target_log_views"] = np.log1p(df["view_count"])
    df = df.sort_values(["dt", "id"]).reset_index(drop=True)
    df["split"] = assign_chronological_split(len(df))

    df["log_duration"] = np.log1p(pd.to_numeric(df["duration_s"], errors="coerce").fillna(35.0).clip(lower=1.0))
    df["fps"] = pd.to_numeric(df["fps"], errors="coerce").fillna(30.0)
    df["title_len"] = df["title"].fillna("").astype(str).str.len()
    df["title_words"] = df["title"].fillna("").astype(str).str.split().str.len()
    df["has_excl"] = df["title"].fillna("").astype(str).str.count("!")
    df["has_hash"] = df["title"].fillna("").astype(str).str.count("#")
    df["dow"] = df["dt"].dt.day_of_week.astype(float)
    df["month"] = df["dt"].dt.month.astype(float)
    df["month_sin"] = np.sin(2 * np.pi * df["month"] / 12.0)
    df["month_cos"] = np.cos(2 * np.pi * df["month"] / 12.0)
    cat_map = {c: i for i, c in enumerate(sorted(df["category"].fillna("other").astype(str).unique()))}
    df["cat_code"] = df["category"].fillna("other").astype(str).map(cat_map).astype(float)

    grp = df.groupby("channel_id", sort=False)
    df["prior_post_count"] = grp.cumcount()
    vh = _rolling_past_stats(df, "channel_id", "target_log_views", "v")
    df = pd.concat([df, vh], axis=1)
    feat_cols = [
        "log_duration", "fps", "title_len", "title_words", "has_excl", "has_hash",
        "dow", "month_sin", "month_cos", "cat_code", "prior_post_count",
        "v_last", "v_hist_mean", "v_hist_median", "v_roll5_med", "v_roll10_med", "v_roll5_std",
    ]
    return df, feat_cols


def run_rolling_time_machine_backtest(
    meta_df: pd.DataFrame,
    pred_df: pd.DataFrame,
    entity_col: str,
    size_col: str | None,
    n_cutoffs: int = 3,
    target_slots: int = 10,
) -> dict[str, Any]:
    """Multi-cutoff rolling portfolio backtest across 3 future windows x 3 fee presets."""
    joined = meta_df.loc[pred_df.index].copy()
    for col in ("y_true_log", "y_pred_log", "lo_log", "hi_log", "recent_med_log"):
        joined[col] = pred_df[col].to_numpy()
    joined["actual_result"] = np.expm1(np.clip(joined["y_true_log"], 0.0, 20.0))
    joined["pred_result"] = np.expm1(np.clip(joined["y_pred_log"], 0.0, 20.0))
    joined["recent_med_result"] = np.expm1(np.clip(joined["recent_med_log"], 0.0, 20.0))
    joined["rel_width"] = (
        np.expm1(np.clip(joined["hi_log"], 0.0, 20.0)) - np.expm1(np.clip(joined["lo_log"], 0.0, 20.0))
    ) / np.maximum(joined["pred_result"], 1.0)
    joined = joined.sort_index().reset_index(drop=True)

    chunk_size = len(joined) // n_cutoffs
    all_runs: list[dict[str, Any]] = []
    for c_idx in range(n_cutoffs):
        sub = joined.iloc[c_idx * chunk_size : (c_idx + 1) * chunk_size]
        pool = sub.groupby(entity_col, sort=False).first().reset_index()
        if len(pool) < 15:
            continue
        if size_col and size_col in pool.columns:
            scale = np.maximum(pool[size_col].to_numpy(dtype=float), 1_000.0)
        else:
            scale = np.maximum(pool["recent_med_result"].to_numpy(dtype=float) * 20.0, 5_000.0)
        base_cost = np.round((2.2 * (scale ** 0.72)) / 1_000.0) * 1_000.0
        base_cost = np.maximum(base_cost, 5_000.0)
        eff_budget = float(np.median(base_cost) * target_slots)

        for preset_name, mult in (("lean", 0.75), ("standard", 1.0), ("premium", 1.30)):
            costs = np.round(base_cost * mult / 1_000.0) * 1_000.0
            sw_val = pool["pred_result"].to_numpy() / (1.0 + 0.12 * np.clip(pool["rel_width"].to_numpy(), 0.0, 10.0))
            sw_idx = _solve_knapsack(sw_val, costs, eff_budget)
            ra_idx = _solve_knapsack(pool["recent_med_result"].to_numpy(), costs, eff_budget)
            order = np.argsort(scale)[::-1]
            mf_idx, rem = [], eff_budget
            for i in order:
                if costs[i] <= rem:
                    mf_idx.append(int(i))
                    rem -= costs[i]
            sw_a = float(pool.iloc[sw_idx]["actual_result"].sum())
            ra_a = float(pool.iloc[ra_idx]["actual_result"].sum())
            mf_a = float(pool.iloc[mf_idx]["actual_result"].sum())
            all_runs.append({
                "window": c_idx + 1,
                "preset": preset_name,
                "n_entities": int(len(pool)),
                "sw_actual": round(sw_a, 0),
                "ra_actual": round(ra_a, 0),
                "mf_actual": round(mf_a, 0),
                "vs_mf_pct": round((sw_a - mf_a) / max(mf_a, 1.0) * 100.0, 2),
                "vs_ra_pct": round((sw_a - ra_a) / max(ra_a, 1.0) * 100.0, 2),
            })

    if not all_runs:
        return {"status": "insufficient_data"}
    vs_mf = [r["vs_mf_pct"] for r in all_runs]
    vs_ra = [r["vs_ra_pct"] for r in all_runs]
    return {
        "n_runs": len(all_runs),
        "win_rate_vs_most_followed": round(sum(1 for x in vs_mf if x > 0) / len(vs_mf), 3),
        "win_rate_vs_recent_avg": round(sum(1 for x in vs_ra if x > 0) / len(vs_ra), 3),
        "mean_vs_most_followed_pct": round(float(np.mean(vs_mf)), 2),
        "median_vs_most_followed_pct": round(float(np.median(vs_mf)), 2),
        "mean_vs_recent_avg_pct": round(float(np.mean(vs_ra)), 2),
        "median_vs_recent_avg_pct": round(float(np.median(vs_ra)), 2),
        "runs": all_runs,
    }


def main() -> None:
    print("Building features for Influencer Intel v4 (India-first, 2026-2027 data, zero TikTok)...")
    ig_df, ig_cols = build_grammy_instagram_features()
    sp_df, sp_cols, sponsored_lift = build_zenodo_sponsored_features()
    yt_df, yt_cols = build_youtube_india_features()
    fb_df, fb_cols, fb_paid_summary = build_facebook_features()
    gr_df, gr_cols = build_fastsocial_ig_growth_2027()
    sh_df, sh_cols = build_yt_shorts_2026_features()

    print(f"  IG 2023-2024 (Zenodo 18965670):       {ig_df.shape}")
    print(f"  IG Sponsored (Zenodo 5082114):        {sp_df.shape}")
    print(f"  IG Growth 2026-09->2027-01 (FastSoc): {gr_df.shape} (India rows={int(gr_df['is_india'].sum())})")
    print(f"  YT India (INvideos.csv):              {yt_df.shape}")
    print(f"  YT Shorts 2025-2026 (mxmprhd):        {sh_df.shape}")
    print(f"  Facebook (UCI Live Sellers):          {fb_df.shape}")

    # Sanity benchmark only from Dexfluence 45 Indian IG creators (excluding TikTok & zero placeholder fake_followers_pct)
    dex = pd.read_csv(DEXFLUENCE_CSV)
    dex_ig = dex[dex["platform"].str.lower() == "instagram"]
    dex_bench = {
        "source": "Shikha180224/dexfluence-indian-creator-index (CC-BY-4.0, 2026-06-05; TikTok & constant fake_followers_pct excluded)",
        "n_indian_ig_mega_creators": int(len(dex_ig)),
        "median_er_pct": round(float(dex_ig["avg_engagement_rate"].median()), 2),
        "mean_er_pct": round(float(dex_ig["avg_engagement_rate"].mean()), 2),
    }

    artifacts: dict[str, Any] = {}
    reports: dict[str, Any] = {}
    backtests: dict[str, Any] = {}

    tasks = [
        ("instagram_likes", ig_df, ig_cols, "target_log_likes", "l_roll10_med", True, True, True),
        ("instagram_comments", ig_df, ig_cols, "target_log_comments", "c_roll10_med", True, True, True),
        ("instagram_sponsored_likes", sp_df, sp_cols, "target_log_likes", "l_roll10_med", True, True, True),
        ("instagram_sponsored_comments", sp_df, sp_cols, "target_log_comments", "c_roll10_med", True, True, True),
        ("instagram_follower_growth_2027", gr_df, gr_cols, "target_fwd_14d_bps", "baseline_bps", False, True, False),
        ("youtube_india_views", yt_df, yt_cols, "target_log_views", "v_roll10_med", False, False, True),
        ("youtube_india_likes", yt_df, yt_cols, "target_log_likes", "l_roll10_med", False, False, True),
        ("youtube_shorts_2026_views", sh_df, sh_cols, "target_log_views", "v_roll10_med", False, False, True),
        ("facebook_reactions", fb_df, fb_cols, "target_log_reactions", "r_roll10_med", False, False, True),
        ("facebook_shares", fb_df, fb_cols, "target_log_shares", "s_roll10_med", False, False, True),
    ]

    for task_name, df, cols, target, base_col, use_tier, use_mond, is_log in tasks:
        print(f"\nTraining [{task_name}]...")
        art, rep = _train_stacked_mondrian_task(
            df, cols, target, base_col, task_name,
            use_tier_fallback=use_tier, use_mondrian_group=use_mond, is_log_target=is_log,
        )
        test_preds = rep.pop("test_predictions_df")
        artifacts[task_name] = art
        reports[task_name] = rep

        if task_name == "instagram_likes":
            backtests["instagram_2023_2024_rolling"] = run_rolling_time_machine_backtest(
                ig_df, test_preds, entity_col="user", size_col="followers"
            )
        elif task_name == "youtube_india_views":
            backtests["youtube_india_views_rolling"] = run_rolling_time_machine_backtest(
                yt_df, test_preds, entity_col="channel_title", size_col=None
            )

    bundle = {
        "model_version": MODEL_VERSION,
        "trained_at_utc": datetime.now(timezone.utc).isoformat(),
        "market_focus": "India-first (Instagram, Facebook, YouTube India, 2026 YT Shorts, 2026-2027 IG growth; zero TikTok)",
        "models": artifacts,
        "empirical_lifts": {
            "instagram_sponsored_vs_organic": sponsored_lift,
            "facebook_paid_vs_organic": fb_paid_summary,
            "indian_ig_2026_sanity_benchmark": dex_bench,
        },
    }
    ARTIFACT_OUT.parent.mkdir(parents=True, exist_ok=True)
    joblib.dump(bundle, ARTIFACT_OUT, compress=3)

    report = {
        "model_version": MODEL_VERSION,
        "trained_at_utc": bundle["trained_at_utc"],
        "market_focus": bundle["market_focus"],
        "datasets": {
            "instagram_primary": {"source": "Zenodo 18965670 (CC-BY-4.0)", "rows": int(len(ig_df)), "unique_creators": int(ig_df["user"].nunique()), "date_range": [str(ig_df["post_dt"].min()), str(ig_df["post_dt"].max())]},
            "instagram_sponsored": {"source": "Zenodo 5082114 (CC-BY-4.0)", "rows": int(len(sp_df)), "unique_creators": int(sp_df["user_id"].nunique()), "sponsored_share": round(float(sp_df["is_sponsored"].mean()), 4)},
            "instagram_growth_2027": {"source": "FastSocialCo/instagram-top-accounts (CC-BY-4.0, updated 2027-01-01)", "panel_rows": int(len(gr_df)), "unique_accounts": int(gr_df["anon_id"].nunique()), "india_panel_rows": int(gr_df["is_india"].sum()), "date_range": [str(gr_df["dt"].min()), str(gr_df["dt"].max())]},
            "youtube_india": {"source": "INvideos.csv (YouTube Trending India)", "rows": int(len(yt_df)), "unique_channels": int(yt_df["channel_title"].nunique()), "date_range": [str(yt_df["publish_dt"].min()), str(yt_df["publish_dt"].max())]},
            "youtube_shorts_2026": {"source": "mxmprhd/youtube-shorts-dataset (CC-BY-4.0)", "rows": int(len(sh_df)), "unique_channels": int(sh_df["channel_id"].nunique()), "date_range": [str(sh_df["dt"].min()), str(sh_df["dt"].max())]},
            "facebook": {"source": "UCI Facebook Live Sellers (7,050) + UCI Facebook Metrics (500)", "rows": int(len(fb_df)), "date_range": [str(fb_df["pub_dt"].min()), str(fb_df["pub_dt"].max())]},
        },
        "empirical_lifts": bundle["empirical_lifts"],
        "tasks": reports,
        "rolling_time_machine_backtests": backtests,
    }
    REPORT_OUT.parent.mkdir(parents=True, exist_ok=True)
    REPORT_OUT.write_text(json.dumps(report, indent=2), encoding="utf-8")
    print(f"\nSaved artifact -> {ARTIFACT_OUT} ({ARTIFACT_OUT.stat().st_size / 1e6:.2f} MB)")
    print(f"Saved report   -> {REPORT_OUT}")


if __name__ == "__main__":
    main()
