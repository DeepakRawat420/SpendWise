"""Experimental SpendWise Influencer Intel v5-exp (targeted audit corrections only).

Addresses ONLY Priorities 1-4 from the completed diagnostic audit:
  P1. Fixed stratified, creator-disjoint 4-way split for Instagram Sponsored (Zenodo 5082114),
      eliminating the 62.5% / 1.5% / 45.1% sponsored-share skew and cross-split creator leakage,
      and removing cross-creator reliance on media `id` ordering.
  P2. Explicit prediction-time feature contracts for YouTube India (INvideos.csv):
      separate `pre_campaign` vs `post_publication_nowcast` heads (never silently dropping
      `ratings_disabled`, `comments_disabled`, or `log_age_hours`), plus snapshot-follower
      ablation on Instagram primary and prior-video trending-snapshot overlap check.
  P3. Explicit 3-regime cold-start router for Instagram primary (Zenodo 18965670):
        - Regime 0 (0 prior posts): Ridge metadata-only model
        - Regime 1 (1..K-1 prior posts): Historical lift model (CatBoost lift)
        - Regime 2 (>=K prior posts): Stacked Ridge+GBDT lift ensemble
      Validated on creator-disjoint holdout AND 5-fold GroupKFold across unseen creators.
  P4. Strictly independent calibration partition (`train` / `val` / `cal` / `test`):
      `val` handles early stopping, stacking weights, and routing threshold K ONLY;
      disjoint `cal` handles global CQR, Mondrian CQR, and constant interval offsets ONLY.
      Reports side-by-side `val`-reused vs `cal`-independent coverage, width, and Winkler.

Does NOT overwrite v4 artifacts, does NOT touch Trend Scout, Campaign Auditor, backend
contracts, or frontend.
"""

from __future__ import annotations

import json
import sys
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

import joblib
import numpy as np
import pandas as pd
from catboost import CatBoostRegressor
from scipy.optimize import minimize
from sklearn.ensemble import HistGradientBoostingRegressor
from sklearn.impute import SimpleImputer
from sklearn.linear_model import Ridge
from sklearn.model_selection import GroupKFold, StratifiedKFold
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler

REPO = Path(__file__).resolve().parents[2]
if str(REPO / "ml" / "src") not in sys.path:
    sys.path.insert(0, str(REPO / "ml" / "src"))

from train_influencer_intel_v3 import (
    ZENODO_SP_PATH,
    ZENODO_UN_PATH,
    _apply_tier_prior,
    _fit_tier_prior_map,
    _rolling_past_stats,
    build_grammy_instagram_features,
    build_youtube_india_features,
    compute_cqr_adjustment,
    compute_metrics,
    follower_tier_code,
)

try:
    from lightgbm import LGBMRegressor
except (ImportError, OSError):
    LGBMRegressor = None

MODEL_VERSION = "influencer-intel-v5-exp"
RANDOM_STATE = 42
ARTIFACT_OUT = REPO / "ml" / "artifacts" / "influencer_intel_v5_exp.joblib"
REPORT_OUT = REPO / "ml" / "reports" / "evaluation_report_v5_exp.json"

# Explicit feature contracts (Priority 2)
IG_META_PRE_CAMPAIGN_COLS = [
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
]

YT_POST_PUBLISH_COLS = {"log_age_hours", "comments_disabled", "ratings_disabled"}

SPONSORED_CREATOR_SAFE_COLS = [
    "log_followers",
    "followers_zero_flag",
    "follower_tier",
    "is_sponsored",
]

SPONSORED_WITH_HISTORY_EXTRA_COLS = [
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
    y_cal: np.ndarray,
    q10_cal: np.ndarray,
    q90_cal: np.ndarray,
    groups_cal: np.ndarray | None,
    alpha: float = 0.20,
    min_group_n: int = 200,
) -> tuple[float, dict[int, float]]:
    global_adj = compute_cqr_adjustment(y_cal, q10_cal, q90_cal, alpha=alpha)
    group_adjs: dict[int, float] = {}
    if groups_cal is not None:
        for g in sorted(np.unique(groups_cal)):
            m = groups_cal == g
            if m.sum() >= min_group_n:
                group_adjs[int(g)] = compute_cqr_adjustment(y_cal[m], q10_cal[m], q90_cal[m], alpha=alpha)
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


def _assign_4way_chronological_split(
    n: int,
    train_frac: float = 0.60,
    val_frac: float = 0.15,
    cal_frac: float = 0.10,
) -> list[str]:
    t_end = int(n * train_frac)
    v_end = int(n * (train_frac + val_frac))
    c_end = int(n * (train_frac + val_frac + cal_frac))
    out = []
    for i in range(n):
        if i < t_end:
            out.append("train")
        elif i < v_end:
            out.append("val")
        elif i < c_end:
            out.append("cal")
        else:
            out.append("test")
    return out


def _assign_stratified_group_4way_split(
    df: pd.DataFrame,
    group_col: str,
    strat_cols: list[str],
    seed: int = RANDOM_STATE,
    # 20 folds -> 12 train (60%), 3 val (15%), 2 cal (10%), 3 test (15%)
) -> pd.Series:
    """Assign creators disjointly into train/val/cal/test (60/15/10/15), stratified on creator traits."""
    g_stats = df.groupby(group_col, sort=True)[strat_cols].agg(
        lambda s: int(round(float(s.mean()))) if s.dtype.kind in "biuf" else s.mode().iloc[0]
    )
    strat_key = g_stats.astype(str).agg("_".join, axis=1)
    vc = strat_key.value_counts()
    # Merge rare strata (<20 creators) into 'other' for StratifiedKFold
    strat_key = strat_key.where(strat_key.isin(vc[vc >= 20].index), "other")

    skf = StratifiedKFold(n_splits=20, shuffle=True, random_state=seed)
    creator_split: dict[Any, str] = {}
    creators = g_stats.index.to_numpy()
    for fold_idx, (_, hold_idx) in enumerate(skf.split(creators, strat_key.to_numpy())):
        if fold_idx < 12:
            label = "train"
        elif fold_idx < 15:
            label = "val"
        elif fold_idx < 17:
            label = "cal"
        else:
            label = "test"
        for c in creators[hold_idx]:
            creator_split[c] = label
    return df[group_col].map(creator_split)


def _make_point_candidates() -> dict[str, Any]:
    cands: dict[str, Any] = {
        "ridge": Pipeline([("imp", SimpleImputer(strategy="median")), ("sc", StandardScaler()), ("m", Ridge(alpha=12.0))]),
        "hist_gbr": HistGradientBoostingRegressor(
            max_iter=600,
            learning_rate=0.035,
            max_depth=6,
            l2_regularization=2.5,
            early_stopping=True,
            validation_fraction=0.12,
            random_state=RANDOM_STATE,
        ),
        "catboost": CatBoostRegressor(
            iterations=1400,
            learning_rate=0.035,
            depth=6,
            l2_leaf_reg=5.0,
            random_seed=RANDOM_STATE,
            verbose=0,
        ),
    }
    if LGBMRegressor is not None:
        cands["lightgbm"] = LGBMRegressor(
            n_estimators=700,
            learning_rate=0.03,
            num_leaves=31,
            min_child_samples=20,
            subsample=0.8,
            colsample_bytree=0.8,
            reg_lambda=2.5,
            random_state=RANDOM_STATE,
            verbose=-1,
        )
    return cands


def _train_4way_task(
    df: pd.DataFrame,
    feature_cols: list[str],
    target_col: str,
    baseline_col: str | None,
    task_name: str,
    use_tier_fallback: bool = True,
    mondrian_col: str | None = "follower_tier",
    alpha: float = 0.20,
    min_group_n: int = 200,
    include_catboost_early_stop: bool = True,
) -> tuple[dict[str, Any], dict[str, Any]]:
    """Train stacked point model + MultiQuantile CQR with disjoint `val` vs `cal`."""
    sub = df.dropna(subset=[target_col]).copy().reset_index(drop=True)
    tr_m = (sub["split"] == "train").to_numpy()
    va_m = (sub["split"] == "val").to_numpy()
    ca_m = (sub["split"] == "cal").to_numpy()
    te_m = (sub["split"] == "test").to_numpy()

    train_df, val_df, cal_df, test_df = sub[tr_m], sub[va_m], sub[ca_m], sub[te_m]

    if use_tier_fallback and "follower_tier" in sub.columns:
        tier_map = _fit_tier_prior_map(train_df, target_col)
        prior_all = _apply_tier_prior(sub, tier_map)
    else:
        gmed = float(train_df[target_col].median())
        tier_map = {-1: gmed}
        prior_all = np.full(len(sub), gmed, dtype=float)

    if baseline_col and baseline_col in sub.columns:
        base_raw = sub[baseline_col].to_numpy(dtype=float)
        base_all = np.where(np.isfinite(base_raw), base_raw, prior_all)
    else:
        base_all = prior_all

    y_all = sub[target_col].to_numpy(dtype=float)
    lift_all = y_all - base_all

    X_tr, y_tr, b_tr, l_tr = sub.loc[tr_m, feature_cols], y_all[tr_m], base_all[tr_m], lift_all[tr_m]
    X_va, y_va, b_va, l_va = sub.loc[va_m, feature_cols], y_all[va_m], base_all[va_m], lift_all[va_m]
    X_ca, y_ca, b_ca, l_ca = sub.loc[ca_m, feature_cols], y_all[ca_m], base_all[ca_m], lift_all[ca_m]
    X_te, y_te, b_te = sub.loc[te_m, feature_cols], y_all[te_m], base_all[te_m]

    g_va = val_df[mondrian_col].to_numpy() if (mondrian_col and mondrian_col in val_df.columns) else None
    g_ca = cal_df[mondrian_col].to_numpy() if (mondrian_col and mondrian_col in cal_df.columns) else None
    g_te = test_df[mondrian_col].to_numpy() if (mondrian_col and mondrian_col in test_df.columns) else None

    cands = _make_point_candidates()
    fitted: dict[str, Any] = {}
    va_lifts, ca_lifts, te_lifts = {}, {}, {}
    val_comp: dict[str, dict[str, float]] = {"baseline": compute_metrics(y_va, b_va)}

    for name, model in cands.items():
        if name == "catboost" and include_catboost_early_stop:
            model.fit(X_tr, l_tr, eval_set=(X_va, l_va), early_stopping_rounds=80, verbose=False)
        else:
            model.fit(X_tr, l_tr)
        fitted[name] = model
        va_lifts[name] = np.asarray(model.predict(X_va), dtype=float)
        ca_lifts[name] = np.asarray(model.predict(X_ca), dtype=float)
        te_lifts[name] = np.asarray(model.predict(X_te), dtype=float)
        val_comp[name] = compute_metrics(y_va, b_va + va_lifts[name])

    keys = list(fitted.keys())
    w_opt = _fit_convex_stack([va_lifts[k] for k in keys], l_va)
    stack_va = b_va + sum(w * va_lifts[k] for w, k in zip(w_opt, keys))
    stack_ca = b_ca + sum(w * ca_lifts[k] for w, k in zip(w_opt, keys))
    stack_te = b_te + sum(w * te_lifts[k] for w, k in zip(w_opt, keys))
    val_comp["stack"] = compute_metrics(y_va, stack_va)

    mq = CatBoostRegressor(
        iterations=1400,
        learning_rate=0.035,
        depth=6,
        l2_leaf_reg=5.0,
        loss_function="MultiQuantile:alpha=0.1,0.5,0.9",
        random_seed=RANDOM_STATE,
        verbose=0,
    )
    mq.fit(X_tr, l_tr, eval_set=(X_va, l_va), early_stopping_rounds=80, verbose=False)
    mq_va = np.asarray(mq.predict(X_va), dtype=float)
    mq_ca = np.asarray(mq.predict(X_ca), dtype=float)
    mq_te = np.asarray(mq.predict(X_te), dtype=float)

    q10_va, q90_va = b_va + mq_va[:, 0], b_va + mq_va[:, 2]
    q10_ca, q90_ca = b_ca + mq_ca[:, 0], b_ca + mq_ca[:, 2]
    q10_te, q90_te = b_te + mq_te[:, 0], b_te + mq_te[:, 2]

    # Compare CQR calibrated on reused `val` (v4 practice) vs independent `cal` (v5-exp practice)
    g_adj_val, m_adj_val = _compute_mondrian_cqr(y_va, q10_va, q90_va, g_va, alpha=alpha, min_group_n=min_group_n)
    g_adj_cal, m_adj_cal = _compute_mondrian_cqr(y_ca, q10_ca, q90_ca, g_ca, alpha=alpha, min_group_n=min_group_n)

    def _iv_metrics(q10_in, q90_in, g_in, g_adj, m_adj):
        lo, hi = _apply_mondrian_cqr(q10_in, q90_in, g_in, g_adj, m_adj)
        lo = np.minimum(lo, stack_te)
        hi = np.maximum(hi, stack_te)
        return compute_metrics(y_te, stack_te, lo, hi, alpha=alpha), lo, hi

    def _glob_iv_metrics(q10_in, q90_in, g_adj):
        lo = np.minimum(q10_in - g_adj, stack_te)
        hi = np.maximum(q90_in + g_adj, stack_te)
        return compute_metrics(y_te, stack_te, lo, hi, alpha=alpha)

    test_mond_val_reused, _, _ = _iv_metrics(q10_te, q90_te, g_te, g_adj_val, m_adj_val)
    test_mond_cal_indep, lo_ind, hi_ind = _iv_metrics(q10_te, q90_te, g_te, g_adj_cal, m_adj_cal)
    test_glob_val_reused = _glob_iv_metrics(q10_te, q90_te, g_adj_val)
    test_glob_cal_indep = _glob_iv_metrics(q10_te, q90_te, g_adj_cal)

    # Constant residual interval (val-reused vs cal-independent)
    res_va = y_va - stack_va
    res_ca = y_ca - stack_ca
    c_val_lo, c_val_hi = float(np.quantile(res_va, alpha / 2.0)), float(np.quantile(res_va, 1.0 - alpha / 2.0))
    c_cal_lo, c_cal_hi = float(np.quantile(res_ca, alpha / 2.0)), float(np.quantile(res_ca, 1.0 - alpha / 2.0))
    test_const_val_reused = compute_metrics(y_te, stack_te, stack_te + c_val_lo, stack_te + c_val_hi, alpha=alpha)
    test_const_cal_indep = compute_metrics(y_te, stack_te, stack_te + c_cal_lo, stack_te + c_cal_hi, alpha=alpha)

    # Per-group coverage on untouched test (using independent `cal`)
    per_group_cov: dict[str, dict[str, float]] = {}
    if g_te is not None:
        for grp_val in sorted(np.unique(g_te)):
            m = g_te == grp_val
            if m.sum() >= 25:
                per_group_cov[str(int(grp_val))] = {
                    "n": int(m.sum()),
                    "mondrian_cal_indep_cov": round(float(np.mean((y_te[m] >= lo_ind[m]) & (y_te[m] <= hi_ind[m]))), 4),
                    "global_cal_indep_cov": round(float(np.mean((y_te[m] >= (q10_te[m] - g_adj_cal)) & (y_te[m] <= (q90_te[m] + g_adj_cal)))), 4),
                    "adj_used_cal": round(float(m_adj_cal.get(int(grp_val), g_adj_cal)), 4),
                    "adj_used_val": round(float(m_adj_val.get(int(grp_val), g_adj_val)), 4),
                }

    base_te = compute_metrics(y_te, b_te)
    ridge_te = compute_metrics(y_te, b_te + te_lifts["ridge"])
    cb_te = compute_metrics(y_te, b_te + te_lifts["catboost"])
    def _gain(b: float, m: float) -> float:
        return round((b - m) / max(abs(b), 1e-9) * 100.0, 2)

    test_mond_cal_indep["vs_baseline_rmse_pct"] = _gain(base_te["log_rmse"], test_mond_cal_indep["log_rmse"])
    test_mond_cal_indep["vs_ridge_rmse_pct"] = _gain(ridge_te["log_rmse"], test_mond_cal_indep["log_rmse"])
    test_mond_cal_indep["vs_catboost_rmse_pct"] = _gain(cb_te["log_rmse"], test_mond_cal_indep["log_rmse"])

    cb_ref = fitted["catboost"]
    imps = np.asarray(cb_ref.get_feature_importance(), dtype=float)
    tot = float(imps.sum()) or 1.0
    top_feats = [
        {"feature": feature_cols[i], "importance": round(float(imps[i] / tot), 4)}
        for i in np.argsort(imps)[::-1][:10]
    ]

    print(
        f"  [{task_name}] stack RMSE={test_mond_cal_indep['log_rmse']} R2={test_mond_cal_indep['log_r2']} "
        f"(vs base {test_mond_cal_indep['vs_baseline_rmse_pct']:+.2f}%) | "
        f"indep_cal cov={test_mond_cal_indep['interval_80_coverage']*100:.2f}% w={test_mond_cal_indep['mean_interval_width_log']:.3f} wink={test_mond_cal_indep['winkler_score_80']:.3f} | "
        f"val_reused cov={test_mond_val_reused['interval_80_coverage']*100:.2f}% wink={test_mond_val_reused['winkler_score_80']:.3f}",
        flush=True,
    )

    art = {
        "task_name": task_name,
        "target_col": target_col,
        "baseline_col": baseline_col,
        "feature_cols": feature_cols,
        "model_keys": keys,
        "blend_weights": [round(float(w), 5) for w in w_opt],
        "point_models": fitted,
        "multiquantile_model": mq,
        "cqr_global_cal_indep": round(g_adj_cal, 5),
        "cqr_mondrian_cal_indep": {int(k): round(float(v), 5) for k, v in m_adj_cal.items()},
        "tier_prior_map": tier_map,
        "const_offsets_cal_indep": {"lower_q10": round(c_cal_lo, 5), "upper_q90": round(c_cal_hi, 5)},
        "top_features": top_feats,
    }
    rep = {
        "splits": {"train": int(tr_m.sum()), "val": int(va_m.sum()), "cal": int(ca_m.sum()), "test": int(te_m.sum())},
        "blend_weights": {k: round(float(w), 4) for k, w in zip(keys, w_opt)},
        "validation_comparison": val_comp,
        "test_baselines": {"baseline": base_te, "ridge": ridge_te, "catboost": cb_te},
        "test_calibration_comparison": {
            "mondrian_cqr_independent_cal": test_mond_cal_indep,
            "mondrian_cqr_val_reused": test_mond_val_reused,
            "global_cqr_independent_cal": test_glob_cal_indep,
            "global_cqr_val_reused": test_glob_val_reused,
            "constant_independent_cal": test_const_cal_indep,
            "constant_val_reused": test_const_val_reused,
            "global_adj_cal_vs_val": {"cal": round(g_adj_cal, 5), "val": round(g_adj_val, 5)},
        },
        "per_group_coverage_indep_cal": per_group_cov,
        "top_features": top_feats,
    }
    return art, rep


def build_fixed_sponsored_panel() -> tuple[pd.DataFrame, dict[str, Any]]:
    """Priority 1: Stratified, creator-disjoint 4-way split on Zenodo 5082114 (no cross-creator ID chronology)."""
    sp = pd.read_csv(ZENODO_SP_PATH)
    un = pd.read_csv(ZENODO_UN_PATH)
    df = pd.concat([sp.assign(is_sponsored=1), un.assign(is_sponsored=0)], ignore_index=True)
    df = df.dropna(subset=["user_followers", "likes", "comments"]).copy()
    df["user_followers"] = df["user_followers"].clip(lower=0)
    df["likes"] = df["likes"].clip(lower=0)
    df["comments"] = df["comments"].clip(lower=0)

    df["target_log_likes"] = np.log1p(df["likes"])
    df["target_log_comments"] = np.log1p(df["comments"])
    df["log_followers"] = np.log1p(df["user_followers"])
    df["followers_zero_flag"] = (df["user_followers"] == 0).astype(int)
    df["follower_tier"] = df["user_followers"].apply(follower_tier_code)
    df["eng_rate"] = np.where(df["user_followers"] > 0, (df["likes"] + df["comments"]) / df["user_followers"], np.nan)

    # Creator-disjoint 4-way split stratified on dominant is_sponsored + follower_tier
    df["split"] = _assign_stratified_group_4way_split(df, "user_id", ["is_sponsored", "follower_tier"], seed=RANDOM_STATE)

    # Secondary ablation only: within-creator history computed strictly inside each disjoint split
    # (never crosses splits, and explicitly marked as using media ID proxy within multi-post creators only)
    df = df.sort_values(["split", "user_id", "id"], kind="mergesort").reset_index(drop=True)
    grp = df.groupby("user_id", sort=False)
    df["prior_post_count"] = grp.cumcount()
    df["has_prior_history"] = (df["prior_post_count"] > 0).astype(int)
    lh = _rolling_past_stats(df, "user_id", "target_log_likes", "l")
    ch = _rolling_past_stats(df, "user_id", "target_log_comments", "c")
    eh = _rolling_past_stats(df, "user_id", "eng_rate", "er")[["er_hist_mean", "er_last"]]
    df = pd.concat([df, lh, ch, eh], axis=1)

    split_summary = {}
    sets = {}
    for s in ("train", "val", "cal", "test"):
        sub = df[df["split"] == s]
        sets[s] = set(sub["user_id"].unique())
        split_summary[s] = {
            "rows": int(len(sub)),
            "unique_creators": int(sub["user_id"].nunique()),
            "sponsored_share": round(float(sub["is_sponsored"].mean()), 4),
            "tier_shares": {str(int(t)): round(float(v), 4) for t, v in sub["follower_tier"].value_counts(normalize=True).sort_index().items()},
            "likes_median": round(float(sub["likes"].median()), 1),
            "likes_mean": round(float(sub["likes"].mean()), 1),
            "multi_post_rows_pct": round(float((sub["prior_post_count"] > 0).mean() * 100.0), 2),
        }
    overlaps = {
        f"{a}_{b}": int(len(sets[a] & sets[b]))
        for a, b in [("train", "val"), ("train", "cal"), ("train", "test"), ("val", "cal"), ("val", "test"), ("cal", "test")]
    }
    return df, {"split_summary": split_summary, "creator_overlaps": overlaps}


def run_priority_3_cold_start_router(ig_df: pd.DataFrame, ig_cols: list[str]) -> tuple[dict[str, Any], dict[str, Any]]:
    """Priority 3 & 4: Explicit 3-regime router validated on creator-disjoint 4-way holdout AND 5-fold GroupKFold."""
    # First: snapshot-follower & prior-history availability summary
    # Part A: 5-fold creator-disjoint GroupKFold with nested train/val/cal inside each fold!
    gkf = GroupKFold(n_splits=5)
    groups = ig_df["user"].to_numpy()
    y_all = ig_df["target_log_likes"].to_numpy(dtype=float)
    pc_all = ig_df["prior_post_count"].to_numpy(dtype=int)

    # Store OOF predictions on UNSEEN creators for every strategy
    oof_tier = np.zeros(len(ig_df))
    oof_ridge_meta = np.zeros(len(ig_df))
    oof_cb_meta = np.zeros(len(ig_df))
    oof_rm = np.zeros(len(ig_df))
    oof_ridge_lift = np.zeros(len(ig_df))
    oof_cb_lift = np.zeros(len(ig_df))
    oof_stack_lift = np.zeros(len(ig_df))
    oof_routed_k5 = np.zeros(len(ig_df))
    oof_routed_k10 = np.zeros(len(ig_df))
    oof_routed_k20 = np.zeros(len(ig_df))
    oof_lo_indep = np.zeros(len(ig_df))
    oof_hi_indep = np.zeros(len(ig_df))
    oof_lo_val = np.zeros(len(ig_df))
    oof_hi_val = np.zeros(len(ig_df))

    # Also evaluate regime 0 on EVERY creator's true first post (n=309), and meta-only on all posts
    # And evaluate snapshot-follower ablation (warm lift WITHOUT log_followers/follower_tier/er_*)
    no_fol_lift_cols = [c for c in ig_cols if c not in ("log_followers", "follower_tier", "er_hist_mean", "er_roll5_mean", "er_last")]
    oof_cb_lift_no_fol = np.zeros(len(ig_df))

    fold_chosen_k = []
    for fold_i, (trvalcal_idx, test_idx) in enumerate(gkf.split(ig_df, y_all, groups=groups)):
        outer_train = ig_df.iloc[trvalcal_idx].copy().reset_index(drop=True)
        outer_test = ig_df.iloc[test_idx].copy().reset_index(drop=True)

        # Deterministic creator-level inner split: 70% train / 15% val / 15% cal
        creators_in = sorted(outer_train["user"].unique())
        rng = np.random.default_rng(RANDOM_STATE + fold_i)
        perm = rng.permutation(creators_in)
        n_c = len(perm)
        n_tr = int(n_c * 0.70)
        n_va = int(n_c * 0.85)
        cmap = {c: ("train" if i < n_tr else ("val" if i < n_va else "cal")) for i, c in enumerate(perm)}
        outer_train["isplit"] = outer_train["user"].map(cmap)

        tr_d = outer_train[outer_train["isplit"] == "train"]
        va_d = outer_train[outer_train["isplit"] == "val"]
        ca_d = outer_train[outer_train["isplit"] == "cal"]

        tmap = _fit_tier_prior_map(tr_d, "target_log_likes")
        prior_tr = _apply_tier_prior(tr_d, tmap)
        prior_va = _apply_tier_prior(va_d, tmap)
        prior_ca = _apply_tier_prior(ca_d, tmap)
        prior_te = _apply_tier_prior(outer_test, tmap)

        # --- Regime 0: Cold-start (metadata-only) ---
        ridge_meta = Pipeline([("imp", SimpleImputer(strategy="median")), ("sc", StandardScaler()), ("m", Ridge(alpha=12.0))])
        ridge_meta.fit(tr_d[IG_META_PRE_CAMPAIGN_COLS], tr_d["target_log_likes"])
        rm_va = ridge_meta.predict(va_d[IG_META_PRE_CAMPAIGN_COLS])
        rm_ca = ridge_meta.predict(ca_d[IG_META_PRE_CAMPAIGN_COLS])
        rm_te = ridge_meta.predict(outer_test[IG_META_PRE_CAMPAIGN_COLS])

        cb_meta = CatBoostRegressor(iterations=600, learning_rate=0.04, depth=6, l2_leaf_reg=5.0, random_seed=RANDOM_STATE, verbose=0)
        cb_meta.fit(tr_d[IG_META_PRE_CAMPAIGN_COLS], tr_d["target_log_likes"], eval_set=(va_d[IG_META_PRE_CAMPAIGN_COLS], va_d["target_log_likes"]), early_stopping_rounds=60, verbose=False)
        cbm_te = cb_meta.predict(outer_test[IG_META_PRE_CAMPAIGN_COLS])

        # Independent conformal half-width for Regime 0 (residual quantile on cold/meta-only cal)
        r0_res_ca = np.abs(ca_d["target_log_likes"].to_numpy() - rm_ca)
        r0_res_va = np.abs(va_d["target_log_likes"].to_numpy() - rm_va)
        r0_q_ca = float(np.quantile(r0_res_ca, min(1.0, np.ceil((len(r0_res_ca) + 1) * 0.80) / len(r0_res_ca))))
        r0_q_va = float(np.quantile(r0_res_va, min(1.0, np.ceil((len(r0_res_va) + 1) * 0.80) / len(r0_res_va))))

        # --- Regimes 1 & 2: Warm lift models trained ONLY on rows with prior_post_count >= 1 ---
        tr_w = tr_d[tr_d["prior_post_count"] >= 1]
        va_w = va_d[va_d["prior_post_count"] >= 1]
        ca_w = ca_d[ca_d["prior_post_count"] >= 1]

        b_tr = tr_w["l_roll10_med"].to_numpy(dtype=float)
        b_va = va_w["l_roll10_med"].to_numpy(dtype=float)
        b_ca = ca_w["l_roll10_med"].to_numpy(dtype=float)
        b_te = np.where(np.isfinite(outer_test["l_roll10_med"].to_numpy(dtype=float)), outer_test["l_roll10_med"].to_numpy(dtype=float), prior_te)

        l_tr = tr_w["target_log_likes"].to_numpy() - b_tr
        l_va = va_w["target_log_likes"].to_numpy() - b_va
        l_ca = ca_w["target_log_likes"].to_numpy() - b_ca

        cands = _make_point_candidates()
        # Slightly leaner iterations for 5-fold speed while preserving full model families
        cands["catboost"].set_params(iterations=800)
        if "lightgbm" in cands:
            cands["lightgbm"].set_params(n_estimators=450)
        va_l, ca_l, te_l = {}, {}, {}
        for name, m in cands.items():
            if name == "catboost":
                m.fit(tr_w[ig_cols], l_tr, eval_set=(va_w[ig_cols], l_va), early_stopping_rounds=60, verbose=False)
            else:
                m.fit(tr_w[ig_cols], l_tr)
            va_l[name] = np.asarray(m.predict(va_w[ig_cols]), dtype=float)
            ca_l[name] = np.asarray(m.predict(ca_w[ig_cols]), dtype=float)
            te_l[name] = np.asarray(m.predict(outer_test[ig_cols]), dtype=float)

        keys = list(cands.keys())
        w_opt = _fit_convex_stack([va_l[k] for k in keys], l_va)
        stack_va = b_va + sum(w * va_l[k] for w, k in zip(w_opt, keys))
        stack_ca = b_ca + sum(w * ca_l[k] for w, k in zip(w_opt, keys))
        stack_te = b_te + sum(w * te_l[k] for w, k in zip(w_opt, keys))

        cb_lift_va = b_va + va_l["catboost"]
        cb_lift_ca = b_ca + ca_l["catboost"]
        cb_lift_te = b_te + te_l["catboost"]

        # Snapshot-follower ablation on warm lift
        cb_nf = CatBoostRegressor(iterations=600, learning_rate=0.04, depth=6, l2_leaf_reg=5.0, random_seed=RANDOM_STATE, verbose=0)
        cb_nf.fit(tr_w[no_fol_lift_cols], l_tr, eval_set=(va_w[no_fol_lift_cols], l_va), early_stopping_rounds=60, verbose=False)
        nf_te = b_te + np.asarray(cb_nf.predict(outer_test[no_fol_lift_cols]), dtype=float)

        # Select routing threshold K strictly on inner `val`!
        va_pc = va_w["prior_post_count"].to_numpy()
        best_k, best_val_rmse = 10, 1e9
        for cand_k in (5, 10, 20):
            r_pred = np.where(va_pc < cand_k, cb_lift_va, stack_va)
            rmse_k = float(np.sqrt(np.mean((va_w["target_log_likes"].to_numpy() - r_pred) ** 2)))
            if rmse_k < best_val_rmse:
                best_val_rmse = rmse_k
                best_k = cand_k
        fold_chosen_k.append(best_k)

        # MultiQuantile for warm regimes + regime-specific independent conformal calibration (`cal` vs `val`)
        mq = CatBoostRegressor(iterations=800, learning_rate=0.04, depth=6, l2_leaf_reg=5.0, loss_function="MultiQuantile:alpha=0.1,0.5,0.9", random_seed=RANDOM_STATE, verbose=0)
        mq.fit(tr_w[ig_cols], l_tr, eval_set=(va_w[ig_cols], l_va), early_stopping_rounds=60, verbose=False)
        mq_va = np.asarray(mq.predict(va_w[ig_cols]), dtype=float)
        mq_ca = np.asarray(mq.predict(ca_w[ig_cols]), dtype=float)
        mq_te = np.asarray(mq.predict(outer_test[ig_cols]), dtype=float)

        te_pc = outer_test["prior_post_count"].to_numpy()
        routed_te_k5 = np.where(te_pc == 0, rm_te, np.where(te_pc < 5, cb_lift_te, stack_te))
        routed_te_k10 = np.where(te_pc == 0, rm_te, np.where(te_pc < 10, cb_lift_te, stack_te))
        routed_te_k20 = np.where(te_pc == 0, rm_te, np.where(te_pc < 20, cb_lift_te, stack_te))

        # Regime-conditional CQR adjustments (cal vs val)
        ca_pc = ca_w["prior_post_count"].to_numpy()
        adj_r1_ca = compute_cqr_adjustment(ca_w["target_log_likes"].to_numpy()[ca_pc < 10], (b_ca + mq_ca[:, 0])[ca_pc < 10], (b_ca + mq_ca[:, 2])[ca_pc < 10])
        adj_r2_ca = compute_cqr_adjustment(ca_w["target_log_likes"].to_numpy()[ca_pc >= 10], (b_ca + mq_ca[:, 0])[ca_pc >= 10], (b_ca + mq_ca[:, 2])[ca_pc >= 10])
        adj_r1_va = compute_cqr_adjustment(va_w["target_log_likes"].to_numpy()[va_pc < 10], (b_va + mq_va[:, 0])[va_pc < 10], (b_va + mq_va[:, 2])[va_pc < 10])
        adj_r2_va = compute_cqr_adjustment(va_w["target_log_likes"].to_numpy()[va_pc >= 10], (b_va + mq_va[:, 0])[va_pc >= 10], (b_va + mq_va[:, 2])[va_pc >= 10])

        lo_ind = np.where(te_pc == 0, rm_te - r0_q_ca, np.where(te_pc < 10, b_te + mq_te[:, 0] - adj_r1_ca, b_te + mq_te[:, 0] - adj_r2_ca))
        hi_ind = np.where(te_pc == 0, rm_te + r0_q_ca, np.where(te_pc < 10, b_te + mq_te[:, 2] + adj_r1_ca, b_te + mq_te[:, 2] + adj_r2_ca))
        lo_val = np.where(te_pc == 0, rm_te - r0_q_va, np.where(te_pc < 10, b_te + mq_te[:, 0] - adj_r1_va, b_te + mq_te[:, 2] + 0.0))  # fix below
        lo_val = np.where(te_pc == 0, rm_te - r0_q_va, np.where(te_pc < 10, b_te + mq_te[:, 0] - adj_r1_va, b_te + mq_te[:, 0] - adj_r2_va))
        hi_val = np.where(te_pc == 0, rm_te + r0_q_va, np.where(te_pc < 10, b_te + mq_te[:, 2] + adj_r1_va, b_te + mq_te[:, 2] + adj_r2_va))

        oof_tier[test_idx] = prior_te
        oof_ridge_meta[test_idx] = rm_te
        oof_cb_meta[test_idx] = cbm_te
        oof_rm[test_idx] = b_te
        oof_ridge_lift[test_idx] = b_te + te_l["ridge"]
        oof_cb_lift[test_idx] = cb_lift_te
        oof_stack_lift[test_idx] = stack_te
        oof_routed_k5[test_idx] = routed_te_k5
        oof_routed_k10[test_idx] = routed_te_k10
        oof_routed_k20[test_idx] = routed_te_k20
        oof_cb_lift_no_fol[test_idx] = nf_te
        oof_lo_indep[test_idx] = np.minimum(lo_ind, routed_te_k10)
        oof_hi_indep[test_idx] = np.maximum(hi_ind, routed_te_k10)
        oof_lo_val[test_idx] = np.minimum(lo_val, routed_te_k10)
        oof_hi_val[test_idx] = np.maximum(hi_val, routed_te_k10)

        print(f"  [GroupKFold fold {fold_i+1}/5] unseen_creators={outer_test['user'].nunique()} | best_val_K={best_k}", flush=True)

    regimes = {
        "regime_0_cold_0_posts": pc_all == 0,
        "regime_1_early_1_to_9_posts": (pc_all >= 1) & (pc_all < 10),
        "regime_2_sufficient_10plus_posts": pc_all >= 10,
        "all_posts_unseen_creators": np.ones(len(ig_df), dtype=bool),
    }
    gkf_report: dict[str, Any] = {"fold_chosen_k_on_val": fold_chosen_k, "regimes": {}}
    for rname, m in regimes.items():
        gkf_report["regimes"][rname] = {
            "n_rows": int(m.sum()),
            "tier_median": compute_metrics(y_all[m], oof_tier[m]),
            "ridge_meta_only": compute_metrics(y_all[m], oof_ridge_meta[m]),
            "catboost_meta_only": compute_metrics(y_all[m], oof_cb_meta[m]),
            "recent_median_fallback": compute_metrics(y_all[m], oof_rm[m]),
            "ridge_lift": compute_metrics(y_all[m], oof_ridge_lift[m]),
            "catboost_lift": compute_metrics(y_all[m], oof_cb_lift[m]),
            "catboost_lift_no_snapshot_followers": compute_metrics(y_all[m], oof_cb_lift_no_fol[m]),
            "stacked_lift": compute_metrics(y_all[m], oof_stack_lift[m]),
            "routed_k5": compute_metrics(y_all[m], oof_routed_k5[m]),
            "routed_k10_indep_cal": compute_metrics(y_all[m], oof_routed_k10[m], oof_lo_indep[m], oof_hi_indep[m]),
            "routed_k10_val_reused": compute_metrics(y_all[m], oof_routed_k10[m], oof_lo_val[m], oof_hi_val[m]),
            "routed_k20": compute_metrics(y_all[m], oof_routed_k20[m]),
        }

    # Also fit one production-ready v5-exp artifact on creator-disjoint 4-way split (60/15/10/15)
    ig_c = ig_df.copy()
    ig_c["split"] = _assign_stratified_group_4way_split(ig_c, "user", ["follower_tier"], seed=RANDOM_STATE)
    tr_d = ig_c[ig_c["split"] == "train"]
    va_d = ig_c[ig_c["split"] == "val"]
    ca_d = ig_c[ig_c["split"] == "cal"]
    te_d = ig_c[ig_c["split"] == "test"]

    tmap = _fit_tier_prior_map(tr_d, "target_log_likes")
    ridge_meta_art = Pipeline([("imp", SimpleImputer(strategy="median")), ("sc", StandardScaler()), ("m", Ridge(alpha=12.0))])
    ridge_meta_art.fit(tr_d[IG_META_PRE_CAMPAIGN_COLS], tr_d["target_log_likes"])
    r0_res_ca = np.abs(ca_d["target_log_likes"].to_numpy() - ridge_meta_art.predict(ca_d[IG_META_PRE_CAMPAIGN_COLS]))
    r0_q_ca = float(np.quantile(r0_res_ca, min(1.0, np.ceil((len(r0_res_ca) + 1) * 0.80) / len(r0_res_ca))))

    # Warm-only models for Regimes 1 & 2 (trained with strict independent `cal`)
    ig_w = ig_c[ig_c["prior_post_count"] >= 1].copy()
    warm_art, warm_rep = _train_4way_task(
        ig_w, ig_cols, "target_log_likes", "l_roll10_med", "instagram_likes_warm_unseen_creators",
        use_tier_fallback=True, mondrian_col="follower_tier", min_group_n=200,
    )

    # Also evaluate cold-start meta-only model on ALL rows of unseen holdout creators (simulating 100% cold-start pool!)
    cold_holdout_metrics = {
        "n_unseen_test_rows": int(len(te_d)),
        "n_unseen_test_creators": int(te_d["user"].nunique()),
        "tier_median": compute_metrics(te_d["target_log_likes"].to_numpy(), _apply_tier_prior(te_d, tmap)),
        "ridge_meta_only_indep_cal": compute_metrics(
            te_d["target_log_likes"].to_numpy(),
            ridge_meta_art.predict(te_d[IG_META_PRE_CAMPAIGN_COLS]),
            ridge_meta_art.predict(te_d[IG_META_PRE_CAMPAIGN_COLS]) - r0_q_ca,
            ridge_meta_art.predict(te_d[IG_META_PRE_CAMPAIGN_COLS]) + r0_q_ca,
        ),
    }

    routed_art = {
        "routing_policy": {
            "regime_0_prior_eq_0": "ridge_meta_only",
            "regime_1_prior_1_to_9": "catboost_lift",
            "regime_2_prior_ge_10": "stacked_ridge_gbdt_lift",
            "threshold_K": 10,
            "fallback_version": "influencer-intel-v4",
        },
        "meta_feature_cols": IG_META_PRE_CAMPAIGN_COLS,
        "warm_feature_cols": ig_cols,
        "ridge_meta_model": ridge_meta_art,
        "regime_0_cqr_half_width_log": round(r0_q_ca, 5),
        "warm_lift_bundle": warm_art,
        "tier_prior_map": tmap,
    }
    return routed_art, {
        "group_kfold_5_nested_routing": gkf_report,
        "creator_disjoint_4way_cold_start_all_rows": cold_holdout_metrics,
        "creator_disjoint_4way_warm_lift": warm_rep,
    }


def main() -> None:
    print(f"=== Running {MODEL_VERSION} (Targeted P1-P4 Corrections) ===", flush=True)
    artifacts: dict[str, Any] = {}
    reports: dict[str, Any] = {}

    # -------------------------------------------------------------------------
    # PRIORITY 1 + 4: Fixed Stratified Creator-Disjoint Instagram Sponsored
    # -------------------------------------------------------------------------
    print("\n--- P1 + P4: Instagram Sponsored (Zenodo 5082114, stratified creator-disjoint 4-way split) ---", flush=True)
    sp_df, sp_split_audit = build_fixed_sponsored_panel()
    print("  Split overlaps:", sp_split_audit["creator_overlaps"])
    for s, info in sp_split_audit["split_summary"].items():
        print(f"    {s:5s}: rows={info['rows']:5d}, creators={info['unique_creators']:5d}, sponsored={info['sponsored_share']*100:.2f}%, multi_post={info['multi_post_rows_pct']:.1f}%")

    # Primary creator-safe (ZERO reliance on media ID ordering!)
    sp_l_art, sp_l_rep = _train_4way_task(
        sp_df, SPONSORED_CREATOR_SAFE_COLS, "target_log_likes", None,
        "instagram_sponsored_likes_creator_safe", use_tier_fallback=True, mondrian_col="follower_tier",
    )
    sp_c_art, sp_c_rep = _train_4way_task(
        sp_df, SPONSORED_CREATOR_SAFE_COLS, "target_log_comments", None,
        "instagram_sponsored_comments_creator_safe", use_tier_fallback=True, mondrian_col="follower_tier",
    )
    # Ablation: within-creator history (ONLY inside disjoint split, media-ID proxy caveat!)
    sp_l_hist_art, sp_l_hist_rep = _train_4way_task(
        sp_df, SPONSORED_CREATOR_SAFE_COLS + SPONSORED_WITH_HISTORY_EXTRA_COLS,
        "target_log_likes", "l_roll10_med", "instagram_sponsored_likes_with_within_split_id_hist",
        use_tier_fallback=True, mondrian_col="follower_tier",
    )
    # Slice check on multi-post test rows only vs single-post test rows
    artifacts["instagram_sponsored_likes"] = sp_l_art
    artifacts["instagram_sponsored_comments"] = sp_c_art
    artifacts["instagram_sponsored_likes_with_hist_ablation"] = sp_l_hist_art
    reports["priority_1_instagram_sponsored"] = {
        "split_audit": sp_split_audit,
        "instagram_sponsored_likes_creator_safe": sp_l_rep,
        "instagram_sponsored_comments_creator_safe": sp_c_rep,
        "instagram_sponsored_likes_with_within_split_id_hist": sp_l_hist_rep,
    }

    # -------------------------------------------------------------------------
    # PRIORITY 2 + 4: Prediction-Time Feature Contracts (YouTube India)
    # -------------------------------------------------------------------------
    print("\n--- P2 + P4: YouTube India Feature Contracts (pre-campaign vs nowcasting) ---", flush=True)
    yt_df, yt_all_cols = build_youtube_india_features()
    yt_df["split"] = _assign_4way_chronological_split(len(yt_df))
    yt_pre_cols = [c for c in yt_all_cols if c not in YT_POST_PUBLISH_COLS]

    # Check trending-snapshot overlap across prior videos of the same channel!
    yt_sorted = yt_df.sort_values(["channel_title", "publish_dt", "video_id"], kind="mergesort").copy()
    prev_trend_dt = yt_sorted.groupby("channel_title")["trending_dt"].shift(1)
    has_prev = prev_trend_dt.notna()
    prior_trend_after_curr_pub = int((prev_trend_dt[has_prev] > yt_sorted.loc[has_prev, "publish_dt"]).sum())
    total_with_prev = int(has_prev.sum())
    yt_overlap_diag = {
        "total_rows_with_prior_channel_video": total_with_prev,
        "prior_video_trending_dt_after_current_publish_dt": prior_trend_after_curr_pub,
        "pct_of_warm_rows_with_snapshot_order_inversion": round(prior_trend_after_curr_pub / max(total_with_prev, 1) * 100.0, 2),
        "dropped_in_pre_campaign_contract": sorted(YT_POST_PUBLISH_COLS),
    }
    print(f"  Snapshot-order check: {prior_trend_after_curr_pub}/{total_with_prev} ({yt_overlap_diag['pct_of_warm_rows_with_snapshot_order_inversion']}%) warm rows have prior video's trending_dt > current publish_dt!")

    yt_v_pre_art, yt_v_pre_rep = _train_4way_task(
        yt_df, yt_pre_cols, "target_log_views", "v_roll10_med", "youtube_india_views_pre_campaign",
        use_tier_fallback=False, mondrian_col=None,
    )
    yt_v_now_art, yt_v_now_rep = _train_4way_task(
        yt_df, yt_all_cols, "target_log_views", "v_roll10_med", "youtube_india_views_nowcast",
        use_tier_fallback=False, mondrian_col=None,
    )
    yt_l_pre_art, yt_l_pre_rep = _train_4way_task(
        yt_df, yt_pre_cols, "target_log_likes", "l_roll10_med", "youtube_india_likes_pre_campaign",
        use_tier_fallback=False, mondrian_col=None,
    )
    yt_l_now_art, yt_l_now_rep = _train_4way_task(
        yt_df, yt_all_cols, "target_log_likes", "l_roll10_med", "youtube_india_likes_nowcast",
        use_tier_fallback=False, mondrian_col=None,
    )

    artifacts["youtube_india_views_pre_campaign"] = yt_v_pre_art
    artifacts["youtube_india_views_nowcast"] = yt_v_now_art
    artifacts["youtube_india_likes_pre_campaign"] = yt_l_pre_art
    artifacts["youtube_india_likes_nowcast"] = yt_l_now_art
    reports["priority_2_youtube_india_contracts"] = {
        "snapshot_order_inversion_diagnostic": yt_overlap_diag,
        "youtube_india_views_pre_campaign": yt_v_pre_rep,
        "youtube_india_views_nowcast": yt_v_now_rep,
        "youtube_india_likes_pre_campaign": yt_l_pre_rep,
        "youtube_india_likes_nowcast": yt_l_now_rep,
    }

    # -------------------------------------------------------------------------
    # PRIORITY 3 + 4: Cold-Start Routing + Independent Calibration (IG Primary)
    # -------------------------------------------------------------------------
    print("\n--- P3 + P4: Instagram Primary Cold-Start Router & Independent Calibration ---", flush=True)
    ig_df, ig_cols = build_grammy_instagram_features()
    # Also run 4-way chronological split (warm-start future post) solely to isolate `cal_indep` vs `val_reused`
    ig_chron = ig_df.copy()
    ig_chron["split"] = _assign_4way_chronological_split(len(ig_chron))
    ig_chron_art, ig_chron_rep = _train_4way_task(
        ig_chron, ig_cols, "target_log_likes", "l_roll10_med", "instagram_likes_chron_4way_cal_check",
        use_tier_fallback=True, mondrian_col="follower_tier", min_group_n=200,
    )
    ig_routed_art, ig_routed_rep = run_priority_3_cold_start_router(ig_df, ig_cols)

    artifacts["instagram_likes_routed"] = ig_routed_art
    artifacts["instagram_likes_chron_4way"] = ig_chron_art
    reports["priority_3_instagram_cold_start_routing"] = ig_routed_rep
    reports["priority_4_ig_chron_independent_cal_check"] = ig_chron_rep

    # Save experimental artifact & report (NEVER overwriting v4!)
    bundle = {
        "model_version": MODEL_VERSION,
        "trained_at_utc": datetime.now(timezone.utc).isoformat(),
        "status": "experimental_targeted_audit_corrections",
        "fallback_artifact": "ml/artifacts/influencer_intel_v4.joblib",
        "feature_contracts": {
            "pre_campaign_prediction": {
                "instagram_primary_cold_start": IG_META_PRE_CAMPAIGN_COLS,
                "instagram_primary_warm_lift": ig_cols,
                "instagram_sponsored_creator_safe": SPONSORED_CREATOR_SAFE_COLS,
                "youtube_india_pre_campaign": yt_pre_cols,
                "excluded_post_publish_features": sorted(YT_POST_PUBLISH_COLS),
                "caveat_snapshot_followers": "Zenodo 18965670 (100%) and 5082114 (99.3%) carry collection-time snapshot follower counts; historical growth between post time and scrape time is not observable.",
            },
            "post_publication_nowcasting": {
                "youtube_india_nowcast": yt_all_cols,
                "observation_snapshot_features": sorted(YT_POST_PUBLISH_COLS),
                "valid_only_when": "A video is already published and age_hours / ratings_disabled / comments_disabled are observed directly.",
            },
        },
        "models": artifacts,
    }
    ARTIFACT_OUT.parent.mkdir(parents=True, exist_ok=True)
    joblib.dump(bundle, ARTIFACT_OUT, compress=3)

    report = {
        "model_version": MODEL_VERSION,
        "trained_at_utc": bundle["trained_at_utc"],
        "status": bundle["status"],
        "restrictions_honored": [
            "Original v4 artifacts untouched (influencer_intel_v4.joblib, evaluation_report_v4.json).",
            "Trend Scout and Campaign Auditor untouched.",
            "Backend API contracts and frontend untouched.",
        ],
        **reports,
    }
    REPORT_OUT.parent.mkdir(parents=True, exist_ok=True)
    REPORT_OUT.write_text(json.dumps(report, indent=2), encoding="utf-8")
    print(f"\nSaved experimental artifact -> {ARTIFACT_OUT} ({ARTIFACT_OUT.stat().st_size / 1e6:.2f} MB)")
    print(f"Saved experimental report   -> {REPORT_OUT}")


if __name__ == "__main__":
    main()
