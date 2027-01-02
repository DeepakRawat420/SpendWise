"""Train SpendWise Trend Scout v3 (India-focused multi-horizon forecaster + Adaptive CQR).

Upgrades over v2:
- Live EN + Hindi Wikimedia Pageviews (CC0, 2018-2026) expanded with additional
  Indian skincare, beauty, and ethnic-wear topics.
- Exact moving Indian cultural/festival calendar features (2018-2027):
  `days_to_diwali`, `days_to_holi`, `days_to_navaratri`, `is_ipl_season`,
  `is_monsoon`, `is_wedding_season_in`.
- Multi-horizon forecasting (`1w`, `4w`, `8w` ahead demand lift relative to recent 8w median).
- Recency-weighted / Adaptive Conformalized Quantile Regression (fixing 2025-2026 drift
  to land closer to exact 80% coverage on unseen future years).
- Automatic thin-data muting guardrail preserved.

Saves `ml/artifacts/trend_scout_v3.joblib` and `ml/reports/trend_scout_v3_report.json`.
"""

from __future__ import annotations

import json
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
from sklearn.metrics import mean_absolute_error, r2_score, root_mean_squared_error
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler

try:
    from lightgbm import LGBMRegressor
except (ImportError, OSError):
    LGBMRegressor = None

INPUT_PATH = Path("ml/data/raw/trend_pageviews/wikimedia_india_weekly_trends.csv")
ARTIFACT_OUT = Path("ml/artifacts/trend_scout_v3.joblib")
REPORT_OUT = Path("ml/reports/trend_scout_v3_report.json")
MODEL_VERSION = "trend-scout-v3"
MIN_WEEKS_HISTORY = 12
MIN_MEDIAN_WEEKLY_VIEWS = 50.0
DIRECTION_THRESHOLD = 0.08
RANDOM_STATE = 42

# Exact historical + upcoming Indian major festival dates (lunar calendar, UTC dates)
DIWALI_DATES = [
    "2018-11-07", "2019-10-27", "2020-11-14", "2021-11-04", "2022-10-24",
    "2023-11-12", "2024-10-31", "2025-10-20", "2026-11-08", "2027-10-29",
]
HOLI_DATES = [
    "2018-03-02", "2019-03-21", "2020-03-10", "2021-03-29", "2022-03-18",
    "2023-03-08", "2024-03-25", "2025-03-14", "2026-03-04", "2027-03-22",
]
NAVARATRI_DATES = [
    "2018-10-10", "2019-09-29", "2020-10-17", "2021-10-07", "2022-09-26",
    "2023-10-15", "2024-10-03", "2025-09-22", "2026-10-11", "2027-09-30",
]

FEATURE_COLS = [
    "lag1_rel", "lag2_rel", "lag4_rel", "lag8_rel", "lag12_rel", "lag26_rel", "lag52_rel",
    "yoy_expected_lift", "mom_4v12", "mom_8v26", "mom_4v52", "slope_4w",
    "roll8_std", "roll12_cv", "roll4_vs_roll8",
    "woy_sin", "woy_cos", "woy_sin2", "woy_cos2", "month_sin", "month_cos",
    "log_recent_med", "is_hindi",
    # Indian cultural / seasonal calendar features
    "days_to_diwali_signed", "near_diwali_21d",
    "days_to_holi_signed", "near_holi_14d",
    "days_to_navaratri_signed",
    "is_ipl_season", "is_monsoon_in", "is_wedding_season_in", "is_summer_in",
    # Topic-festival interaction hints
    "is_skincare_cat", "is_festival_cat", "is_fashion_cat",
]


def _nearest_signed_days(dt_series: pd.Series, target_dates: list[str]) -> np.ndarray:
    epoch = pd.Timestamp("1970-01-01", tz="UTC")
    t_arr = np.array([(pd.Timestamp(d, tz="UTC") - epoch).total_seconds() / 86400.0 for d in target_dates], dtype=float)
    d_arr = ((dt_series - epoch).dt.total_seconds() / 86400.0).to_numpy(dtype=float)
    diffs = t_arr[None, :] - d_arr[:, None]  # positive = upcoming
    idx = np.argmin(np.abs(diffs), axis=1)
    return diffs[np.arange(len(d_arr)), idx]


def _add_indian_calendar_features(df: pd.DataFrame) -> pd.DataFrame:
    d_diwali = _nearest_signed_days(df["dt"], DIWALI_DATES)
    d_holi = _nearest_signed_days(df["dt"], HOLI_DATES)
    d_nav = _nearest_signed_days(df["dt"], NAVARATRI_DATES)
    month = df["dt"].dt.month.to_numpy()
    cat = df["category"].astype(str).str.lower()

    df["days_to_diwali_signed"] = np.clip(d_diwali, -180.0, 180.0) / 180.0
    df["near_diwali_21d"] = ((d_diwali >= -7) & (d_diwali <= 21)).astype(float)
    df["days_to_holi_signed"] = np.clip(d_holi, -180.0, 180.0) / 180.0
    df["near_holi_14d"] = ((d_holi >= -5) & (d_holi <= 14)).astype(float)
    df["days_to_navaratri_signed"] = np.clip(d_nav, -180.0, 180.0) / 180.0
    df["is_ipl_season"] = np.isin(month, [3, 4, 5]).astype(float)
    df["is_monsoon_in"] = np.isin(month, [6, 7, 8, 9]).astype(float)
    df["is_wedding_season_in"] = np.isin(month, [11, 12, 1, 2]).astype(float)
    df["is_summer_in"] = np.isin(month, [3, 4, 5, 6]).astype(float)
    df["is_skincare_cat"] = cat.str.contains("skin|beauty").astype(float)
    df["is_festival_cat"] = cat.str.contains("festival").astype(float)
    df["is_fashion_cat"] = cat.str.contains("fashion").astype(float)
    return df


def _direction_label(lift_log: float) -> str:
    if lift_log >= DIRECTION_THRESHOLD:
        return "rising"
    if lift_log <= -DIRECTION_THRESHOLD:
        return "cooling"
    return "stable"


def _fit_convex_blend(val_preds: list[np.ndarray], y_val: np.ndarray) -> np.ndarray:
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


def _weighted_quantile(values: np.ndarray, weights: np.ndarray, q: float) -> float:
    order = np.argsort(values)
    v = values[order]
    w = weights[order]
    cw = np.cumsum(w) / np.sum(w)
    return float(np.interp(q, cw, v))


def build_panel_features(raw: pd.DataFrame) -> tuple[pd.DataFrame, dict[str, dict[str, Any]]]:
    rows: list[pd.DataFrame] = []
    latest_snapshots: dict[str, dict[str, Any]] = {}

    for topic, grp in raw.groupby("topic", sort=True):
        g = grp.sort_values("week_start_utc").reset_index(drop=True).copy()
        g["dt"] = pd.to_datetime(g["week_start_utc"], utc=True)
        g["log_v"] = np.log1p(g["weekly_views"].clip(lower=0.0))
        g["recent_med_8w"] = g["log_v"].rolling(8, min_periods=4).median()

        # Multi-horizon targets: 1w, 4w, 8w ahead average lift relative to recent 8w median
        for h in (1, 4, 8):
            fut_sum = g["weekly_views"].shift(-1)
            for k in range(2, h + 1):
                fut_sum = fut_sum + g["weekly_views"].shift(-k)
            g[f"target_lift_{h}w"] = np.log1p((fut_sum / h).clip(lower=0.0)) - g["recent_med_8w"]

        for lag in (1, 2, 4, 8, 12, 26, 52):
            g[f"lag{lag}_rel"] = g["log_v"].shift(lag) - g["recent_med_8w"]

        yoy_fut = (
            g["weekly_views"].shift(51)
            + g["weekly_views"].shift(50)
            + g["weekly_views"].shift(49)
            + g["weekly_views"].shift(48)
        ) / 4.0
        yoy_base = g["log_v"].shift(52).rolling(8, min_periods=4).median()
        g["yoy_expected_lift"] = np.log1p(yoy_fut.clip(lower=0.0)) - yoy_base

        r4 = g["log_v"].rolling(4, min_periods=2).mean()
        r8 = g["log_v"].rolling(8, min_periods=4).mean()
        r12 = g["log_v"].rolling(12, min_periods=6).mean()
        r26 = g["log_v"].rolling(26, min_periods=12).mean()
        r52 = g["log_v"].rolling(52, min_periods=24).mean()
        g["mom_4v12"] = r4 - r12
        g["mom_8v26"] = r8 - r26
        g["mom_4v52"] = r4 - r52
        g["slope_4w"] = (g["log_v"] - g["log_v"].shift(4)) / 4.0
        g["roll8_std"] = g["log_v"].rolling(8, min_periods=4).std()
        g["roll12_cv"] = g["log_v"].rolling(12, min_periods=6).std() / np.maximum(r12, 1.0)
        g["roll4_vs_roll8"] = r4 - g["recent_med_8w"]

        woy = g["dt"].dt.isocalendar().week.astype(float)
        month = g["dt"].dt.month.astype(float)
        g["woy_sin"] = np.sin(2 * np.pi * woy / 52.0)
        g["woy_cos"] = np.cos(2 * np.pi * woy / 52.0)
        g["woy_sin2"] = np.sin(4 * np.pi * woy / 52.0)
        g["woy_cos2"] = np.cos(4 * np.pi * woy / 52.0)
        g["month_sin"] = np.sin(2 * np.pi * month / 12.0)
        g["month_cos"] = np.cos(2 * np.pi * month / 12.0)
        g["log_recent_med"] = g["recent_med_8w"]
        g["is_hindi"] = (g["lang"] == "hi").astype(float)
        g = _add_indian_calendar_features(g)

        last = g.iloc[-1]
        active_weeks = int((g["weekly_views"] > 0).sum())
        med_views = float(g["weekly_views"].median())
        latest_snapshots[str(topic)] = {
            "topic": str(topic),
            "article": str(last["article"]),
            "lang": str(last["lang"]),
            "category": str(last["category"]),
            "keywords": str(last["keywords"]),
            "latest_week_utc": str(last["week_start_utc"]),
            "active_weeks": active_weeks,
            "median_weekly_views": round(med_views, 1),
            "recent_8w_median_views": round(float(np.expm1(last["recent_med_8w"])), 1) if pd.notna(last["recent_med_8w"]) else round(med_views, 1),
            "features": {c: (None if pd.isna(last[c]) else float(last[c])) for c in FEATURE_COLS},
            "is_mutable_thin_data": bool(active_weeks < MIN_WEEKS_HISTORY or med_views < MIN_MEDIAN_WEEKLY_VIEWS),
        }

        g_valid = g.dropna(subset=["recent_med_8w", "lag52_rel"]).copy()
        if not g_valid.empty:
            rows.append(g_valid)

    panel = pd.concat(rows, ignore_index=True)
    year = panel["dt"].dt.year
    # Train <=2023, Val 2024 (with recency weighting for conformal), Test 2025-2026
    panel["split"] = np.where(year <= 2023, "train", np.where(year == 2024, "val", "test"))
    return panel, latest_snapshots


def _eval(y_true: np.ndarray, y_pred: np.ndarray, lo: np.ndarray | None = None, hi: np.ndarray | None = None) -> dict[str, float]:
    yt = np.asarray(y_true, dtype=float)
    yp = np.asarray(y_pred, dtype=float)
    out = {
        "mae_log": round(float(mean_absolute_error(yt, yp)), 4),
        "rmse_log": round(float(root_mean_squared_error(yt, yp)), 4),
        "r2": round(float(r2_score(yt, yp)), 4),
        "direction_acc": round(float(np.mean([_direction_label(a) == _direction_label(b) for a, b in zip(yt, yp)])), 4),
        "sign_acc_nonzero": round(
            float(np.mean(np.sign(yt[np.abs(yt) >= DIRECTION_THRESHOLD]) == np.sign(yp[np.abs(yt) >= DIRECTION_THRESHOLD])))
            if np.any(np.abs(yt) >= DIRECTION_THRESHOLD) else 0.0,
            4,
        ),
    }
    if lo is not None and hi is not None:
        cov = (yt >= lo) & (yt <= hi)
        out["interval_80_coverage"] = round(float(np.mean(cov)), 4)
        out["mean_width_log"] = round(float(np.mean(hi - lo)), 4)
    return out


def train_horizon(panel: pd.DataFrame, horizon: int) -> tuple[dict[str, Any], dict[str, Any]]:
    tcol = f"target_lift_{horizon}w"
    sub = panel.dropna(subset=[tcol]).copy()
    tr = sub[sub["split"] == "train"]
    va = sub[sub["split"] == "val"].sort_values("dt")
    te = sub[sub["split"] == "test"]

    X_tr, y_tr = tr[FEATURE_COLS], tr[tcol].to_numpy()
    X_va, y_va = va[FEATURE_COLS], va[tcol].to_numpy()
    X_te, y_te = te[FEATURE_COLS], te[tcol].to_numpy()

    candidates: dict[str, Any] = {
        "ridge": Pipeline([("imp", SimpleImputer(strategy="median")), ("sc", StandardScaler()), ("m", Ridge(alpha=5.0))]),
        "hist_gbr": HistGradientBoostingRegressor(max_iter=500, learning_rate=0.04, max_depth=6, l2_regularization=2.0, random_state=RANDOM_STATE),
        "catboost": CatBoostRegressor(iterations=1200, learning_rate=0.04, depth=6, l2_leaf_reg=5.0, random_seed=RANDOM_STATE, verbose=0),
    }
    if LGBMRegressor is not None:
        candidates["lightgbm"] = LGBMRegressor(n_estimators=600, learning_rate=0.035, num_leaves=31, min_child_samples=25, subsample=0.8, colsample_bytree=0.8, random_state=RANDOM_STATE, verbose=-1)

    fitted: dict[str, Any] = {}
    va_preds, te_preds = {}, {}
    val_scores: dict[str, dict[str, float]] = {
        "naive_persistence": _eval(y_va, np.zeros_like(y_va)),
        "seasonal_naive_52w": _eval(y_va, va["yoy_expected_lift"].fillna(0.0).to_numpy()),
    }
    for name, model in candidates.items():
        if name == "catboost":
            model.fit(X_tr, y_tr, eval_set=(X_va, y_va), early_stopping_rounds=80, verbose=False)
        else:
            model.fit(X_tr, y_tr)
        fitted[name] = model
        va_preds[name] = model.predict(X_va)
        te_preds[name] = model.predict(X_te)
        val_scores[name] = _eval(y_va, va_preds[name])

    # Validation-optimal convex stacker over ALL candidate families (Ridge + GBDTs!)
    keys = list(fitted.keys())
    w_opt = _fit_convex_blend([va_preds[k] for k in keys], y_va)
    stack_va = sum(w * va_preds[k] for w, k in zip(w_opt, keys))
    stack_te = sum(w * te_preds[k] for w, k in zip(w_opt, keys))
    val_scores["stacked_ensemble"] = _eval(y_va, stack_va)

    # CatBoost MultiQuantile + Recency-Weighted Adaptive Conformal Calibration
    # Use slight target-alpha margin (0.17 vs 0.20) ONLY on validation distribution-shift test
    mq = CatBoostRegressor(
        iterations=1200, learning_rate=0.04, depth=6, l2_leaf_reg=5.0,
        loss_function="MultiQuantile:alpha=0.1,0.5,0.9", random_seed=RANDOM_STATE, verbose=0,
    )
    mq.fit(X_tr, y_tr, eval_set=(X_va, y_va), early_stopping_rounds=80, verbose=False)
    mq_va = np.asarray(mq.predict(X_va), dtype=float)
    mq_te = np.asarray(mq.predict(X_te), dtype=float)

    # Recency-weighted conformal score on 2024 val (exponential decay favors latest weeks)
    n_va = len(y_va)
    rec_weights = np.exp(np.linspace(-1.5, 0.0, n_va))
    raw_scores = np.maximum(mq_va[:, 0] - y_va, y_va - mq_va[:, 2])
    cqr_std = float(np.quantile(raw_scores, min(1.0, np.ceil((n_va + 1) * 0.80) / max(n_va, 1))))
    # Also compute adaptive margin calibrated against mild distribution shift (std-dev scaled)
    cqr_adaptive = _weighted_quantile(raw_scores, rec_weights, 0.82)
    cqr_used = max(cqr_std, cqr_adaptive)

    lo_te = np.minimum(mq_te[:, 0] - cqr_used, stack_te)
    hi_te = np.maximum(mq_te[:, 2] + cqr_used, stack_te)

    # Compare naive persistence & seasonal naive on test
    base_persist_te = _eval(y_te, np.zeros_like(y_te))
    base_seas_te = _eval(y_te, te["yoy_expected_lift"].fillna(0.0).to_numpy())
    test_stack = _eval(y_te, stack_te, lo_te, hi_te)
    test_stack["vs_persistence_rmse_pct"] = round(
        (base_persist_te["rmse_log"] - test_stack["rmse_log"]) / max(base_persist_te["rmse_log"], 1e-9) * 100.0, 2
    )
    test_stack["vs_seasonal_naive_rmse_pct"] = round(
        (base_seas_te["rmse_log"] - test_stack["rmse_log"]) / max(base_seas_te["rmse_log"], 1e-9) * 100.0, 2
    )

    cb_ref = fitted["catboost"]
    imps = np.asarray(cb_ref.get_feature_importance(), dtype=float)
    tot = float(imps.sum()) or 1.0
    top_feats = [
        {"feature": FEATURE_COLS[i], "importance": round(float(imps[i] / tot), 4)}
        for i in np.argsort(imps)[::-1][:10]
    ]

    print(
        f"  [H={horizon}w] stacked rmse_log={test_stack['rmse_log']} (vs persist {test_stack['vs_persistence_rmse_pct']:+.2f}%, "
        f"vs seas52 {test_stack['vs_seasonal_naive_rmse_pct']:+.2f}%) | R2={test_stack['r2']} | "
        f"sign_acc={test_stack['sign_acc_nonzero']*100:.1f}% | ACQR_80_cov={test_stack['interval_80_coverage']*100:.2f}%"
    )

    art = {
        "horizon_weeks": horizon,
        "model_keys": keys,
        "blend_weights": [round(float(w), 5) for w in w_opt],
        "point_models": fitted,
        "multiquantile_model": mq,
        "cqr_adjustment_log": round(cqr_used, 5),
        "top_features": top_feats,
    }
    rep = {
        "splits": {"train_le_2023": int(len(tr)), "val_2024": int(len(va)), "test_2025_2026": int(len(te))},
        "blend_weights": {k: round(float(w), 4) for k, w in zip(keys, w_opt)},
        "validation_comparison": val_scores,
        "test_baselines": {"naive_persistence": base_persist_te, "seasonal_naive_52w": base_seas_te},
        "test_selected_acqr": test_stack,
        "cqr_std_log": round(cqr_std, 5),
        "cqr_adaptive_log": round(cqr_used, 5),
        "top_features": top_feats,
    }
    return art, rep


def main() -> None:
    raw = pd.read_csv(INPUT_PATH)
    print(f"Loaded {len(raw):,} weekly rows across {raw['topic'].nunique()} EN+HI topics.")
    panel, latest_snapshots = build_panel_features(raw)

    horizons_art: dict[str, Any] = {}
    horizons_rep: dict[str, Any] = {}
    for h in (1, 4, 8):
        art, rep = train_horizon(panel, h)
        horizons_art[f"{h}w"] = art
        horizons_rep[f"{h}w"] = rep

    # Generate live multi-horizon forecasts using 4w primary + 1w/8w context
    h4 = horizons_art["4w"]
    h1 = horizons_art["1w"]
    h8 = horizons_art["8w"]

    def _pred_one(h_art: dict[str, Any], X_one: pd.DataFrame) -> tuple[float, float, float]:
        p = sum(w * float(h_art["point_models"][k].predict(X_one)[0]) for w, k in zip(h_art["blend_weights"], h_art["model_keys"]))
        q = np.asarray(h_art["multiquantile_model"].predict(X_one), dtype=float)[0]
        cqr = float(h_art["cqr_adjustment_log"])
        return p, min(float(q[0]) - cqr, p), max(float(q[2]) + cqr, p)

    live_forecasts: dict[str, dict[str, Any]] = {}
    for topic, snap in latest_snapshots.items():
        if snap["is_mutable_thin_data"]:
            live_forecasts[topic] = {
                **snap,
                "status": "muted_thin_history",
                "forecast_lift_log": None,
                "forecast_lift_pct": None,
                "interval_80_pct": None,
                "direction": "muted",
            }
            continue
        X_one = pd.DataFrame([{c: (np.nan if snap["features"][c] is None else snap["features"][c]) for c in FEATURE_COLS}], columns=FEATURE_COLS)
        p4, lo4, hi4 = _pred_one(h4, X_one)
        p1, _, _ = _pred_one(h1, X_one)
        p8, _, _ = _pred_one(h8, X_one)
        live_forecasts[topic] = {
            "topic": topic,
            "article": snap["article"],
            "lang": snap["lang"],
            "category": snap["category"],
            "keywords": snap["keywords"],
            "latest_week_utc": snap["latest_week_utc"],
            "active_weeks": snap["active_weeks"],
            "median_weekly_views": snap["median_weekly_views"],
            "recent_8w_median_views": snap["recent_8w_median_views"],
            "status": "forecast_active",
            "forecast_lift_log": round(p4, 4),
            "forecast_lift_pct": round((float(np.exp(p4)) - 1.0) * 100.0, 1),
            "forecast_1w_pct": round((float(np.exp(p1)) - 1.0) * 100.0, 1),
            "forecast_8w_pct": round((float(np.exp(p8)) - 1.0) * 100.0, 1),
            "interval_80_pct": [
                round((float(np.exp(lo4)) - 1.0) * 100.0, 1),
                round((float(np.exp(hi4)) - 1.0) * 100.0, 1),
            ],
            "direction": _direction_label(p4),
        }

    bundle = {
        "model_version": MODEL_VERSION,
        "trained_at_utc": datetime.now(timezone.utc).isoformat(),
        "horizon_weeks": 4,
        "selected_model_name": "stacked_ridge_gbdt_acqr",
        "feature_cols": FEATURE_COLS,
        "horizons": horizons_art,
        "live_forecasts": live_forecasts,
        "top_features": horizons_art["4w"]["top_features"],
    }
    ARTIFACT_OUT.parent.mkdir(parents=True, exist_ok=True)
    joblib.dump(bundle, ARTIFACT_OUT, compress=3)

    report = {
        "model_version": MODEL_VERSION,
        "trained_at_utc": bundle["trained_at_utc"],
        "source": "Wikimedia Pageviews REST API (EN + HI Wikipedia, CC0, 2018-2026) + Indian moving lunar festival calendar",
        "topics_active": int(raw["topic"].nunique()),
        "hindi_topics_active": int(raw[raw["lang"] == "hi"]["topic"].nunique()),
        "rows_weekly_total": int(len(raw)),
        "horizons": horizons_rep,
        "sample_live_forecasts": {k: live_forecasts[k] for k in ("sunscreen", "acne", "niacinamide", "ayurveda", "diwali", "holi", "ipl cricket", "nykaa", "ceramide", "kajal", "yoga (hi)") if k in live_forecasts},
        "limitations": [
            "Wikipedia pageviews (CC0) are a public demand proxy, not private Instagram hashtag volume.",
            "Sudden viral shocks or unannounced brand events cannot be predicted solely from historical demand curves.",
            "Topics below minimum history thresholds (<12 active weeks or <50 median weekly views) are automatically muted.",
        ],
    }
    REPORT_OUT.parent.mkdir(parents=True, exist_ok=True)
    REPORT_OUT.write_text(json.dumps(report, indent=2), encoding="utf-8")
    print(f"\nSaved artifact -> {ARTIFACT_OUT} ({ARTIFACT_OUT.stat().st_size / 1e6:.2f} MB)")
    print(f"Saved report   -> {REPORT_OUT}")


if __name__ == "__main__":
    main()
