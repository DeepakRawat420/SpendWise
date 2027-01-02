"""Train SpendWise Trend Scout v2 (India-focused multi-year topic forecasting ML model).

Trains on real weekly demand time series from Wikimedia Pageviews (EN + HI Wikipedia, CC0,
2018-2026) spanning Indian skincare, beauty, fashion, ethnic wear, fitness, food, tech,
and cultural/festival anchors (Diwali, Holi, Monsoon, IPL, Ayurveda, etc.).

Target: 4-week-ahead demand lift relative to the topic's own recent 8-week median:
    y_{t+4} = log1p(mean(V_{t+1..t+4})) - log1p(median(V_{t-7..t}))

Strict chronological splits:
    - Train: 2018-2023
    - Val:   2024
    - Test:  2025-2026 (strictly unseen future years!)

Models compared:
    - Naive persistence (0 lift)
    - Seasonal naive (same lift 52 weeks earlier)
    - Ridge Regression
    - HistGradientBoosting
    - LightGBM (if available)
    - CatBoost RMSE
    - CatBoost MultiQuantile (q10, q50, q90) + Split CQR 80% intervals

Includes automatic muting whenever historical density is too thin (<12 active weeks
or median weekly volume < 50).

Saves `ml/artifacts/trend_scout_v2.joblib` and
`ml/reports/trend_scout_v2_report.json`.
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
ARTIFACT_OUT = Path("ml/artifacts/trend_scout_v2.joblib")
REPORT_OUT = Path("ml/reports/trend_scout_v2_report.json")
MODEL_VERSION = "trend-scout-v2"
HORIZON_WEEKS = 4
MIN_WEEKS_HISTORY = 12
MIN_MEDIAN_WEEKLY_VIEWS = 50.0
DIRECTION_THRESHOLD = 0.08  # +/- ~8% log change -> Rising / Cooling vs Stable
RANDOM_STATE = 42

FEATURE_COLS = [
    "lag1_rel",
    "lag2_rel",
    "lag4_rel",
    "lag8_rel",
    "lag12_rel",
    "lag26_rel",
    "lag52_rel",
    "yoy_expected_lift",
    "mom_4v12",
    "mom_8v26",
    "mom_4v52",
    "slope_4w",
    "roll8_std",
    "roll12_cv",
    "roll4_vs_roll8",
    "woy_sin",
    "woy_cos",
    "month_sin",
    "month_cos",
    "woy_sin2",
    "woy_cos2",
    "log_recent_med",
    "is_hindi",
]


def _direction_label(lift_log: float) -> str:
    if lift_log >= DIRECTION_THRESHOLD:
        return "rising"
    if lift_log <= -DIRECTION_THRESHOLD:
        return "cooling"
    return "stable"


def build_panel_features(raw: pd.DataFrame) -> tuple[pd.DataFrame, dict[str, dict[str, Any]]]:
    """Build strictly past-only lag/seasonality/momentum features per topic."""
    rows: list[pd.DataFrame] = []
    latest_snapshots: dict[str, dict[str, Any]] = {}

    for topic, grp in raw.groupby("topic", sort=True):
        g = grp.sort_values("week_start_utc").reset_index(drop=True).copy()
        g["dt"] = pd.to_datetime(g["week_start_utc"], utc=True)
        g["log_v"] = np.log1p(g["weekly_views"].clip(lower=0.0))

        # Recent 8-week median baseline (includes week t, strictly <= t)
        g["recent_med_8w"] = g["log_v"].rolling(8, min_periods=4).median()

        # Future 4-week average target relative to recent 8-week median (strictly t+1..t+4)
        fut_sum = g["weekly_views"].shift(-1)
        for h in range(2, HORIZON_WEEKS + 1):
            fut_sum = fut_sum + g["weekly_views"].shift(-h)
        g["future_4w_log"] = np.log1p((fut_sum / HORIZON_WEEKS).clip(lower=0.0))
        g["target_lift_4w"] = g["future_4w_log"] - g["recent_med_8w"]

        # Strictly past-only lags relative to recent_med_8w
        for lag in (1, 2, 4, 8, 12, 26, 52):
            g[f"lag{lag}_rel"] = g["log_v"].shift(lag) - g["recent_med_8w"]

        # Year-over-year seasonal anchor: average of weeks t-51..t-48 relative to t-59..t-52!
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

        # Save latest inference snapshot for this topic (even if target_lift_4w is NaN)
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
            "recent_4w_avg_views": round(float(g["weekly_views"].tail(4).mean()), 1),
            "recent_8w_median_views": round(float(np.expm1(last["recent_med_8w"])), 1) if pd.notna(last["recent_med_8w"]) else round(med_views, 1),
            "features": {c: (None if pd.isna(last[c]) else float(last[c])) for c in FEATURE_COLS},
            "is_mutable_thin_data": bool(active_weeks < MIN_WEEKS_HISTORY or med_views < MIN_MEDIAN_WEEKLY_VIEWS),
            "yoy_expected_lift": None if pd.isna(last["yoy_expected_lift"]) else float(last["yoy_expected_lift"]),
        }

        g_valid = g.dropna(subset=["target_lift_4w", "recent_med_8w", "lag52_rel"]).copy()
        if not g_valid.empty:
            rows.append(g_valid)

    panel = pd.concat(rows, ignore_index=True)
    year = panel["dt"].dt.year
    panel["split"] = np.where(year <= 2023, "train", np.where(year == 2024, "val", "test"))
    return panel, latest_snapshots


def _eval(y_true: np.ndarray, y_pred: np.ndarray, lo: np.ndarray | None = None, hi: np.ndarray | None = None) -> dict[str, float]:
    yt = np.asarray(y_true, dtype=float)
    yp = np.asarray(y_pred, dtype=float)
    out = {
        "mae_log": round(float(mean_absolute_error(yt, yp)), 4),
        "rmse_log": round(float(root_mean_squared_error(yt, yp)), 4),
        "r2": round(float(r2_score(yt, yp)), 4),
        "direction_acc": round(
            float(np.mean([_direction_label(a) == _direction_label(b) for a, b in zip(yt, yp)])), 4
        ),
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


def main() -> None:
    if not INPUT_PATH.exists():
        raise FileNotFoundError(f"Trend data not found at {INPUT_PATH}. Run fetch_trend_data.py first.")
    raw = pd.read_csv(INPUT_PATH)
    print(f"Loaded {len(raw):,} weekly rows across {raw['topic'].nunique()} topics.")
    panel, latest_snapshots = build_panel_features(raw)

    tr = panel[panel["split"] == "train"]
    va = panel[panel["split"] == "val"]
    te = panel[panel["split"] == "test"]
    print(f"Chronological splits: train(<=2023)={len(tr):,}, val(2024)={len(va):,}, test(2025-2026)={len(te):,}")

    X_tr, y_tr = tr[FEATURE_COLS], tr["target_lift_4w"].to_numpy()
    X_va, y_va = va[FEATURE_COLS], va["target_lift_4w"].to_numpy()
    X_te, y_te = te[FEATURE_COLS], te["target_lift_4w"].to_numpy()

    # Baselines
    base_persist_test = _eval(y_te, np.zeros_like(y_te))
    base_seasonal_test = _eval(y_te, te["yoy_expected_lift"].fillna(0.0).to_numpy())
    val_scores: dict[str, dict[str, float]] = {
        "naive_persistence": _eval(y_va, np.zeros_like(y_va)),
        "seasonal_naive_52w": _eval(y_va, va["yoy_expected_lift"].fillna(0.0).to_numpy()),
    }

    candidates: dict[str, Any] = {
        "ridge": Pipeline([("imp", SimpleImputer(strategy="median")), ("sc", StandardScaler()), ("m", Ridge(alpha=5.0))]),
        "hist_gbr": HistGradientBoostingRegressor(max_iter=400, learning_rate=0.04, max_depth=6, l2_regularization=2.0, random_state=RANDOM_STATE),
        "catboost": CatBoostRegressor(iterations=1000, learning_rate=0.04, depth=6, l2_leaf_reg=5.0, random_seed=RANDOM_STATE, verbose=0),
    }
    if LGBMRegressor is not None:
        candidates["lightgbm"] = LGBMRegressor(n_estimators=500, learning_rate=0.035, num_leaves=31, min_child_samples=25, subsample=0.8, colsample_bytree=0.8, random_state=RANDOM_STATE, verbose=-1)

    fitted: dict[str, Any] = {}
    va_preds: dict[str, np.ndarray] = {}
    te_preds: dict[str, np.ndarray] = {}
    for name, model in candidates.items():
        if name == "catboost":
            model.fit(X_tr, y_tr, eval_set=(X_va, y_va), early_stopping_rounds=70, verbose=False)
        else:
            model.fit(X_tr, y_tr)
        fitted[name] = model
        vp = model.predict(X_va)
        tp = model.predict(X_te)
        va_preds[name] = vp
        te_preds[name] = tp
        val_scores[name] = _eval(y_va, vp)

    # Blend GBDTs
    gbdt_keys = [k for k in ("catboost", "lightgbm", "hist_gbr") if k in fitted]
    ens_va = np.mean([va_preds[k] for k in gbdt_keys], axis=0)
    ens_te = np.mean([te_preds[k] for k in gbdt_keys], axis=0)
    val_scores["gbdt_ensemble"] = _eval(y_va, ens_va)

    # CatBoost MultiQuantile + Split CQR for 80% forecast intervals
    mq = CatBoostRegressor(
        iterations=1000, learning_rate=0.04, depth=6, l2_leaf_reg=5.0,
        loss_function="MultiQuantile:alpha=0.1,0.5,0.9", random_seed=RANDOM_STATE, verbose=0,
    )
    mq.fit(X_tr, y_tr, eval_set=(X_va, y_va), early_stopping_rounds=70, verbose=False)
    mq_va = np.asarray(mq.predict(X_va), dtype=float)
    mq_te = np.asarray(mq.predict(X_te), dtype=float)

    scores = np.maximum(mq_va[:, 0] - y_va, y_va - mq_va[:, 2])
    q_lvl = min(1.0, np.ceil((len(scores) + 1) * 0.80) / max(len(scores), 1))
    cqr_adj = float(np.quantile(scores, q_lvl))

    selectable = [k for k in val_scores if k not in ("naive_persistence", "seasonal_naive_52w")]
    best_name = min(selectable, key=lambda k: val_scores[k]["rmse_log"])

    if best_name == "gbdt_ensemble":
        best_te_pred = ens_te
        point_models = {k: fitted[k] for k in gbdt_keys}
    else:
        best_te_pred = te_preds[best_name]
        point_models = {best_name: fitted[best_name]}

    lo_te = np.minimum(mq_te[:, 0] - cqr_adj, best_te_pred)
    hi_te = np.maximum(mq_te[:, 2] + cqr_adj, best_te_pred)
    best_test_metrics = _eval(y_te, best_te_pred, lo_te, hi_te)
    best_test_metrics["vs_persistence_rmse_pct"] = round(
        (base_persist_test["rmse_log"] - best_test_metrics["rmse_log"]) / max(base_persist_test["rmse_log"], 1e-9) * 100.0, 2
    )
    best_test_metrics["vs_seasonal_naive_rmse_pct"] = round(
        (base_seasonal_test["rmse_log"] - best_test_metrics["rmse_log"]) / max(base_seasonal_test["rmse_log"], 1e-9) * 100.0, 2
    )

    # Generate live 4-week-ahead forecasts for every topic snapshot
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
        pred_lift = float(np.mean([m.predict(X_one)[0] for m in point_models.values()]))
        q_one = np.asarray(mq.predict(X_one), dtype=float)[0]
        lo_one = min(float(q_one[0] - cqr_adj), pred_lift)
        hi_one = max(float(q_one[2] + cqr_adj), pred_lift)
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
            "forecast_lift_log": round(pred_lift, 4),
            "forecast_lift_pct": round((float(np.exp(pred_lift)) - 1.0) * 100.0, 1),
            "interval_80_pct": [
                round((float(np.exp(lo_one)) - 1.0) * 100.0, 1),
                round((float(np.exp(hi_one)) - 1.0) * 100.0, 1),
            ],
            "direction": _direction_label(pred_lift),
        }

    # Feature importance
    cb_ref = fitted["catboost"]
    imps = np.asarray(cb_ref.get_feature_importance(), dtype=float)
    tot = float(imps.sum()) or 1.0
    order = np.argsort(imps)[::-1][:10]
    top_features = [{"feature": FEATURE_COLS[i], "importance": round(float(imps[i] / tot), 4)} for i in order]

    print(
        f"  BEST={best_name} | test rmse_log={best_test_metrics['rmse_log']} "
        f"(vs persist {best_test_metrics['vs_persistence_rmse_pct']:+.2f}%, "
        f"vs seasonal52w {best_test_metrics['vs_seasonal_naive_rmse_pct']:+.2f}%) | "
        f"R2={best_test_metrics['r2']} | sign_acc={best_test_metrics['sign_acc_nonzero']*100:.1f}% | "
        f"CQR_80_cov={best_test_metrics['interval_80_coverage']*100:.2f}%"
    )

    bundle = {
        "model_version": MODEL_VERSION,
        "trained_at_utc": datetime.now(timezone.utc).isoformat(),
        "horizon_weeks": HORIZON_WEEKS,
        "min_weeks_history": MIN_WEEKS_HISTORY,
        "min_median_weekly_views": MIN_MEDIAN_WEEKLY_VIEWS,
        "feature_cols": FEATURE_COLS,
        "selected_model_name": best_name,
        "point_models": point_models,
        "multiquantile_model": mq,
        "cqr_adjustment_log": round(cqr_adj, 5),
        "live_forecasts": live_forecasts,
        "top_features": top_features,
    }
    ARTIFACT_OUT.parent.mkdir(parents=True, exist_ok=True)
    joblib.dump(bundle, ARTIFACT_OUT, compress=3)

    report = {
        "model_version": MODEL_VERSION,
        "trained_at_utc": bundle["trained_at_utc"],
        "source": "Wikimedia Pageviews REST API (EN + HI Wikipedia, CC0, 2018-2026)",
        "topics_active": int(raw["topic"].nunique()),
        "rows_weekly_total": int(len(raw)),
        "splits": {"train_le_2023": int(len(tr)), "val_2024": int(len(va)), "test_2025_2026": int(len(te))},
        "validation_comparison": val_scores,
        "selected_model": best_name,
        "cqr_adjustment_log": round(cqr_adj, 5),
        "test_baselines": {
            "naive_persistence": base_persist_test,
            "seasonal_naive_52w": base_seasonal_test,
        },
        "test_selected_cqr": best_test_metrics,
        "top_features": top_features,
        "sample_live_forecasts": {k: live_forecasts[k] for k in sorted(live_forecasts)[:12]},
        "limitations": [
            "Wikipedia pageviews are a public CC0 proxy for consumer/topic interest, not direct Instagram hashtag counts.",
            "Sudden viral shocks or unannounced brand campaigns cannot be anticipated solely from historical search curves.",
            "Hindi Wikipedia traffic is lower volume than English; topics below minimum thresholds are automatically muted.",
        ],
    }
    REPORT_OUT.parent.mkdir(parents=True, exist_ok=True)
    REPORT_OUT.write_text(json.dumps(report, indent=2), encoding="utf-8")
    print(f"\nSaved artifact -> {ARTIFACT_OUT} ({ARTIFACT_OUT.stat().st_size / 1e6:.2f} MB)")
    print(f"Saved report   -> {REPORT_OUT}")


if __name__ == "__main__":
    main()
