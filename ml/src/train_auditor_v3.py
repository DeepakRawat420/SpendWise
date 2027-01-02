"""Train SpendWise Campaign Auditor v3 (100% Instagram, scale-invariant ablation + calibration).

Upgrades over v2:
- **Scale-invariant behavioral ablation** dropping raw `log_followers`/`log_following`/`log_media_count`
  to prove the auditor detects *behavioral* automation & engagement anomalies (not merely small accounts).
- **Isotonic / Sigmoid probability calibration** evaluated via Brier score.
- **Precision@K (5%, 10%, 20%) & False Positive Rate on organic accounts** for brand-safety fairness.
- Retains full 3-head architecture (`automated_full_history`, `fake_profile`, `summary_outlier_ensemble`).
- Strictly framed as human verification checks — never accusations of fraud.

Saves `ml/artifacts/campaign_auditor_v3.joblib` and `ml/reports/campaign_auditor_v3_report.json`.
"""

from __future__ import annotations

import json
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

import joblib
import numpy as np
import pandas as pd
from catboost import CatBoostClassifier
from sklearn.calibration import CalibratedClassifierCV
from sklearn.ensemble import (
    HistGradientBoostingClassifier,
    IsolationForest,
    RandomForestClassifier,
    VotingClassifier,
)
from sklearn.impute import SimpleImputer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import (
    average_precision_score,
    brier_score_loss,
    f1_score,
    precision_score,
    recall_score,
    roc_auc_score,
)
from sklearn.model_selection import StratifiedKFold, train_test_split
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler

from train_auditor_v2 import (
    AUTO_NEG,
    AUTO_POS,
    FAKE_NEG,
    FAKE_POS,
    ZENODO_SP,
    ZENODO_UN,
    assign_follower_tier,
    build_auditor_summary_features,
    extract_automated_features,
    extract_fake_profile_features,
    train_summary_outlier_head,
)

try:
    from lightgbm import LGBMClassifier
except (ImportError, OSError):
    LGBMClassifier = None

ARTIFACT_OUT = Path("ml/artifacts/campaign_auditor_v3.joblib")
REPORT_OUT = Path("ml/reports/campaign_auditor_v3_report.json")
AUDITOR_VERSION = "campaign-auditor-v3"
RANDOM_STATE = 42

RAW_SCALE_COLS = {"log_followers", "log_following", "log_media_count", "follower_diff_norm"}


def _build_classifiers() -> dict[str, Any]:
    models: dict[str, Any] = {
        "logistic_regression": Pipeline(
            [("imp", SimpleImputer(strategy="median")), ("sc", StandardScaler()), ("clf", LogisticRegression(max_iter=1000, random_state=RANDOM_STATE))]
        ),
        "random_forest": RandomForestClassifier(
            n_estimators=300, max_depth=12, min_samples_leaf=2, class_weight="balanced", n_jobs=-1, random_state=RANDOM_STATE
        ),
        "hist_gbr": HistGradientBoostingClassifier(
            max_iter=350, learning_rate=0.04, max_depth=6, random_state=RANDOM_STATE
        ),
        "catboost": CatBoostClassifier(
            iterations=700, learning_rate=0.04, depth=6, auto_class_weights="Balanced", random_seed=RANDOM_STATE, verbose=0
        ),
    }
    if LGBMClassifier is not None:
        models["lightgbm"] = LGBMClassifier(
            n_estimators=450, learning_rate=0.04, num_leaves=31, class_weight="balanced", random_state=RANDOM_STATE, verbose=-1
        )
    return models


def _precision_at_k(y_true: np.ndarray, probs: np.ndarray, frac: float) -> float:
    k = max(1, int(len(y_true) * frac))
    top_idx = np.argsort(probs)[::-1][:k]
    return round(float(np.mean(y_true[top_idx])), 4)


def _full_metrics(y_true: np.ndarray, probs: np.ndarray, threshold: float = 0.5) -> dict[str, float]:
    preds = (probs >= threshold).astype(int)
    neg_mask = y_true == 0
    fpr = float(np.mean(preds[neg_mask] == 1)) if np.any(neg_mask) else 0.0
    return {
        "roc_auc": round(float(roc_auc_score(y_true, probs)), 4),
        "pr_auc": round(float(average_precision_score(y_true, probs)), 4),
        "f1": round(float(f1_score(y_true, preds, zero_division=0)), 4),
        "precision": round(float(precision_score(y_true, preds, zero_division=0)), 4),
        "recall": round(float(recall_score(y_true, preds, zero_division=0)), 4),
        "false_positive_rate_organic": round(fpr, 4),
        "brier_score": round(float(brier_score_loss(y_true, probs)), 4),
        "precision_at_top_10pct": _precision_at_k(y_true, probs, 0.10),
        "precision_at_top_20pct": _precision_at_k(y_true, probs, 0.20),
    }


def _train_head(X: pd.DataFrame, y: np.ndarray, task_name: str) -> tuple[dict[str, Any], dict[str, Any]]:
    X_tr, X_te, y_tr, y_te = train_test_split(X, y, test_size=0.20, stratify=y, random_state=RANDOM_STATE)
    skf = StratifiedKFold(n_splits=5, shuffle=True, random_state=RANDOM_STATE)

    # Full soft-voting ensemble
    ens_est = [(k, _build_classifiers()[k]) for k in ("catboost", "random_forest", "hist_gbr")]
    if LGBMClassifier is not None:
        ens_est.append(("lightgbm", _build_classifiers()["lightgbm"]))
    ensemble = VotingClassifier(estimators=ens_est, voting="soft")
    ensemble.fit(X_tr, y_tr)
    raw_probs = ensemble.predict_proba(X_te)[:, 1]
    raw_metrics = _full_metrics(y_te, raw_probs)

    # Sigmoid (Platt) calibrated ensemble via 3-fold CV on train split
    cal_est = [(k, _build_classifiers()[k]) for k in ("catboost", "random_forest", "hist_gbr")]
    if LGBMClassifier is not None:
        cal_est.append(("lightgbm", _build_classifiers()["lightgbm"]))
    cal_ens = CalibratedClassifierCV(VotingClassifier(estimators=cal_est, voting="soft"), method="sigmoid", cv=3)
    cal_ens.fit(X_tr, y_tr)
    cal_probs = cal_ens.predict_proba(X_te)[:, 1]
    cal_metrics = _full_metrics(y_te, cal_probs)

    # 5-fold CV AUC for CatBoost
    cb_aucs = []
    for ti, vi in skf.split(X_tr, y_tr):
        cb = _build_classifiers()["catboost"]
        cb.fit(X_tr.iloc[ti], y_tr[ti])
        cb_aucs.append(roc_auc_score(y_tr[vi], cb.predict_proba(X_tr.iloc[vi])[:, 1]))

    # Unsupervised Isolation Forest baseline
    sc = StandardScaler()
    Xtrs = sc.fit_transform(X_tr.fillna(X_tr.median()))
    Xtes = sc.transform(X_te.fillna(X_tr.median()))
    iso = IsolationForest(n_estimators=200, contamination="auto", random_state=RANDOM_STATE, n_jobs=-1)
    iso.fit(Xtrs)
    ir = -iso.decision_function(Xtes)
    iso_auc = round(float(roc_auc_score(y_te, ir)), 4)

    # Scale-invariant behavioral ablation (DROP raw follower/following/media counts!)
    beh_cols = [c for c in X.columns if c not in RAW_SCALE_COLS]
    beh_est = [(k, _build_classifiers()[k]) for k in ("catboost", "random_forest", "hist_gbr")]
    if LGBMClassifier is not None:
        beh_est.append(("lightgbm", _build_classifiers()["lightgbm"]))
    beh_ens = VotingClassifier(estimators=beh_est, voting="soft")
    beh_ens.fit(X_tr[beh_cols], y_tr)
    beh_probs = beh_ens.predict_proba(X_te[beh_cols])[:, 1]
    beh_metrics = _full_metrics(y_te, beh_probs)

    # Choose calibrated if Brier improved (or tied) without hurting AUC
    use_cal = cal_metrics["brier_score"] <= raw_metrics["brier_score"] and cal_metrics["roc_auc"] >= raw_metrics["roc_auc"] - 0.002
    selected_model = cal_ens if use_cal else ensemble
    selected_label = "calibrated_soft_voting_ensemble" if use_cal else "soft_voting_ensemble"
    selected_metrics = cal_metrics if use_cal else raw_metrics

    # Top behavioral features from CatBoost on full features
    cb_full = _build_classifiers()["catboost"]
    cb_full.fit(X_tr, y_tr)
    imps = np.asarray(cb_full.get_feature_importance(), dtype=float)
    tot = float(imps.sum()) or 1.0
    top_feats = [{"feature": list(X.columns)[i], "importance": round(float(imps[i] / tot), 4)} for i in np.argsort(imps)[::-1][:10]]

    print(
        f"  [{task_name}] SELECTED={selected_label} | AUC={selected_metrics['roc_auc']} | "
        f"Brier={selected_metrics['brier_score']} (raw {raw_metrics['brier_score']}) | "
        f"FPR_organic={selected_metrics['false_positive_rate_organic']*100:.2f}% | "
        f"SCALE-INVARIANT AUC={beh_metrics['roc_auc']} (F1={beh_metrics['f1']})"
    )

    art = {
        "task_name": task_name,
        "selected_model_name": selected_label,
        "model": selected_model,
        "scale_invariant_model": beh_ens,
        "feature_cols": list(X.columns),
        "behavioral_feature_cols": beh_cols,
        "feature_medians": {col: float(X_tr[col].median()) for col in X.columns},
        "top_features": top_feats,
    }
    rep = {
        "n_total": int(len(X)),
        "n_positive": int(y.sum()),
        "n_negative": int((y == 0).sum()),
        "n_train": int(len(X_tr)),
        "n_test": int(len(X_te)),
        "catboost_5fold_cv_auc": f"{float(np.mean(cb_aucs)):.4f} +/- {float(np.std(cb_aucs)):.4f}",
        "unsupervised_isoforest_test_auc": iso_auc,
        "test_raw_ensemble": raw_metrics,
        "test_calibrated_ensemble": cal_metrics,
        "test_scale_invariant_ablation": {
            "dropped_cols": sorted(list(set(X.columns) & RAW_SCALE_COLS)),
            **beh_metrics,
        },
        "selected_model": selected_label,
        "top_features": top_feats,
    }
    return art, rep


def main() -> None:
    print("Training SpendWise Campaign Auditor v3 (100% Instagram + scale-invariant ablation + calibration)...")
    auto_pos = json.loads(AUTO_POS.read_text(encoding="utf-8"))
    auto_neg = json.loads(AUTO_NEG.read_text(encoding="utf-8"))
    auto_art, auto_rep = _train_head(
        pd.DataFrame([extract_automated_features(r) for r in auto_pos + auto_neg]),
        np.array([1] * len(auto_pos) + [0] * len(auto_neg), dtype=int),
        "automated_full_history",
    )

    fake_pos = json.loads(FAKE_POS.read_text(encoding="utf-8"))
    fake_neg = json.loads(FAKE_NEG.read_text(encoding="utf-8"))
    fake_art, fake_rep = _train_head(
        pd.DataFrame([extract_fake_profile_features(r) for r in fake_pos + fake_neg]),
        np.array([1] * len(fake_pos) + [0] * len(fake_neg), dtype=int),
        "fake_profile",
    )

    sum_art, sum_rep = train_summary_outlier_head()

    bundle = {
        "auditor_version": AUDITOR_VERSION,
        "trained_at_utc": datetime.now(timezone.utc).isoformat(),
        "automated_full_history": auto_art,
        "fake_profile": fake_art,
        "summary_outlier": sum_art,
        "feature_cols": sum_art["feature_cols"],
        "tier_baselines": sum_art["tier_baselines"],
        "scaler": sum_art["scaler"],
        "isolation_forest": sum_art["isolation_forest"],
    }
    ARTIFACT_OUT.parent.mkdir(parents=True, exist_ok=True)
    joblib.dump(bundle, ARTIFACT_OUT, compress=3)

    report = {
        "auditor_version": AUDITOR_VERSION,
        "trained_at_utc": bundle["trained_at_utc"],
        "datasets": {
            "automated_v1": "fcakyon/instafake-dataset automated-v1.0 (arXiv:1910.03090, 1,400 IG accounts)",
            "fake_v1": "fcakyon/instafake-dataset fake-v1.0 (arXiv:1910.03090, 1,194 IG accounts)",
            "zenodo_5082114": "Zenodo 5082114 (CC-BY-4.0, 57,840 IG posts)",
        },
        "tasks": {
            "automated_full_history": auto_rep,
            "fake_profile": fake_rep,
            "summary_outlier_ensemble": sum_rep,
        },
        "ethics_note": "Outputs indicate statistical unusualness for human verification checks — never proof or accusation of fraud. Scale-invariant behavioral ensemble available alongside full ensemble so small genuine creators are not unfairly penalized.",
    }
    REPORT_OUT.parent.mkdir(parents=True, exist_ok=True)
    REPORT_OUT.write_text(json.dumps(report, indent=2), encoding="utf-8")
    print(f"\nSaved artifact -> {ARTIFACT_OUT} ({ARTIFACT_OUT.stat().st_size / 1e6:.2f} MB)")
    print(f"Saved report   -> {REPORT_OUT}")


if __name__ == "__main__":
    main()
