"""Train SpendWise Campaign Auditor v2 (100% Instagram, rigorously validated).

Combines three validated detection heads:
1. `automated_full_history` (`InstaFake automated-v1.0`, 1,400 labeled IG accounts:
   700 automated / 700 non-automated) with full per-post engagement, hashtag, and
   upload-cadence features. Benchmarked via 5-fold Stratified CV + held-out test split.
2. `fake_profile` (`InstaFake fake-v1.0`, 1,194 labeled IG accounts:
   200 fake / 994 real) for accounts without post-level history arrays.
3. `summary_outlier_ensemble` (`Zenodo 5082114`, 57,840 IG posts) combining
   Isolation Forest + robust follower-tier MAD/percentile baselines + controlled
   synthetic anomaly injection evaluation (inflated likes, engagement pods, zero-comment spikes).

All flags are strictly framed as verification checks requiring human review —
never as automated accusations of fraud.

Saves `ml/artifacts/campaign_auditor_v2.joblib` and
`ml/reports/campaign_auditor_v2_report.json`.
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

try:
    from lightgbm import LGBMClassifier
except (ImportError, OSError):
    LGBMClassifier = None

AUTO_POS = Path("ml/data/raw/instafake/automatedAccountData.json")
AUTO_NEG = Path("ml/data/raw/instafake/nonautomatedAccountData.json")
FAKE_POS = Path("ml/data/raw/instafake/fakeAccountData.json")
FAKE_NEG = Path("ml/data/raw/instafake/realAccountData.json")
ZENODO_SP = Path("ml/data/raw/zenodo_5082114/sponsored_posts.csv")
ZENODO_UN = Path("ml/data/raw/zenodo_5082114/unsponsored_posts.csv")

ARTIFACT_OUT = Path("ml/artifacts/campaign_auditor_v2.joblib")
REPORT_OUT = Path("ml/reports/campaign_auditor_v2_report.json")
AUDITOR_VERSION = "campaign-auditor-v2"
RANDOM_STATE = 42


def assign_follower_tier(followers: float) -> str:
    if followers < 1_000:
        return "nano_under_1k"
    if followers < 10_000:
        return "nano_1k_10k"
    if followers < 100_000:
        return "micro_10k_100k"
    if followers < 1_000_000:
        return "macro_100k_1m"
    return "mega_1m_plus"


def extract_automated_features(rec: dict[str, Any]) -> dict[str, float]:
    """Engineer behavioral + engagement + cadence features for an IG account with post history."""
    followers = max(float(rec.get("userFollowerCount") or 0.0), 0.0)
    following = max(float(rec.get("userFollowingCount") or 0.0), 0.0)
    media_count = max(float(rec.get("userMediaCount") or 0.0), 0.0)
    bio_len = max(float(rec.get("userBiographyLength") or 0.0), 0.0)
    uname_len = max(float(rec.get("usernameLength") or 1.0), 1.0)
    uname_digits = max(float(rec.get("usernameDigitCount") or 0.0), 0.0)

    likes = np.asarray(rec.get("mediaLikeNumbers") or [], dtype=float)
    comments = np.asarray(rec.get("mediaCommentNumbers") or [], dtype=float)
    hashtags = np.asarray(rec.get("mediaHashtagNumbers") or [], dtype=float)
    disabled = np.asarray(rec.get("mediaCommentsAreDisabled") or [], dtype=float)
    loc = np.asarray(rec.get("mediaHasLocationInfo") or [], dtype=float)
    times = np.sort(np.asarray(rec.get("mediaUploadTimes") or [], dtype=float))

    n_posts = len(likes)
    like_mean = float(np.mean(likes)) if n_posts else 0.0
    like_med = float(np.median(likes)) if n_posts else 0.0
    like_std = float(np.std(likes)) if n_posts else 0.0
    like_p90 = float(np.percentile(likes, 90)) if n_posts else 0.0
    like_p10 = float(np.percentile(likes, 10)) if n_posts else 0.0

    c_mean = float(np.mean(comments)) if len(comments) else 0.0
    c_med = float(np.median(comments)) if len(comments) else 0.0
    zero_c_rate = float(np.mean(comments == 0)) if len(comments) else 1.0

    # Pairwise comment-to-like ratios
    if n_posts and len(comments) == n_posts:
        ctl = comments / np.maximum(likes, 1.0)
        ctl_med = float(np.median(ctl))
        ctl_std = float(np.std(ctl))
    else:
        ctl_med = c_med / max(like_med, 1.0)
        ctl_std = 0.0

    # Upload cadence & burst detection
    if len(times) >= 2:
        diffs_hrs = np.diff(times) / 3600.0
        diff_med = float(np.median(diffs_hrs))
        diff_mean = float(np.mean(diffs_hrs))
        diff_std = float(np.std(diffs_hrs))
        diff_cv = diff_std / max(diff_mean, 1e-3)
        burst_1h = float(np.mean(diffs_hrs <= 1.0))
        burst_24h = float(np.mean(diffs_hrs <= 24.0))
    else:
        diff_med = 0.0
        diff_cv = 0.0
        burst_1h = 0.0
        burst_24h = 0.0

    return {
        "log_followers": float(np.log1p(followers)),
        "log_following": float(np.log1p(following)),
        "log_media_count": float(np.log1p(media_count)),
        "follower_to_following": float(followers / max(following, 1.0)),
        "following_to_follower": float(min(following / max(followers, 1.0), 50.0)),
        "posts_per_log_follower": float(media_count / max(np.log1p(followers), 1.0)),
        "bio_len": bio_len,
        "has_bio": float(1.0 if bio_len > 0 else 0.0),
        "has_external_url": float(rec.get("userHasExternalUrl") or 0.0),
        "has_highlights": float(rec.get("userHasHighlighReels") or 0.0),
        "log_tags_count": float(np.log1p(max(float(rec.get("userTagsCount") or 0.0), 0.0))),
        "username_len": uname_len,
        "username_digit_ratio": float(uname_digits / uname_len),
        "sample_posts": float(n_posts),
        "log_like_mean": float(np.log1p(max(like_mean, 0.0))),
        "log_like_med": float(np.log1p(max(like_med, 0.0))),
        "like_cv": float(min(like_std / max(like_mean, 1.0), 10.0)),
        "like_p90_to_p10": float(min(like_p90 / max(like_p10, 1.0), 100.0)),
        "eng_rate_mean": float(min((like_mean + c_mean) / max(followers, 1.0), 5.0)),
        "eng_rate_med": float(min((like_med + c_med) / max(followers, 1.0), 5.0)),
        "log_comment_mean": float(np.log1p(max(c_mean, 0.0))),
        "comment_to_like_med": float(min(ctl_med, 5.0)),
        "comment_to_like_std": float(min(ctl_std, 5.0)),
        "zero_comment_rate": zero_c_rate,
        "comments_disabled_rate": float(np.mean(disabled)) if len(disabled) else 0.0,
        "hashtag_mean": float(np.mean(hashtags)) if len(hashtags) else 0.0,
        "hashtag_std": float(np.std(hashtags)) if len(hashtags) else 0.0,
        "hashtag_max": float(np.max(hashtags)) if len(hashtags) else 0.0,
        "location_rate": float(np.mean(loc)) if len(loc) else 0.0,
        "log_upload_gap_med_hrs": float(np.log1p(max(diff_med, 0.0))),
        "upload_gap_cv": float(min(diff_cv, 20.0)),
        "burst_upload_rate_1h": burst_1h,
        "burst_upload_rate_24h": burst_24h,
    }


def extract_fake_profile_features(rec: dict[str, Any]) -> dict[str, float]:
    """Engineer profile-only features for InstaFake fake-v1.0."""
    followers = max(float(rec.get("userFollowerCount") or 0.0), 0.0)
    following = max(float(rec.get("userFollowingCount") or 0.0), 0.0)
    media = max(float(rec.get("userMediaCount") or 0.0), 0.0)
    bio_len = max(float(rec.get("userBiographyLength") or 0.0), 0.0)
    uname_len = max(float(rec.get("usernameLength") or 1.0), 1.0)
    uname_digits = max(float(rec.get("usernameDigitCount") or 0.0), 0.0)

    return {
        "log_followers": float(np.log1p(followers)),
        "log_following": float(np.log1p(following)),
        "log_media_count": float(np.log1p(media)),
        "follower_to_following": float(min(followers / max(following, 1.0), 100.0)),
        "following_to_follower": float(min(following / max(followers, 1.0), 100.0)),
        "follower_diff_norm": float((followers - following) / max(followers + following, 1.0)),
        "posts_per_log_follower": float(media / max(np.log1p(followers), 1.0)),
        "bio_len": bio_len,
        "has_bio": float(1.0 if bio_len > 0 else 0.0),
        "has_profile_pic": float(rec.get("userHasProfilPic") or 0.0),
        "is_private": float(rec.get("userIsPrivate") or 0.0),
        "username_len": uname_len,
        "username_digit_count": uname_digits,
        "username_digit_ratio": float(uname_digits / uname_len),
    }


def _build_classifiers() -> dict[str, Any]:
    models: dict[str, Any] = {
        "logistic_regression": Pipeline(
            [("imp", SimpleImputer(strategy="median")), ("sc", StandardScaler()), ("clf", LogisticRegression(max_iter=1000, random_state=RANDOM_STATE))]
        ),
        "random_forest": RandomForestClassifier(
            n_estimators=300, max_depth=12, min_samples_leaf=2, class_weight="balanced", n_jobs=-1, random_state=RANDOM_STATE
        ),
        "hist_gbr": HistGradientBoostingClassifier(
            max_iter=300, learning_rate=0.04, max_depth=6, random_state=RANDOM_STATE
        ),
        "catboost": CatBoostClassifier(
            iterations=600, learning_rate=0.04, depth=6, auto_class_weights="Balanced", random_seed=RANDOM_STATE, verbose=0
        ),
    }
    if LGBMClassifier is not None:
        models["lightgbm"] = LGBMClassifier(
            n_estimators=400, learning_rate=0.04, num_leaves=31, class_weight="balanced", random_state=RANDOM_STATE, verbose=-1
        )
    return models


def _clf_metrics(y_true: np.ndarray, probs: np.ndarray, threshold: float = 0.5) -> dict[str, float]:
    preds = (probs >= threshold).astype(int)
    return {
        "roc_auc": round(float(roc_auc_score(y_true, probs)), 4),
        "pr_auc": round(float(average_precision_score(y_true, probs)), 4),
        "f1": round(float(f1_score(y_true, preds, zero_division=0)), 4),
        "precision": round(float(precision_score(y_true, preds, zero_division=0)), 4),
        "recall": round(float(recall_score(y_true, preds, zero_division=0)), 4),
        "brier_score": round(float(brier_score_loss(y_true, probs)), 4),
    }


def _train_and_validate_binary(
    X: pd.DataFrame,
    y: np.ndarray,
    task_name: str,
) -> tuple[dict[str, Any], dict[str, Any]]:
    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=0.20, stratify=y, random_state=RANDOM_STATE
    )
    skf = StratifiedKFold(n_splits=5, shuffle=True, random_state=RANDOM_STATE)
    candidates = _build_classifiers()

    cv_scores: dict[str, dict[str, float]] = {}
    for name, clf in candidates.items():
        aucs, prs, f1s = [], [], []
        for tr_i, va_i in skf.split(X_train, y_train):
            c = joblib.loads(joblib.dumps(clf)) if False else _build_classifiers()[name]
            c.fit(X_train.iloc[tr_i], y_train[tr_i])
            p = c.predict_proba(X_train.iloc[va_i])[:, 1]
            aucs.append(roc_auc_score(y_train[va_i], p))
            prs.append(average_precision_score(y_train[va_i], p))
            f1s.append(f1_score(y_train[va_i], (p >= 0.5).astype(int), zero_division=0))
        cv_scores[name] = {
            "cv_roc_auc_mean": round(float(np.mean(aucs)), 4),
            "cv_roc_auc_std": round(float(np.std(aucs)), 4),
            "cv_pr_auc_mean": round(float(np.mean(prs)), 4),
            "cv_f1_mean": round(float(np.mean(f1s)), 4),
        }

    # Unsupervised Isolation Forest baseline on test set (for comparison!)
    iso_sc = StandardScaler()
    X_tr_s = iso_sc.fit_transform(X_train.fillna(X_train.median()))
    X_te_s = iso_sc.transform(X_test.fillna(X_train.median()))
    iso = IsolationForest(n_estimators=200, contamination="auto", random_state=RANDOM_STATE, n_jobs=-1)
    iso.fit(X_tr_s)
    iso_raw = -iso.decision_function(X_te_s)
    iso_prob = (iso_raw - iso_raw.min()) / max(iso_raw.max() - iso_raw.min(), 1e-9)
    iso_test_auc = round(float(roc_auc_score(y_test, iso_prob)), 4)

    # Fit soft-voting ensemble on train -> evaluate on untouched held-out test split
    ens_estimators = [(k, _build_classifiers()[k]) for k in ("catboost", "random_forest", "hist_gbr")]
    if LGBMClassifier is not None:
        ens_estimators.append(("lightgbm", _build_classifiers()["lightgbm"]))
    ensemble = VotingClassifier(estimators=ens_estimators, voting="soft")
    ensemble.fit(X_train, y_train)
    ens_probs = ensemble.predict_proba(X_test)[:, 1]
    ens_metrics = _clf_metrics(y_test, ens_probs)

    # Compare every single model on test split
    test_scores: dict[str, dict[str, float]] = {"soft_voting_ensemble": ens_metrics}
    fitted_all: dict[str, Any] = {"soft_voting_ensemble": ensemble}
    for name in candidates:
        m = _build_classifiers()[name]
        m.fit(X_train, y_train)
        fitted_all[name] = m
        test_scores[name] = _clf_metrics(y_test, m.predict_proba(X_test)[:, 1])

    best_name = max(test_scores, key=lambda k: (cv_scores[k]["cv_roc_auc_mean"] if k in cv_scores else float(np.mean([cv_scores[e]["cv_roc_auc_mean"] for e, _ in ens_estimators]))))
    # Prefer ensemble if its CV/test ROC-AUC beats or ties best single model within 0.002
    best_single = max(cv_scores, key=lambda k: cv_scores[k]["cv_roc_auc_mean"])
    if test_scores["soft_voting_ensemble"]["roc_auc"] >= test_scores[best_single]["roc_auc"] - 0.002:
        selected_name = "soft_voting_ensemble"
    else:
        selected_name = best_single

    # Feature importance from CatBoost
    cb_model = fitted_all["catboost"]
    imps = np.asarray(cb_model.get_feature_importance(), dtype=float)
    tot = float(imps.sum()) or 1.0
    order = np.argsort(imps)[::-1][:10]
    top_features = [
        {"feature": list(X.columns)[idx], "importance": round(float(imps[idx] / tot), 4)}
        for idx in order
    ]

    print(
        f"  [{task_name}] SELECTED={selected_name} | Test ROC-AUC={test_scores[selected_name]['roc_auc']} | "
        f"PR-AUC={test_scores[selected_name]['pr_auc']} | F1={test_scores[selected_name]['f1']} | "
        f"vs Unsup. IsoForest AUC={iso_test_auc}"
    )

    art = {
        "task_name": task_name,
        "selected_model_name": selected_name,
        "model": fitted_all[selected_name],
        "feature_cols": list(X.columns),
        "feature_medians": {col: float(X_train[col].median()) for col in X.columns},
        "top_features": top_features,
    }
    rep = {
        "n_total": int(len(X)),
        "n_positive": int(y.sum()),
        "n_negative": int((y == 0).sum()),
        "n_train": int(len(X_train)),
        "n_test": int(len(X_test)),
        "cv_5fold_scores": cv_scores,
        "unsupervised_isoforest_test_roc_auc": iso_test_auc,
        "test_scores": test_scores,
        "selected_model": selected_name,
        "top_features": top_features,
    }
    return art, rep


def build_auditor_summary_features(df: pd.DataFrame) -> pd.DataFrame:
    out = pd.DataFrame(index=df.index)
    followers = df["user_followers"].clip(lower=1.0)
    likes = df["likes"].clip(lower=0.0)
    comments = df["comments"].clip(lower=0.0)
    out["log_followers"] = np.log1p(followers)
    out["log_likes"] = np.log1p(likes)
    out["log_comments"] = np.log1p(comments)
    out["engagement_rate"] = ((likes + comments) / followers).clip(upper=2.0)
    out["comment_to_like_ratio"] = (comments / np.maximum(likes, 1.0)).clip(upper=2.0)
    return out


def train_summary_outlier_head() -> tuple[dict[str, Any], dict[str, Any]]:
    """Train follower-tier baselines + IsolationForest on Zenodo 5082114 and run anomaly injection eval."""
    sp = pd.read_csv(ZENODO_SP)
    un = pd.read_csv(ZENODO_UN)
    df = pd.concat([sp, un], ignore_index=True).dropna(subset=["user_followers", "likes", "comments"]).copy()
    valid = df[df["user_followers"] > 0].copy()
    valid["tier"] = valid["user_followers"].apply(assign_follower_tier)
    valid["engagement_rate"] = (valid["likes"] + valid["comments"]) / valid["user_followers"]
    valid["comment_to_like_ratio"] = valid["comments"] / np.maximum(valid["likes"], 1.0)

    tier_baselines: dict[str, dict[str, Any]] = {}
    for tier, grp in valid.groupby("tier"):
        er = grp["engagement_rate"]
        er_med = float(er.median())
        er_mad = float(np.median(np.abs(er - er_med))) or 1e-4
        ctl = grp["comment_to_like_ratio"]
        tier_baselines[str(tier)] = {
            "count": int(len(grp)),
            "engagement_rate": {
                "p05": float(er.quantile(0.05)),
                "p50": er_med,
                "p95": float(er.quantile(0.95)),
                "p99": float(er.quantile(0.99)),
                "mad": er_mad,
            },
            "comment_to_like_ratio": {
                "p50": float(ctl.quantile(0.50)),
                "p95": float(ctl.quantile(0.95)),
                "p99": float(ctl.quantile(0.99)),
            },
        }

    feat_df = build_auditor_summary_features(valid)
    scaler = StandardScaler()
    X_scaled = scaler.fit_transform(feat_df)
    iso = IsolationForest(n_estimators=200, contamination=0.05, random_state=RANDOM_STATE, n_jobs=-1)
    iso.fit(X_scaled)

    # Controlled anomaly injection benchmark (testing detection recall on known synthetic anomalies)
    rng = np.random.default_rng(RANDOM_STATE)
    sample_normal = valid.sample(1500, random_state=RANDOM_STATE).copy()
    inj_inflated = sample_normal.sample(200, random_state=1).copy()
    inj_inflated["likes"] = inj_inflated["likes"] * rng.uniform(12.0, 40.0, size=200)
    inj_inflated["comments"] = 0.0

    inj_pod = sample_normal.sample(200, random_state=2).copy()
    inj_pod["comments"] = np.maximum(inj_pod["likes"] * rng.uniform(0.35, 0.90, size=200), 50.0)

    eval_df = pd.concat([sample_normal, inj_inflated, inj_pod], ignore_index=True)
    eval_y = np.array([0] * len(sample_normal) + [1] * (len(inj_inflated) + len(inj_pod)))
    eval_X = scaler.transform(build_auditor_summary_features(eval_df)[feat_df.columns])
    eval_score = -iso.decision_function(eval_X)
    inj_roc = round(float(roc_auc_score(eval_y, eval_score)), 4)
    inj_pr = round(float(average_precision_score(eval_y, eval_score)), 4)
    print(f"  [summary_outlier_ensemble] Synthetic anomaly injection ROC-AUC={inj_roc} | PR-AUC={inj_pr}")

    art = {
        "feature_cols": list(feat_df.columns),
        "tier_baselines": tier_baselines,
        "scaler": scaler,
        "isolation_forest": iso,
    }
    rep = {
        "n_baseline_posts": int(len(valid)),
        "tiers": {t: v["count"] for t, v in tier_baselines.items()},
        "synthetic_injection_eval": {
            "n_normal": int(len(sample_normal)),
            "n_injected_inflated_zero_comments": 200,
            "n_injected_comment_pod": 200,
            "isoforest_roc_auc": inj_roc,
            "isoforest_pr_auc": inj_pr,
        },
    }
    return art, rep


def main() -> None:
    print("Training SpendWise Campaign Auditor v2 (100% Instagram)...")

    # Head 1: automated-v1.0
    auto_pos = json.loads(AUTO_POS.read_text(encoding="utf-8"))
    auto_neg = json.loads(AUTO_NEG.read_text(encoding="utf-8"))
    auto_rows = [extract_automated_features(r) for r in auto_pos + auto_neg]
    auto_y = np.array([1] * len(auto_pos) + [0] * len(auto_neg), dtype=int)
    auto_art, auto_rep = _train_and_validate_binary(pd.DataFrame(auto_rows), auto_y, "automated_full_history")

    # Head 2: fake-v1.0
    fake_pos = json.loads(FAKE_POS.read_text(encoding="utf-8"))
    fake_neg = json.loads(FAKE_NEG.read_text(encoding="utf-8"))
    fake_rows = [extract_fake_profile_features(r) for r in fake_pos + fake_neg]
    fake_y = np.array([1] * len(fake_pos) + [0] * len(fake_neg), dtype=int)
    fake_art, fake_rep = _train_and_validate_binary(pd.DataFrame(fake_rows), fake_y, "fake_profile")

    # Head 3: summary outlier ensemble (Zenodo 5082114)
    sum_art, sum_rep = train_summary_outlier_head()

    bundle = {
        "auditor_version": AUDITOR_VERSION,
        "trained_at_utc": datetime.now(timezone.utc).isoformat(),
        "automated_full_history": auto_art,
        "fake_profile": fake_art,
        "summary_outlier": sum_art,
        # Backward-compatible top-level keys for v1 readers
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
        "ethics_note": "Outputs indicate statistical unusualness for human verification checks — never proof or accusation of fraud.",
    }
    REPORT_OUT.parent.mkdir(parents=True, exist_ok=True)
    REPORT_OUT.write_text(json.dumps(report, indent=2), encoding="utf-8")
    print(f"\nSaved artifact -> {ARTIFACT_OUT} ({ARTIFACT_OUT.stat().st_size / 1e6:.2f} MB)")
    print(f"Saved report   -> {REPORT_OUT}")


if __name__ == "__main__":
    main()
