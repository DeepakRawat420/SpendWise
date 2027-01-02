"""Agent 3: Campaign Auditor v2 for SpendWise (100% Instagram).

Combines three validated detection heads from `ml/artifacts/campaign_auditor_v2.joblib`:
1. `automated_full_history` (`InstaFake automated-v1.0`, ROC-AUC 0.9914): Soft-voting
   ensemble (CatBoost + LightGBM + RandomForest + HistGBR) used when per-post arrays
   (`mediaLikeNumbers`, `mediaCommentNumbers`, `mediaUploadTimes`, etc.) are provided.
2. `fake_profile` (`InstaFake fake-v1.0`, ROC-AUC 0.9943): Soft-voting ensemble used
   when profile metadata (`following_count`, `bio_length`, `has_profile_pic`, etc.) is provided.
3. `summary_outlier` (`Zenodo 5082114`, 57,840 IG posts): Isolation Forest + robust
   follower-tier percentile/MAD checks used for summary-stat candidates.

Every flag is strictly framed as a statistical verification check for human review —
never as an accusation of fraud.
"""

from __future__ import annotations

from functools import lru_cache
from pathlib import Path
from typing import Any

import joblib
import numpy as np
import pandas as pd

from ml.src.train_auditor_v2 import (
    assign_follower_tier,
    build_auditor_summary_features,
    extract_automated_features,
    extract_fake_profile_features,
)

DEFAULT_AUDITOR_V2_ARTIFACT = Path("ml/artifacts/campaign_auditor_v3.joblib")
DEFAULT_AUDITOR_V1_ARTIFACT = Path("ml/artifacts/campaign_auditor_v2.joblib")


@lru_cache(maxsize=2)
def load_auditor_bundle(artifact_path: str = str(DEFAULT_AUDITOR_V2_ARTIFACT)) -> dict[str, Any]:
    path = Path(artifact_path)
    if not path.exists():
        fallback = DEFAULT_AUDITOR_V1_ARTIFACT
        if fallback.exists():
            return joblib.load(fallback)
        raise FileNotFoundError(
            f"Auditor artifact not found at '{path}'. Run ml/src/train_auditor_v2.py first."
        )
    return joblib.load(path)


def audit_creator(
    creator: dict[str, Any],
    artifact_path: Path = DEFAULT_AUDITOR_V2_ARTIFACT,
) -> dict[str, Any]:
    """Audit a single Instagram creator's engagement quality, automation patterns, and brand safety."""
    followers = creator.get("followers") if creator.get("followers") is not None else creator.get("userFollowerCount")
    avg_likes = creator.get("historical_avg_likes")
    avg_comments = creator.get("historical_avg_comments")

    has_full_history = bool(creator.get("mediaLikeNumbers"))
    has_profile_meta = any(
        k in creator for k in ("userFollowingCount", "following_count", "usernameDigitCount", "userHasProfilPic")
    )

    if followers is None or float(followers) <= 0:
        if not has_full_history:
            return {
                "auditor_version": "campaign-auditor-v2",
                "status": "insufficient_data",
                "risk_level": "unknown",
                "requires_human_review": True,
                "anomaly_score": None,
                "automated_review_prob": None,
                "fake_profile_review_prob": None,
                "follower_tier": None,
                "evidence": ["Valid positive follower count is required to audit engagement ratios."],
                "limitations": ["Missing or zero follower count prevented baseline comparison."],
            }

    bundle = load_auditor_bundle(str(artifact_path))
    version = bundle.get("auditor_version", "campaign-auditor-v1")
    evidence: list[str] = []
    auto_prob: float | None = None
    fake_prob: float | None = None
    iso_score: float | None = None
    tier: str | None = None
    eng_rate: float | None = None
    tier_median_er: float | None = None

    # Head 1: Full post-history automated pattern ensemble (+ scale-invariant behavioral check)
    auto_beh_prob: float | None = None
    if has_full_history and "automated_full_history" in bundle:
        head = bundle["automated_full_history"]
        feats = extract_automated_features(creator)
        row = pd.DataFrame([{c: feats.get(c, head["feature_medians"].get(c, 0.0)) for c in head["feature_cols"]}])
        auto_prob = float(head["model"].predict_proba(row)[0, 1])
        if "scale_invariant_model" in head and "behavioral_feature_cols" in head:
            bcols = head["behavioral_feature_cols"]
            auto_beh_prob = float(head["scale_invariant_model"].predict_proba(row[bcols])[0, 1])
        if auto_prob >= 0.70:
            evidence.append(
                f"Automated-activity pattern check flagged for review (model score={auto_prob:.3f} >= 0.70)."
            )
        elif auto_prob >= 0.45:
            evidence.append(
                f"Borderline automated-activity signal warrants verification (model score={auto_prob:.3f})."
            )

    # Head 2: Profile-level fake-account pattern ensemble
    if has_profile_meta and "fake_profile" in bundle:
        head = bundle["fake_profile"]
        norm_rec = {
            "userFollowerCount": followers or 0.0,
            "userFollowingCount": creator.get("userFollowingCount", creator.get("following_count", 0.0)),
            "userMediaCount": creator.get("userMediaCount", creator.get("prior_post_count", 0.0)),
            "userBiographyLength": creator.get("userBiographyLength", len(str(creator.get("bio") or ""))),
            "userHasProfilPic": creator.get("userHasProfilPic", 1),
            "userIsPrivate": creator.get("userIsPrivate", 0),
            "usernameLength": creator.get("usernameLength", 10),
            "usernameDigitCount": creator.get("usernameDigitCount", 0),
        }
        feats = extract_fake_profile_features(norm_rec)
        row = pd.DataFrame([{c: feats.get(c, head["feature_medians"].get(c, 0.0)) for c in head["feature_cols"]}])
        fake_prob = float(head["model"].predict_proba(row)[0, 1])
        if fake_prob >= 0.70:
            evidence.append(
                f"Profile metadata pattern check flagged for review (model score={fake_prob:.3f} >= 0.70)."
            )
        elif fake_prob >= 0.45:
            evidence.append(
                f"Borderline profile metadata signal warrants verification (model score={fake_prob:.3f})."
            )

    # Head 3: Summary engagement-tier + Isolation Forest + robust MAD check
    if followers is not None and float(followers) > 0 and avg_likes is not None:
        followers_f = float(followers)
        likes_f = float(avg_likes)
        comments_f = float(avg_comments) if avg_comments is not None else 0.0
        tier = assign_follower_tier(followers_f)
        baseline = bundle["tier_baselines"][tier]
        tier_median_er = float(baseline["engagement_rate"]["p50"])
        eng_rate = (likes_f + comments_f) / followers_f
        c_to_l = comments_f / max(likes_f, 1.0)

        row_df = pd.DataFrame([{"user_followers": followers_f, "likes": likes_f, "comments": comments_f}])
        feat_df = build_auditor_summary_features(row_df)[bundle["feature_cols"]]
        X_scaled = bundle["scaler"].transform(feat_df)
        iso_pred = int(bundle["isolation_forest"].predict(X_scaled)[0])
        iso_score = float(bundle["isolation_forest"].decision_function(X_scaled)[0])

        if eng_rate > baseline["engagement_rate"]["p99"]:
            evidence.append(
                f"Unusual engagement pattern detected: engagement rate ({eng_rate:.4f}) exceeds "
                f"99th percentile ({baseline['engagement_rate']['p99']:.4f}) for tier '{tier}'."
            )
        elif followers_f >= 1_000 and eng_rate < baseline["engagement_rate"]["p05"]:
            evidence.append(
                f"Potential engagement-quality concern: engagement rate ({eng_rate:.4f}) is below "
                f"5th percentile ({baseline['engagement_rate']['p05']:.4f}) for tier '{tier}'."
            )

        if c_to_l > baseline["comment_to_like_ratio"]["p99"]:
            evidence.append(
                f"Unusual engagement pattern detected: comment-to-like ratio ({c_to_l:.4f}) exceeds "
                f"99th percentile ({baseline['comment_to_like_ratio']['p99']:.4f}) for tier '{tier}'."
            )

        if likes_f >= 500 and comments_f == 0:
            evidence.append(
                "Potential engagement-quality concern: zero comments observed despite >=500 average likes."
            )

        if iso_pred == -1:
            evidence.append(
                f"Multivariate outlier flagged by Isolation Forest (decision_function={iso_score:.4f})."
            )
    elif not has_full_history and not has_profile_meta:
        return {
            "auditor_version": version,
            "status": "insufficient_data",
            "risk_level": "unknown",
            "requires_human_review": True,
            "anomaly_score": None,
            "automated_review_prob": None,
            "fake_profile_review_prob": None,
            "follower_tier": assign_follower_tier(float(followers)) if followers else None,
            "evidence": ["Historical likes not provided; cannot evaluate engagement quality."],
            "limitations": ["Engagement history is required for statistical and ML checks."],
        }

    # Brand-suitability keyword check (hard-review / safety guardrail)
    text = " ".join(
        str(creator.get(k) or "") for k in ("niche", "category", "recent_caption", "bio")
    ).lower()
    flagged_terms = [
        t for t in (
            "gambling", "betting", "fantasy league", "real money gaming",
            "crypto scam", "nsfw", "tobacco", "vaping", "adult content",
            "miracle weight loss", "instant loan", "guaranteed returns",
        )
        if t in text
    ]
    brand_safety_hit = len(flagged_terms) > 0
    if brand_safety_hit:
        evidence.append(
            f"Brand-suitability check flagged terms for review: {', '.join(flagged_terms)}."
        )

    high_ml_flag = (auto_prob is not None and auto_prob >= 0.70) or (fake_prob is not None and fake_prob >= 0.70)
    if brand_safety_hit or high_ml_flag or len(evidence) >= 2:
        risk_level = "elevated"
        requires_review = True
        status = "potential_concern"
    elif len(evidence) == 1:
        risk_level = "moderate"
        requires_review = True
        status = "review_recommended"
    else:
        risk_level = "low"
        requires_review = False
        status = "normal"
        if eng_rate is not None and tier_median_er is not None and tier is not None:
            evidence.append(
                f"Engagement rate ({eng_rate:.4f}) falls within normal range for tier '{tier}' "
                f"(median {tier_median_er:.4f})."
            )
        else:
            evidence.append("Account signals fall within normal reference ranges.")

    return {
        "auditor_version": version,
        "status": status,
        "risk_level": risk_level,
        "requires_human_review": requires_review,
        "anomaly_score": round(iso_score, 4) if iso_score is not None else None,
        "automated_review_prob": round(auto_prob, 4) if auto_prob is not None else None,
        "automated_scale_invariant_prob": round(auto_beh_prob, 4) if auto_beh_prob is not None else None,
        "fake_profile_review_prob": round(fake_prob, 4) if fake_prob is not None else None,
        "follower_tier": tier,
        "observed_engagement_rate": round(eng_rate, 6) if eng_rate is not None else None,
        "tier_median_engagement_rate": round(tier_median_er, 6) if tier_median_er is not None else None,
        "evidence": evidence,
        "limitations": [
            "All flags indicate statistical unusualness for human verification checks, never accusations or proof of fraud.",
            "InstaFake supervised heads reflect 2018-2019 Instagram API profile distributions; pair with tier baselines and manual review.",
            "Zenodo 5082114 follower-tier baselines do not control for post age or format.",
        ],
    }
