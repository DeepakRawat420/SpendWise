"""Agent 3: Campaign Auditor for SpendWise.

Analyses creator engagement patterns against empirical follower-tier baselines
and an Isolation Forest model. Flags unusual patterns for human review with
explicit evidence and limitations — never claiming fraud automatically.
"""

from __future__ import annotations

from functools import lru_cache
from pathlib import Path
from typing import Any

import joblib
import numpy as np
import pandas as pd

from ml.src.train_auditor import assign_follower_tier, build_auditor_features

DEFAULT_AUDITOR_ARTIFACT = Path("ml/artifacts/campaign_auditor_v1.joblib")


@lru_cache(maxsize=2)
def load_auditor_bundle(artifact_path: str = str(DEFAULT_AUDITOR_ARTIFACT)) -> dict[str, Any]:
    path = Path(artifact_path)
    if not path.exists():
        raise FileNotFoundError(
            f"Auditor artifact not found at '{path}'. Run ml/src/train_auditor.py first."
        )
    return joblib.load(path)


def audit_creator(
    creator: dict[str, Any],
    artifact_path: Path = DEFAULT_AUDITOR_ARTIFACT,
) -> dict[str, Any]:
    """Audit a single creator's engagement quality and brand-safety signals."""
    followers = creator.get("followers")
    avg_likes = creator.get("historical_avg_likes")
    avg_comments = creator.get("historical_avg_comments")

    if followers is None or float(followers) <= 0:
        return {
            "auditor_version": "campaign-auditor-v1",
            "status": "insufficient_data",
            "risk_level": "unknown",
            "requires_human_review": True,
            "anomaly_score": None,
            "follower_tier": None,
            "evidence": ["Valid positive follower count is required to audit engagement ratios."],
            "limitations": ["Missing or zero follower count prevented baseline comparison."],
        }

    followers_f = float(followers)
    likes_f = float(avg_likes) if avg_likes is not None else None
    comments_f = float(avg_comments) if avg_comments is not None else 0.0

    if likes_f is None:
        return {
            "auditor_version": "campaign-auditor-v1",
            "status": "insufficient_data",
            "risk_level": "unknown",
            "requires_human_review": True,
            "anomaly_score": None,
            "follower_tier": assign_follower_tier(followers_f),
            "evidence": ["Historical likes not provided; cannot evaluate engagement quality."],
            "limitations": ["Engagement history is required for statistical and Isolation Forest checks."],
        }

    bundle = load_auditor_bundle(str(artifact_path))
    tier = assign_follower_tier(followers_f)
    baseline = bundle["tier_baselines"][tier]

    eng_rate = (likes_f + comments_f) / followers_f
    c_to_l = comments_f / max(likes_f, 1.0)

    row_df = pd.DataFrame(
        [{"user_followers": followers_f, "likes": likes_f, "comments": comments_f}]
    )
    feat_df = build_auditor_features(row_df)[bundle["feature_cols"]]
    X_scaled = bundle["scaler"].transform(feat_df)
    iso_pred = int(bundle["isolation_forest"].predict(X_scaled)[0])  # -1 = outlier, 1 = normal
    iso_score = float(bundle["isolation_forest"].decision_function(X_scaled)[0])

    evidence: list[str] = []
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

    # Brand-suitability keyword check if caption/bio/niche text is provided
    text = " ".join(
        str(creator.get(k) or "") for k in ("niche", "category", "recent_caption", "bio")
    ).lower()
    flagged_terms = [t for t in ("gambling", "betting", "crypto scam", "nsfw", "tobacco") if t in text]
    if flagged_terms:
        evidence.append(
            f"Brand-suitability check flagged terms for review: {', '.join(flagged_terms)}."
        )

    if len(evidence) >= 2:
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
        evidence.append(
            f"Engagement rate ({eng_rate:.4f}) falls within normal range for tier '{tier}' "
            f"(median {baseline['engagement_rate']['p50']:.4f})."
        )

    return {
        "auditor_version": bundle["auditor_version"],
        "status": status,
        "risk_level": risk_level,
        "requires_human_review": requires_review,
        "anomaly_score": round(iso_score, 4),
        "follower_tier": tier,
        "observed_engagement_rate": round(eng_rate, 6),
        "tier_median_engagement_rate": round(baseline["engagement_rate"]["p50"], 6),
        "evidence": evidence,
        "limitations": [
            "Anomaly scores indicate statistical unusualness, not proof of fraudulent activity.",
            "Baselines are derived from the Zenodo Instagram snapshot and do not account for content format or post age.",
        ],
    }
