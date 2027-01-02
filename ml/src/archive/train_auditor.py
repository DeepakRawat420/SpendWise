"""Train empirical engagement baselines and Isolation Forest for Campaign Auditor.

Uses `ml/data/processed/zenodo_clean.csv` (57,840 posts) to compute
follower-tier engagement percentiles and fit an Isolation Forest anomaly detector.
Saves artifact to `ml/artifacts/campaign_auditor_v1.joblib`.
"""

from __future__ import annotations

import argparse
from pathlib import Path
from typing import Any

import joblib
import numpy as np
import pandas as pd
from sklearn.ensemble import IsolationForest
from sklearn.preprocessing import StandardScaler

DEFAULT_ZENODO_CLEAN = Path("ml/data/processed/zenodo_clean.csv")
DEFAULT_ARTIFACT_PATH = Path("ml/artifacts/campaign_auditor_v1.joblib")
AUDITOR_VERSION = "campaign-auditor-v1"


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


def build_auditor_features(df: pd.DataFrame) -> pd.DataFrame:
    """Compute multivariate engagement features for anomaly detection."""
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


def train_auditor(
    zenodo_path: Path = DEFAULT_ZENODO_CLEAN,
    artifact_path: Path = DEFAULT_ARTIFACT_PATH,
) -> dict[str, Any]:
    """Fit tier baselines and Isolation Forest on cleaned Zenodo posts."""
    df = pd.read_csv(zenodo_path, low_memory=False)
    valid = df[df["user_followers"] > 0].copy()
    valid["tier"] = valid["user_followers"].apply(assign_follower_tier)
    valid["comment_to_like_ratio"] = valid["comments"] / np.maximum(valid["likes"], 1.0)

    tier_baselines: dict[str, dict[str, dict[str, float]]] = {}
    for tier, grp in valid.groupby("tier"):
        tier_baselines[str(tier)] = {
            "count": int(len(grp)),
            "engagement_rate": {
                "p05": float(grp["engagement_rate"].quantile(0.05)),
                "p50": float(grp["engagement_rate"].quantile(0.50)),
                "p95": float(grp["engagement_rate"].quantile(0.95)),
                "p99": float(grp["engagement_rate"].quantile(0.99)),
            },
            "comment_to_like_ratio": {
                "p50": float(grp["comment_to_like_ratio"].quantile(0.50)),
                "p95": float(grp["comment_to_like_ratio"].quantile(0.95)),
                "p99": float(grp["comment_to_like_ratio"].quantile(0.99)),
            },
        }

    feat_df = build_auditor_features(valid)
    scaler = StandardScaler()
    X_scaled = scaler.fit_transform(feat_df)

    iso = IsolationForest(
        n_estimators=150,
        contamination=0.05,
        random_state=42,
        n_jobs=-1,
    )
    iso.fit(X_scaled)

    bundle = {
        "auditor_version": AUDITOR_VERSION,
        "feature_cols": list(feat_df.columns),
        "tier_baselines": tier_baselines,
        "scaler": scaler,
        "isolation_forest": iso,
    }
    artifact_path.parent.mkdir(parents=True, exist_ok=True)
    joblib.dump(bundle, artifact_path)
    return bundle


def main() -> None:
    parser = argparse.ArgumentParser(description="Train SpendWise Campaign Auditor.")
    parser.add_argument("--input", type=Path, default=DEFAULT_ZENODO_CLEAN)
    parser.add_argument("--output", type=Path, default=DEFAULT_ARTIFACT_PATH)
    args = parser.parse_args()

    bundle = train_auditor(args.input, args.output)
    print(f"Saved {bundle['auditor_version']} to {args.output}")
    for tier, stats in bundle["tier_baselines"].items():
        print(f"  {tier:16s} | n={stats['count']:5d} | eng_p50={stats['engagement_rate']['p50']:.4f} | eng_p99={stats['engagement_rate']['p99']:.4f}")


if __name__ == "__main__":
    main()
