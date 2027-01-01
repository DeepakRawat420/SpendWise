"""Data audit utility for SpendWise Instagram datasets.

Audits both:
1. Bright Data Instagram Reels CSV (`ml/data/raw/Instagram - Reels.csv`)
2. Zenodo Sponsored & Unsponsored Posts CSVs (`sponsored_posts.csv`, `unsponsored_posts.csv`)

Writes a structured JSON summary report to `ml/reports/data_audit_report.json`.
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path
from typing import Any

import pandas as pd

DEFAULT_RAW_DIR = Path("ml/data/raw")
DEFAULT_REPORT_PATH = Path("ml/reports/data_audit_report.json")


def _safe_series_stats(series: pd.Series) -> dict[str, Any]:
    """Return summary statistics for a numeric series."""
    numeric = pd.to_numeric(series, errors="coerce")
    valid = numeric.dropna()
    if valid.empty:
        return {"valid_count": 0}

    return {
        "valid_count": int(valid.shape[0]),
        "missing_or_non_numeric": int(numeric.isna().sum()),
        "zero_count": int((valid == 0).sum()),
        "negative_count": int((valid < 0).sum()),
        "min": float(valid.min()),
        "p05": float(valid.quantile(0.05)),
        "p25": float(valid.quantile(0.25)),
        "median": float(valid.median()),
        "mean": float(valid.mean()),
        "p75": float(valid.quantile(0.75)),
        "p95": float(valid.quantile(0.95)),
        "p99": float(valid.quantile(0.99)),
        "max": float(valid.max()),
    }


def _columns_summary(df: pd.DataFrame) -> dict[str, Any]:
    n_rows = len(df)
    info: dict[str, Any] = {}
    for col in df.columns:
        s = df[col]
        null_count = int(s.isna().sum())
        info[col] = {
            "dtype": str(s.dtype),
            "null_count": null_count,
            "null_pct": round(null_count / max(n_rows, 1) * 100, 2),
            "nunique": int(s.nunique(dropna=True)),
        }
    return info


def audit_reels(csv_path: Path) -> dict[str, Any]:
    """Audit Bright Data Instagram Reels dataset."""
    df = pd.read_csv(csv_path, low_memory=False)
    vc = df["user_posted"].dropna().value_counts() if "user_posted" in df else pd.Series(dtype=int)

    parsed_ts = pd.to_datetime(df["date_posted"], errors="coerce", utc=True) if "date_posted" in df else pd.Series(dtype="datetime64[ns, UTC]")
    valid_ts = parsed_ts.dropna()

    numeric_cols = [
        "views",
        "video_play_count",
        "likes",
        "num_comments",
        "followers",
        "following",
        "posts_count",
        "length",
    ]
    numeric_stats = {c: _safe_series_stats(df[c]) for c in numeric_cols if c in df.columns}

    v = pd.to_numeric(df.get("views"), errors="coerce")
    p = pd.to_numeric(df.get("video_play_count"), errors="coerce")
    both = pd.DataFrame({"views": v, "video_play_count": p}).dropna()

    return {
        "source_file": str(csv_path),
        "shape": {"rows": int(df.shape[0]), "columns": int(df.shape[1])},
        "columns": _columns_summary(df),
        "duplicates": {
            "exact_row_duplicates": int(df.duplicated().sum()),
            "post_id_duplicates": int(df["post_id"].dropna().duplicated().sum()),
            "shortcode_duplicates": int(df["shortcode"].dropna().duplicated().sum()),
            "url_duplicates": int(df["url"].dropna().duplicated().sum()),
        },
        "creator_stats": {
            "unique_creators": int(vc.shape[0]),
            "creators_with_1_post": int((vc == 1).sum()),
            "creators_with_ge_2_posts": int((vc >= 2).sum()),
            "creators_with_ge_5_posts": int((vc >= 5).sum()),
            "max_posts_single_creator": int(vc.max()) if not vc.empty else 0,
        },
        "timestamp_info": {
            "min_utc": str(valid_ts.min()) if not valid_ts.empty else None,
            "max_utc": str(valid_ts.max()) if not valid_ts.empty else None,
            "has_collection_timestamp": False,
        },
        "views_vs_video_play_count": {
            "both_present": int(len(both)),
            "plays_ge_views_count": int((both["video_play_count"] >= both["views"]).sum()) if not both.empty else 0,
            "pearson_corr": float(both["views"].corr(both["video_play_count"])) if len(both) > 1 else None,
        },
        "numeric_stats": numeric_stats,
        "limitations": [
            "followers, following, posts_count are 100% null.",
            "98.9% of creators have only 1 post; cannot compute reliable per-creator history.",
            "likes contains 60 values equal to -1.0 (hidden likes).",
            "No scrape/collection timestamp; post age at capture time is unknown.",
        ],
    }


def audit_zenodo(sponsored_path: Path, unsponsored_path: Path) -> dict[str, Any]:
    """Audit Zenodo sponsored and unsponsored Instagram posts datasets."""
    sp = pd.read_csv(sponsored_path, low_memory=False)
    un = pd.read_csv(unsponsored_path, low_memory=False)
    sp["is_sponsored"] = 1
    un["is_sponsored"] = 0
    df = pd.concat([sp, un], ignore_index=True)

    vc = df["user_id"].dropna().value_counts()
    numeric_stats = {c: _safe_series_stats(df[c]) for c in ["user_followers", "likes", "comments"]}

    return {
        "source_files": [str(sponsored_path), str(unsponsored_path)],
        "shape": {
            "rows": int(df.shape[0]),
            "sponsored_rows": int(len(sp)),
            "unsponsored_rows": int(len(un)),
            "columns": int(df.shape[1]),
        },
        "columns": _columns_summary(df),
        "duplicates": {
            "exact_row_duplicates": int(df.duplicated().sum()),
            "id_duplicates": int(df["id"].duplicated().sum()),
        },
        "creator_stats": {
            "unique_creators": int(vc.shape[0]),
            "creators_with_1_post": int((vc == 1).sum()),
            "creators_with_ge_2_posts": int((vc >= 2).sum()),
            "creators_with_ge_5_posts": int((vc >= 5).sum()),
            "creators_with_ge_10_posts": int((vc >= 10).sum()),
            "max_posts_single_creator": int(vc.max()) if not vc.empty else 0,
        },
        "numeric_stats": numeric_stats,
        "limitations": [
            "No views or video_play_count column.",
            "No explicit date_posted column; media id serves as monotonic chronological proxy.",
            "No caption, hashtag, or content category columns.",
            "364 rows have null user_followers and 357 rows have 0 user_followers.",
        ],
    }


def run_audit(raw_dir: Path = DEFAULT_RAW_DIR, output_path: Path = DEFAULT_REPORT_PATH) -> dict[str, Any]:
    """Run full audit across all available raw datasets."""
    report: dict[str, Any] = {}
    reels_path = raw_dir / "Instagram - Reels.csv"
    sp_path = raw_dir / "sponsored_posts.csv"
    un_path = raw_dir / "unsponsored_posts.csv"

    if reels_path.exists():
        report["reels"] = audit_reels(reels_path)
    if sp_path.exists() and un_path.exists():
        report["zenodo"] = audit_zenodo(sp_path, un_path)

    output_path.parent.mkdir(parents=True, exist_ok=True)
    output_path.write_text(json.dumps(report, indent=2), encoding="utf-8")
    return report


def main() -> None:
    parser = argparse.ArgumentParser(description="Audit all SpendWise raw datasets.")
    parser.add_argument("--raw-dir", type=Path, default=DEFAULT_RAW_DIR)
    parser.add_argument("--output", type=Path, default=DEFAULT_REPORT_PATH)
    args = parser.parse_args()

    report = run_audit(args.raw_dir, args.output)
    for name, section in report.items():
        print(f"=== {name.upper()} ===")
        print(f"Shape: {section['shape']}")
        print(f"Creator stats: {section['creator_stats']}")
        print(f"Limitations: {section['limitations']}\n")
    print(f"Saved full audit report to {args.output}")


if __name__ == "__main__":
    main()
