"""Data cleaning and chronological splitting for SpendWise datasets.

Produces:
- `ml/data/processed/zenodo_clean.csv` (57,840 rows, ordered by media `id` proxy)
- `ml/data/processed/reels_clean.csv` (1,000 rows, ordered by `date_posted`)
- `ml/reports/clean_summary.json`
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd

DEFAULT_RAW_DIR = Path("ml/data/raw")
DEFAULT_PROCESSED_DIR = Path("ml/data/processed")
DEFAULT_SUMMARY_PATH = Path("ml/reports/clean_summary.json")


def assign_chronological_split(
    n_rows: int, train_frac: float = 0.70, val_frac: float = 0.15
) -> list[str]:
    """Assign 'train', 'val', 'test' labels in strict chronological order."""
    train_end = int(n_rows * train_frac)
    val_end = int(n_rows * (train_frac + val_frac))
    splits = ["train"] * train_end + ["val"] * (val_end - train_end) + ["test"] * (n_rows - val_end)
    return splits


def clean_zenodo(raw_dir: Path, processed_dir: Path) -> dict[str, Any]:
    """Clean Zenodo sponsored/unsponsored posts and assign chronological splits by media ID."""
    sp = pd.read_csv(raw_dir / "sponsored_posts.csv", low_memory=False)
    un = pd.read_csv(raw_dir / "unsponsored_posts.csv", low_memory=False)
    sp["is_sponsored"] = 1
    un["is_sponsored"] = 0
    df = pd.concat([sp, un], ignore_index=True)

    initial_rows = len(df)
    df = df.drop_duplicates(subset=["id"]).copy()

    for col in ["user_id", "user_followers", "likes", "comments", "id"]:
        df[col] = pd.to_numeric(df[col], errors="coerce")

    null_followers_dropped = int(df["user_followers"].isna().sum())
    df = df.dropna(subset=["user_id", "user_followers", "likes", "comments", "id"]).copy()
    df = df[(df["likes"] >= 0) & (df["comments"] >= 0) & (df["user_followers"] >= 0)].copy()

    df["user_id"] = df["user_id"].astype("int64")
    df["id"] = df["id"].astype("int64")

    # Sort chronologically using Instagram media snowflake ID as monotonic time proxy
    df = df.sort_values(["id", "user_id"], kind="mergesort").reset_index(drop=True)
    df["split"] = assign_chronological_split(len(df))

    df["engagement_rate"] = np.where(
        df["user_followers"] > 0,
        (df["likes"] + df["comments"]) / df["user_followers"],
        np.nan,
    )

    processed_dir.mkdir(parents=True, exist_ok=True)
    out_path = processed_dir / "zenodo_clean.csv"
    df.to_csv(out_path, index=False)

    return {
        "output_path": str(out_path),
        "initial_rows": initial_rows,
        "null_followers_dropped": null_followers_dropped,
        "final_rows": int(len(df)),
        "split_counts": df["split"].value_counts().to_dict(),
        "sponsored_counts": df["is_sponsored"].value_counts().to_dict(),
    }


def clean_reels(raw_dir: Path, processed_dir: Path) -> dict[str, Any]:
    """Clean Bright Data Instagram Reels dataset and assign chronological splits by date_posted."""
    df = pd.read_csv(raw_dir / "Instagram - Reels.csv", low_memory=False)
    initial_rows = len(df)

    df = df.drop_duplicates(subset=["post_id"]).copy()
    df["date_posted_utc"] = pd.to_datetime(df["date_posted"], errors="coerce", utc=True)
    df = df.dropna(subset=["date_posted_utc"]).copy()

    for col in ["views", "video_play_count", "likes", "num_comments", "length"]:
        df[col] = pd.to_numeric(df[col], errors="coerce")

    # -1 likes on Instagram indicates hidden likes; never treat as numeric -1 or 0
    hidden_likes_count = int((df["likes"] < 0).sum())
    df["likes_hidden"] = (df["likes"] < 0).astype(int)
    df.loc[df["likes"] < 0, "likes"] = np.nan

    df["is_verified_flag"] = (
        df["is_verified"].map({True: 1, False: 0, "True": 1, "False": 0}).fillna(0).astype(int)
    )
    df["is_paid_partnership_flag"] = (
        df["is_paid_partnership"].map({True: 1, False: 0, "True": 1, "False": 0}).fillna(0).astype(int)
    )

    df = df.sort_values(["date_posted_utc", "post_id"], kind="mergesort").reset_index(drop=True)
    df["split"] = assign_chronological_split(len(df))

    processed_dir.mkdir(parents=True, exist_ok=True)
    out_path = processed_dir / "reels_clean.csv"
    df.to_csv(out_path, index=False)

    return {
        "output_path": str(out_path),
        "initial_rows": initial_rows,
        "final_rows": int(len(df)),
        "hidden_likes_converted_to_nan": hidden_likes_count,
        "split_counts": df["split"].value_counts().to_dict(),
        "date_range": {
            "min": str(df["date_posted_utc"].min()),
            "max": str(df["date_posted_utc"].max()),
        },
    }


def main() -> None:
    parser = argparse.ArgumentParser(description="Clean SpendWise raw datasets.")
    parser.add_argument("--raw-dir", type=Path, default=DEFAULT_RAW_DIR)
    parser.add_argument("--processed-dir", type=Path, default=DEFAULT_PROCESSED_DIR)
    parser.add_argument("--summary-path", type=Path, default=DEFAULT_SUMMARY_PATH)
    args = parser.parse_args()

    summary: dict[str, Any] = {}
    if (args.raw_dir / "sponsored_posts.csv").exists():
        summary["zenodo"] = clean_zenodo(args.raw_dir, args.processed_dir)
    if (args.raw_dir / "Instagram - Reels.csv").exists():
        summary["reels"] = clean_reels(args.raw_dir, args.processed_dir)

    args.summary_path.parent.mkdir(parents=True, exist_ok=True)
    args.summary_path.write_text(json.dumps(summary, indent=2), encoding="utf-8")
    print(json.dumps(summary, indent=2))


if __name__ == "__main__":
    main()
