"""Stream `ml/data/raw/json_files.zip` and extract Zenodo-matched timestamped posts.

Matches `owner.id` in the 1.6M JSON archive against `user_id` in
`ml/data/processed/zenodo_clean.csv` to attach `user_followers`, and writes
a compact tabular CSV (`ml/data/processed/json_zenodo_matched.csv`).
"""

from __future__ import annotations

import argparse
import csv
import json
import re
import zipfile
from pathlib import Path
from typing import Any

import pandas as pd

DEFAULT_ZIP_PATH = Path("ml/data/raw/json_files.zip")
DEFAULT_ZENODO_PATH = Path("ml/data/processed/zenodo_clean.csv")
DEFAULT_OUTPUT_PATH = Path("ml/data/processed/json_zenodo_matched.csv")

HASHTAG_RE = re.compile(r"#\w+")
MENTION_RE = re.compile(r"@\w+")


def load_zenodo_followers(zenodo_path: Path) -> dict[str, float]:
    """Build user_id -> median user_followers lookup from cleaned Zenodo data."""
    df = pd.read_csv(zenodo_path, usecols=["user_id", "user_followers"])
    grouped = df.groupby("user_id")["user_followers"].median()
    return {str(uid): float(f) for uid, f in grouped.items()}


def extract_matched_posts(
    zip_path: Path = DEFAULT_ZIP_PATH,
    zenodo_path: Path = DEFAULT_ZENODO_PATH,
    output_path: Path = DEFAULT_OUTPUT_PATH,
) -> dict[str, Any]:
    """Stream zip archive once and write matched posts to CSV."""
    followers_map = load_zenodo_followers(zenodo_path)
    output_path.parent.mkdir(parents=True, exist_ok=True)

    fieldnames = [
        "post_id",
        "user_id",
        "user_followers",
        "taken_at_timestamp",
        "typename",
        "is_ad",
        "comments_disabled",
        "likes",
        "comments",
        "caption_char_len",
        "caption_word_count",
        "hashtag_count",
        "mention_count",
        "tagged_user_count",
    ]

    total_scanned = 0
    matched_count = 0
    parse_errors = 0

    with (
        zipfile.ZipFile(zip_path) as zf,
        output_path.open("w", newline="", encoding="utf-8") as out_f,
    ):
        writer = csv.DictWriter(out_f, fieldnames=fieldnames)
        writer.writeheader()

        for info in zf.infolist():
            if info.is_dir() or not info.filename.endswith(".json"):
                continue
            total_scanned += 1
            try:
                with zf.open(info) as f:
                    d = json.load(f)
            except Exception:
                parse_errors += 1
                continue

            owner_id = str((d.get("owner") or {}).get("id", ""))
            if owner_id not in followers_map:
                continue

            ts = d.get("taken_at_timestamp")
            likes = (d.get("edge_media_preview_like") or {}).get("count")
            comments = (d.get("edge_media_to_comment") or {}).get("count")
            if ts is None or likes is None or comments is None:
                continue

            edges = (d.get("edge_media_to_caption") or {}).get("edges") or []
            caption = ""
            if edges and isinstance(edges[0], dict):
                caption = str((edges[0].get("node") or {}).get("text") or "")

            tagged_edges = (d.get("edge_media_to_tagged_user") or {}).get("edges") or []

            writer.writerow(
                {
                    "post_id": str(d.get("id", "")),
                    "user_id": owner_id,
                    "user_followers": followers_map[owner_id],
                    "taken_at_timestamp": int(ts),
                    "typename": str(d.get("__typename") or "GraphImage"),
                    "is_ad": int(bool(d.get("is_ad"))),
                    "comments_disabled": int(bool(d.get("comments_disabled"))),
                    "likes": max(int(likes), 0),
                    "comments": max(int(comments), 0),
                    "caption_char_len": len(caption),
                    "caption_word_count": len(caption.split()),
                    "hashtag_count": len(HASHTAG_RE.findall(caption)),
                    "mention_count": len(MENTION_RE.findall(caption)),
                    "tagged_user_count": len(tagged_edges),
                }
            )
            matched_count += 1

    return {
        "total_scanned": total_scanned,
        "matched_count": matched_count,
        "parse_errors": parse_errors,
        "output_path": str(output_path),
    }


def main() -> None:
    parser = argparse.ArgumentParser(description="Extract Zenodo-matched posts from json_files.zip.")
    parser.add_argument("--zip-path", type=Path, default=DEFAULT_ZIP_PATH)
    parser.add_argument("--zenodo-path", type=Path, default=DEFAULT_ZENODO_PATH)
    parser.add_argument("--output-path", type=Path, default=DEFAULT_OUTPUT_PATH)
    args = parser.parse_args()

    summary = extract_matched_posts(args.zip_path, args.zenodo_path, args.output_path)
    print(json.dumps(summary, indent=2))


if __name__ == "__main__":
    main()
