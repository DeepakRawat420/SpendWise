"""Server-side masked candidate creator pool & conversational goal parser."""

from __future__ import annotations

import re
from functools import lru_cache
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd

REELS_CLEAN_PATH = Path("ml/data/processed/reels_clean.csv")
SIMULATED_CATALOG_PATH = Path("ml/data/raw/simulated_indian_creators.csv")

PRICE_PRESETS: dict[str, dict[str, Any]] = {
    "standard": {"label": "Standard Market Preset (Simulated)", "multiplier": 1.0},
    "lean": {"label": "Lean / Micro-First Preset (-25%, Simulated)", "multiplier": 0.75},
    "premium": {"label": "Peak Season Preset (+30%, Simulated)", "multiplier": 1.30},
}


def _mask_label(index: int) -> str:
    """Return neutral masked label: Creator A, Creator B, ..., Creator Z, Creator AA..."""
    letters = "ABCDEFGHIJKLMNOPQRSTUVWXYZ"
    if index < 26:
        return f"Creator {letters[index]}"
    first = letters[(index // 26) - 1]
    second = letters[index % 26]
    return f"Creator {first}{second}"


def parse_goal_prompt(
    goal_text: str,
    pushback_text: str | None = None,
    base_campaign: dict[str, Any] | None = None,
) -> dict[str, Any]:
    """Parse conversational campaign goal and optional pushback into structured campaign params."""
    combined = f"{goal_text or ''} {pushback_text or ''}".strip()
    lower = combined.lower()

    campaign = dict(base_campaign or {})
    campaign.setdefault("category", "skincare sunscreen")
    campaign.setdefault("objective", "conversions")
    campaign.setdefault("target_audience", "general Indian audience")
    campaign.setdefault("location", "India")
    campaign.setdefault("budget", 1_000_000.0)
    campaign.setdefault("max_creator_share", 0.35)

    # Parse budget from pushback first if present, else from goal_text
    for text_src in [pushback_text or "", goal_text or ""]:
        t = text_src.lower()
        lakh_match = re.search(r"(?:₹|rs\.?|inr)?\s*(\d+(?:\.\d+)?)\s*(?:lakh|lac|l)\b", t)
        crore_match = re.search(r"(?:₹|rs\.?|inr)?\s*(\d+(?:\.\d+)?)\s*(?:crore|cr)\b", t)
        k_match = re.search(r"(?:₹|rs\.?|inr)?\s*(\d+(?:\.\d+)?)\s*k\b", t)
        num_match = re.search(r"(?:₹|rs\.?|inr)\s*([\d,]+(?:\.\d+)?)", t)

        if crore_match:
            campaign["budget"] = float(crore_match.group(1)) * 10_000_000.0
            break
        if lakh_match:
            campaign["budget"] = float(lakh_match.group(1)) * 100_000.0
            break
        if k_match:
            campaign["budget"] = float(k_match.group(1)) * 1_000.0
            break
        if num_match:
            val = float(num_match.group(1).replace(",", ""))
            if val > 0:
                campaign["budget"] = val
                break

    # Max share override from text (e.g., "cap at 40%" or "max share 0.3")
    share_pct = re.search(r"(?:cap|share|max)\s*(?:at|to|=)?\s*(\d{1,2})\s*%", lower)
    if share_pct:
        pct = max(10, min(100, int(share_pct.group(1))))
        campaign["max_creator_share"] = round(pct / 100.0, 2)

    # Category extraction
    category_keywords = [
        ("sunscreen", "skincare sunscreen"),
        ("skincare", "skincare beauty"),
        ("beauty", "beauty skincare"),
        ("fashion", "fashion lifestyle"),
        ("fitness", "fitness wellness"),
        ("tech", "tech gadgets"),
        ("food", "food beverage"),
    ]
    for kw, cat in category_keywords:
        if kw in lower:
            campaign["category"] = cat
            break

    # Objective extraction
    if any(w in lower for w in ("awareness", "reach", "views", "launch")):
        campaign["objective"] = "awareness"
    elif any(w in lower for w in ("conversion", "sales", "buy", "install", "signup")):
        campaign["objective"] = "conversions"

    # Audience extraction
    aud_match = re.search(r"\bfor\s+([a-z0-9\s-]{3,35}?)(?:,|₹|\.|in\b|$)", lower)
    if aud_match:
        aud = aud_match.group(1).strip()
        if aud and not re.match(r"^\d", aud):
            campaign["target_audience"] = aud

    return campaign


def estimate_simulated_fee_inr(followers: float, avg_likes: float) -> int:
    """Estimate a realistic simulated Indian sponsored-Reel fee in INR.

    Prices primarily on follower-tier rate cards (sub-linear) with a modest
    engagement premium — matching how creators actually quote fees so rising
    high-engagement creators naturally offer better INR/like than bloated tiers.
    """
    f = max(1_000.0, float(followers))
    l = max(50.0, float(avg_likes))
    follower_rate_card = 1.65 * (f ** 0.84)
    engagement_premium = 4.2 * (l ** 0.90)
    blended = 0.82 * follower_rate_card + 0.18 * engagement_premium
    return max(3_000, int(round(blended / 1_000.0) * 1_000))


@lru_cache(maxsize=2)
def _load_reels_pool_records() -> list[dict[str, Any]]:
    """Load and summarize candidate creators from reels_clean.csv (handles masked)."""
    if not REELS_CLEAN_PATH.exists():
        return []

    df = pd.read_csv(REELS_CLEAN_PATH, low_memory=False)
    df["likes_num"] = pd.to_numeric(df["likes"], errors="coerce")
    df["comments_num"] = pd.to_numeric(df["num_comments"], errors="coerce").fillna(0.0)
    df["views_num"] = pd.to_numeric(df["views"], errors="coerce").fillna(0.0)
    df = df.dropna(subset=["likes_num"])
    # Filter out tiny posts so candidate pool reflects realistic paid creators
    df = df[df["likes_num"] >= 250].copy()

    # Deterministic sample of diverse creators from the real dataset
    # Sort by likes_num to pick across tiers (nano, micro, mid, macro)
    df = df.sort_values("likes_num", ascending=True).reset_index(drop=True)
    n = len(df)
    if n == 0:
        return []

    # Pick 9 evenly spaced quantiles from the filtered real dataset
    indices = sorted({int(q * (n - 1)) for q in (0.08, 0.22, 0.36, 0.50, 0.62, 0.74, 0.84, 0.91, 0.96)})
    records: list[dict[str, Any]] = []
    # Simulated follower-to-likes ratio (~1.6% to 4.2% typical engagement) since reels_clean lacks followers
    tier_eng_rates = [0.042, 0.038, 0.034, 0.030, 0.026, 0.023, 0.020, 0.018, 0.016]

    for i, idx in enumerate(indices):
        row = df.iloc[idx]
        avg_likes = max(250.0, float(row["likes_num"]))
        avg_comments = max(1.0, float(row["comments_num"]))
        eng_rate = tier_eng_rates[i % len(tier_eng_rates)]
        est_followers = int(round(avg_likes / eng_rate / 100.0) * 100)
        est_followers = max(1_000, min(2_500_000, est_followers))

        desc = str(row.get("description") or "")
        tags = str(row.get("hashtags") or "")
        text_blob = f"{desc} {tags}".lower()

        # Assign realistic simulated category tags anchored to dataset text or curated pool niches
        if any(k in text_blob for k in ("skin", "beauty", "glow", "makeup", "care")):
            cat = "skincare beauty"
        elif any(k in text_blob for k in ("fashion", "style", "outfit", "wear")):
            cat = "fashion lifestyle"
        elif any(k in text_blob for k in ("college", "student", "study", "campus")):
            cat = "skincare college"
        else:
            fallback_cats = [
                "skincare sunscreen",
                "skincare college",
                "beauty lifestyle",
                "college lifestyle",
                "skincare beauty",
            ]
            cat = fallback_cats[i % len(fallback_cats)]

        # Realistic simulated creator fee in INR scaled smoothly with followers and engagement
        sim_cost = estimate_simulated_fee_inr(est_followers, avg_likes)

        records.append(
            {
                "followers": est_followers,
                "historical_avg_likes": round(avg_likes, 1),
                "historical_avg_comments": round(avg_comments, 1),
                "prior_post_count": 8 + (i * 3) % 18,
                "cost": sim_cost,
                "category": cat,
                "is_verified": bool(row.get("is_verified_flag", 0)),
                "source": "reels_clean.csv (simulated followers & fee)",
            }
        )

    # Add 1 creator with unusual engagement pattern (high likes, 0 comments) to demonstrate Campaign Auditor review framing
    # Priced at its 24k-follower tier (normal micro-creator rate card, not inflated suspicious likes)
    records.insert(
        2,
        {
            "followers": 24_000,
            "historical_avg_likes": 14_500.0,
            "historical_avg_comments": 0.0,
            "prior_post_count": 5,
            "cost": estimate_simulated_fee_inr(24_000, 24_000 * 0.034),
            "category": "skincare sunscreen",
            "is_verified": False,
            "source": "synthetic_audit_edge_case",
        },
    )

    # Add 1 creator with high trend fit + moderate unusual pattern for "Hold & Cap" tension demo
    # Priced at its 68k-follower tier instead of hardcoded ₹140,000
    records.insert(
        4,
        {
            "followers": 68_000,
            "historical_avg_likes": 6_900.0,
            "historical_avg_comments": 12.0,
            "prior_post_count": 11,
            "cost": estimate_simulated_fee_inr(68_000, 68_000 * 0.028),
            "category": "skincare sunscreen college",
            "is_verified": False,
            "source": "synthetic_hold_and_cap_edge_case",
        },
    )

    return records


@lru_cache(maxsize=2)
def _load_simulated_catalog_df() -> pd.DataFrame:
    """Load the 1,500-row simulated Indian creator catalog CSV if present."""
    if not SIMULATED_CATALOG_PATH.exists():
        return pd.DataFrame()
    return pd.read_csv(SIMULATED_CATALOG_PATH, low_memory=False)


def _select_from_simulated_catalog(campaign: dict[str, Any] | None, limit: int = 15) -> list[dict[str, Any]]:
    """Select a deterministic, tier-balanced subset of simulated creators for a campaign."""
    df = _load_simulated_catalog_df()
    if df.empty:
        return []

    work = df.copy()
    work["likes_num"] = pd.to_numeric(work["historical_avg_likes"], errors="coerce")
    work["followers_num"] = pd.to_numeric(work["followers"], errors="coerce")
    work = work.dropna(subset=["likes_num", "followers_num"])
    # Exclude tiny accounts (<250 avg likes) from brand campaigns
    work = work[work["likes_num"] >= 250].copy()
    if work.empty:
        return []

    cat_text = str((campaign or {}).get("category") or "").lower()
    keywords = {w for w in re.findall(r"[a-z]+", cat_text) if len(w) >= 3}

    if keywords:
        work["cat_match"] = work["category"].astype(str).str.lower().apply(
            lambda c: any(k in c for k in keywords)
        )
    else:
        work["cat_match"] = True

    matched = work[work["cat_match"]]
    if len(matched) < 10:
        matched = work

    # Deterministic balanced pick across followers (Nano, Micro, Macro)
    matched = matched.sort_values(["followers_num", "creator_id"]).reset_index(drop=True)
    n = len(matched)
    step_indices = sorted({int(i * (n - 1) / max(limit - 1, 1)) for i in range(limit)})
    picked = matched.iloc[step_indices]

    records: list[dict[str, Any]] = []
    for _, row in picked.iterrows():
        followers = int(row["followers_num"])
        avg_likes = float(row["likes_num"])
        # Cap likes used for rate-card pricing at 6% of followers so anomaly rows keep realistic tier fees
        rate_card_likes = min(avg_likes, max(250.0, followers * 0.06))
        sim_cost = estimate_simulated_fee_inr(followers, rate_card_likes)

        records.append(
            {
                "followers": followers,
                "historical_avg_likes": avg_likes,
                "historical_avg_comments": float(row["historical_avg_comments"]),
                "prior_post_count": int(row["prior_post_count"]),
                "cost": sim_cost,
                "category": f"{row['category']} {row['location']}".strip(),
                "is_verified": bool(row["is_verified"]),
                "length_sec": float(row["avg_reel_length_sec"]),
                "hashtag_count": int(row["avg_hashtag_count"]),
                "source": "simulated_indian_creators.csv (simulated_catalog, repriced)",
            }
        )
    return records


def get_server_creator_pool(
    campaign: dict[str, Any] | None = None,
    price_preset: str = "standard",
) -> list[dict[str, Any]]:
    """Return masked candidate creators (`Creator A`, `Creator B`, ...) with simulated pricing."""
    preset = PRICE_PRESETS.get(price_preset, PRICE_PRESETS["standard"])
    mult = float(preset["multiplier"])

    base_records = _select_from_simulated_catalog(campaign, limit=30)
    if not base_records:
        base_records = _load_reels_pool_records()
    if not base_records:
        # Fallback if CSV is absent
        base_records = [
            {"followers": 45000, "historical_avg_likes": 900, "historical_avg_comments": 35, "prior_post_count": 12, "cost": 85000, "category": "skincare beauty"},
            {"followers": 80000, "historical_avg_likes": 1400, "historical_avg_comments": 50, "prior_post_count": 8, "cost": 145000, "category": "fashion lifestyle"},
            {"followers": 24000, "historical_avg_likes": 14500, "historical_avg_comments": 0, "prior_post_count": 5, "cost": 65000, "category": "skincare sunscreen"},
            {"followers": 120000, "historical_avg_likes": 2400, "historical_avg_comments": 85, "prior_post_count": 16, "cost": 210000, "category": "skincare college"},
            {"followers": 310000, "historical_avg_likes": 5200, "historical_avg_comments": 140, "prior_post_count": 20, "cost": 390000, "category": "beauty lifestyle"},
            {"followers": 620000, "historical_avg_likes": 8900, "historical_avg_comments": 210, "prior_post_count": 24, "cost": 580000, "category": "fashion lifestyle"},
        ]

    masked_pool: list[dict[str, Any]] = []
    for idx, rec in enumerate(base_records):
        scaled_cost = max(5_000, int(round(float(rec["cost"]) * mult / 1_000.0) * 1_000))
        masked_pool.append(
            {
                **rec,
                "creator_id": _mask_label(idx),
                "cost": scaled_cost,
                "price_preset": price_preset,
            }
        )
    return masked_pool
