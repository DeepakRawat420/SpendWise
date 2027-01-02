"""Server-side masked candidate creator pool & conversational goal parser."""

from __future__ import annotations

from datetime import datetime, timezone
import json
import re
from functools import lru_cache
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd

REELS_CLEAN_PATH = Path("ml/data/processed/reels_clean.csv")
SIMULATED_CATALOG_PATH = Path("ml/data/raw/simulated_indian_creators.csv")
CURATED_CREATORS_PATH = Path("ml/data/curated/indian_creators_curated.json")
STALE_AFTER_DAYS = 90

VALID_FEE_TYPES = {
    "verified_creator_quote",
    "licensed_third_party_pricing",
    "internal_heuristic_estimate",
}
HISTORICAL_SOURCE_MARKERS = ("invideos.csv", "zenodo_18965670", "zenodo_5082114", "reels_clean.csv", "grammy_ig")

CANONICAL_PLATFORM_MAP = {
    "instagram": "instagram",
    "ig": "instagram",
    "insta": "instagram",
    "reels": "instagram",
    "youtube": "youtube_india",
    "youtube_india": "youtube_india",
    "yt": "youtube_india",
    "shorts": "youtube_india",
}


def normalize_platforms(platforms: list[str] | None) -> list[str]:
    """Normalize requested platforms to canonical IDs (zero TikTok)."""
    if not platforms:
        return ["instagram"]
    out: list[str] = []
    for p in platforms:
        key = CANONICAL_PLATFORM_MAP.get(str(p).strip().lower())
        if key and key not in out:
            out.append(key)
    return out or ["instagram"]


def extract_explicit_platforms(text: str) -> list[str]:
    """Extract explicitly requested Instagram / YouTube platforms from text."""
    lower = (text or "").lower()
    found: list[str] = []
    if re.search(r"\b(?:instagram|insta|ig|reels?)\b", lower):
        found.append("instagram")
    if re.search(r"\b(?:youtube|yt)\b", lower):
        found.append("youtube_india")
    return found


def extract_age_range(text: str) -> str | None:
    """Extract target age range like '18-24' from text (handles hyphen, en-dash, 'to')."""
    lower = (text or "").lower()
    m = re.search(r"\b(?:aged?|ages?)\s*(\d{2})\s*(?:[-–—]|to)\s*(\d{2})\b", lower)
    if not m:
        m = re.search(r"\b(\d{2})\s*(?:[-–—]|to)\s*(\d{2})\s*(?:year|yr|yo)\b", lower)
    if m:
        lo, hi = int(m.group(1)), int(m.group(2))
        if 13 <= lo < hi <= 85:
            return f"{lo}-{hi}"
    return None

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
    campaign.setdefault("age_range", None)
    campaign.setdefault("location", "India")
    campaign.setdefault("budget", 1_000_000.0)
    campaign.setdefault("max_creator_share", 0.35)
    campaign.setdefault("platforms", ["instagram"])

    # Parse platforms from pushback first if explicitly stated, else goal_text
    pb_plats = extract_explicit_platforms(pushback_text or "")
    goal_plats = extract_explicit_platforms(goal_text or "")
    if pb_plats:
        campaign["platforms"] = pb_plats
    elif goal_plats:
        campaign["platforms"] = goal_plats
    else:
        campaign["platforms"] = normalize_platforms(campaign.get("platforms"))

    # Parse age range from pushback first if present, else goal_text
    pb_age = extract_age_range(pushback_text or "")
    goal_age = extract_age_range(goal_text or "")
    if pb_age:
        campaign["age_range"] = pb_age
    elif goal_age:
        campaign["age_range"] = goal_age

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

    # Geographic location
    if "india" in lower or "indian" in lower:
        campaign["location"] = "India"

    # Audience extraction (strip trailing 'aged 18-24' so age_range stays separate)
    aud_match = re.search(r"\b(?:for|targeting)\s+([a-z0-9\s-]{3,45}?)(?:,|₹|\.|aged?\b|\bin\b|$)", lower)
    if aud_match:
        aud = re.sub(r"\bindian\b", "", aud_match.group(1)).strip(" -–—")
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


def _parse_iso_utc(ts: Any) -> datetime | None:
    if not ts or not isinstance(ts, str):
        return None
    try:
        norm = ts.strip().replace("Z", "+00:00")
        dt = datetime.fromisoformat(norm)
        return dt if dt.tzinfo is not None else dt.replace(tzinfo=timezone.utc)
    except ValueError:
        return None


def validate_curated_creator_record(rec: dict[str, Any]) -> tuple[bool, list[str]]:
    """Strictly validate a curated current creator record against the documented schema."""
    errors: list[str] = []
    if not isinstance(rec, dict):
        return False, ["Record must be a JSON object."]

    required_str = (
        "creator_name", "platform", "verified_handle", "profile_url",
        "category", "language", "country_evidence", "data_source", "observation_timestamp",
    )
    for k in required_str:
        v = rec.get(k)
        if not isinstance(v, str) or not v.strip():
            errors.append(f"Missing required field '{k}'.")

    plat = str(rec.get("platform") or "").strip().lower()
    if plat not in ("instagram", "youtube_india"):
        errors.append(f"Unsupported platform '{plat}' (only 'instagram' or 'youtube_india'; zero TikTok).")

    url = str(rec.get("profile_url") or "")
    if url and not url.startswith("https://"):
        errors.append("profile_url must start with 'https://'.")

    src = str(rec.get("data_source") or "").lower()
    if any(m in src for m in HISTORICAL_SOURCE_MARKERS):
        errors.append("Historical ML training datasets cannot be registered as curated current creator profiles.")

    if _parse_iso_utc(rec.get("observation_timestamp")) is None:
        errors.append("observation_timestamp must be a valid ISO-8601 timestamp.")

    fol = rec.get("followers_or_subscribers")
    if fol is not None and (isinstance(fol, bool) or not isinstance(fol, (int, float)) or fol < 0):
        errors.append("followers_or_subscribers must be non-negative or null.")

    recent = rec.get("recent_content")
    if not isinstance(recent, list) or len(recent) == 0:
        errors.append("recent_content must be a non-empty list of verifiable content references.")
    else:
        for i, item in enumerate(recent):
            if not isinstance(item, dict) or not str(item.get("content_url") or "").startswith("https://"):
                errors.append(f"recent_content[{i}].content_url must be an https:// URL.")
            if _parse_iso_utc(item.get("published_at_utc")) is None:
                errors.append(f"recent_content[{i}].published_at_utc must be a valid ISO-8601 timestamp.")

    if not isinstance(rec.get("metrics"), dict):
        errors.append("metrics must be an object (use null for unavailable counts; never fabricate).")

    return len(errors) == 0, errors


def build_fee_metadata(
    creator: dict[str, Any],
    default_midpoint_inr: float | None = None,
    preset_label: str = "standard",
) -> dict[str, Any]:
    """Attach explicit, transparent fee metadata (verified quote, licensed, or unverified heuristic)."""
    pricing = creator.get("pricing") if isinstance(creator.get("pricing"), dict) else {}
    fee_type = str(creator.get("fee_type") or pricing.get("fee_type") or "").strip().lower()
    fee_source = creator.get("fee_source") or pricing.get("fee_source")
    raw_est = creator.get("estimated_fee_inr", pricing.get("estimated_fee_inr"))
    if raw_est is None:
        raw_est = creator.get("cost")
    if raw_est is None:
        raw_est = default_midpoint_inr
    midpoint = max(0.0, float(raw_est or 0.0))

    if fee_type == "verified_creator_quote" and fee_source:
        fee_min = float(creator.get("fee_min_inr", pricing.get("fee_min_inr", midpoint)) or midpoint)
        fee_max = float(creator.get("fee_max_inr", pricing.get("fee_max_inr", midpoint)) or midpoint)
        confidence = str(creator.get("fee_confidence") or pricing.get("fee_confidence") or "high")
        is_verified = True
        src_text = str(fee_source)
    elif fee_type == "licensed_third_party_pricing" and fee_source:
        fee_min = float(creator.get("fee_min_inr", pricing.get("fee_min_inr", round(midpoint * 0.85, -3))) or midpoint)
        fee_max = float(creator.get("fee_max_inr", pricing.get("fee_max_inr", round(midpoint * 1.20, -3))) or midpoint)
        confidence = str(creator.get("fee_confidence") or pricing.get("fee_confidence") or "medium")
        is_verified = False
        src_text = str(fee_source)
    else:
        fee_type = "internal_heuristic_estimate"
        raw_min = creator.get("fee_min_inr", pricing.get("fee_min_inr"))
        raw_max = creator.get("fee_max_inr", pricing.get("fee_max_inr"))
        fee_min = float(raw_min) if raw_min is not None else max(1_000.0, float(round((midpoint * 0.75) / 1_000.0) * 1_000.0)) if midpoint > 0 else 0.0
        fee_max = float(raw_max) if raw_max is not None else max(midpoint, float(round((midpoint * 1.35) / 1_000.0) * 1_000.0)) if midpoint > 0 else 0.0
        confidence = "low"
        is_verified = False
        plat = str(creator.get("platform") or "instagram").lower()
        if plat == "youtube_india":
            src_text = str(fee_source or f"SpendWise internal heuristic (2.8*views^0.78, {preset_label} preset — unverified planning estimate, not an asking price)")
        else:
            src_text = str(fee_source or f"SpendWise internal heuristic (sub-linear follower/engagement formula, {preset_label} preset — unverified planning estimate, not an asking price)")

    # Guarantee monotonic range around midpoint
    fee_min = min(fee_min, midpoint)
    fee_max = max(fee_max, midpoint)
    return {
        "estimated_fee_inr": round(midpoint, 2),
        "fee_min_inr": round(fee_min, 2),
        "fee_max_inr": round(fee_max, 2),
        "fee_type": fee_type,
        "fee_source": src_text,
        "fee_confidence": confidence,
        "is_verified_quote": is_verified,
    }


def build_provenance_metadata(creator: dict[str, Any], now_utc: datetime | None = None) -> dict[str, Any]:
    """Classify every creator's data source, timestamp freshness, and verification status."""
    now = now_utc or datetime.now(timezone.utc)
    src = str(creator.get("data_source") or creator.get("source") or "caller_supplied").strip()
    src_l = src.lower()
    obs_ts = creator.get("observation_timestamp")
    parsed_dt = _parse_iso_utc(obs_ts)
    explicit_cls = str(creator.get("metrics_classification") or "").strip().lower()

    is_historical = any(m in src_l for m in HISTORICAL_SOURCE_MARKERS)
    if is_historical:
        cls = "historical_dataset_observation"
        is_verified = False
    elif explicit_cls == "verified_public_metrics" and parsed_dt is not None and creator.get("profile_url") and creator.get("verified_handle") and creator.get("country_evidence"):
        cls = "verified_public_metrics"
        is_verified = True
    elif explicit_cls == "historical_dataset_observation":
        cls = "historical_dataset_observation"
        is_verified = False
    else:
        cls = "simulated_or_estimated"
        is_verified = False

    is_stale = False
    age_days: int | None = None
    if parsed_dt is not None:
        age_days = max(0, (now - parsed_dt).days)
        is_stale = age_days > STALE_AFTER_DAYS

    if cls == "historical_dataset_observation":
        note = f"Historical dataset observation ({src}) — NOT current verified creator metrics."
    elif parsed_dt is None:
        note = f"Observation timestamp unavailable ({src}) — treat metrics as unverified planning inputs."
    elif is_stale:
        note = f"Stale observation ({age_days} days old, observed {obs_ts}) — refresh metrics before live booking."
    elif is_verified:
        note = f"Verified public metrics observed {obs_ts} ({age_days} day(s) old)."
    else:
        note = f"Unverified/estimated metrics observed {obs_ts} ({age_days} day(s) old)."

    return {
        "data_source": src,
        "metrics_classification": cls,
        "observation_timestamp": obs_ts if isinstance(obs_ts, str) else None,
        "age_days": age_days,
        "is_verified_public": is_verified,
        "is_historical": is_historical or cls == "historical_dataset_observation",
        "is_stale": is_stale,
        "data_age_note": note,
    }


def load_curated_creators(
    platform: str | None = None,
    curated_path: Path = CURATED_CREATORS_PATH,
) -> list[dict[str, Any]]:
    """Load strictly validated current demo creators (never INvideos.csv, never used for training)."""
    if not curated_path.exists():
        return []
    try:
        payload = json.loads(curated_path.read_text(encoding="utf-8"))
    except (OSError, json.JSONDecodeError):
        return []
    raw_list = payload.get("creators") if isinstance(payload, dict) else None
    if not isinstance(raw_list, list):
        return []
    out: list[dict[str, Any]] = []
    for rec in raw_list:
        ok, _ = validate_curated_creator_record(rec)
        if not ok:
            continue
        p = str(rec["platform"]).lower()
        if platform and p != platform:
            continue
        m = rec.get("metrics") or {}
        pricing = rec.get("pricing") if isinstance(rec.get("pricing"), dict) else {}
        norm_rec: dict[str, Any] = {
            "creator_id": rec.get("creator_id") or rec["creator_name"],
            "creator_name": rec["creator_name"],
            "platform": p,
            "verified_handle": rec["verified_handle"],
            "profile_url": rec["profile_url"],
            "category": rec["category"],
            "category_id": rec.get("category_id"),
            "language": rec["language"],
            "country_evidence": rec["country_evidence"],
            "followers": rec.get("followers_or_subscribers"),
            "recent_content": rec["recent_content"],
            "historical_avg_views": m.get("avg_views"),
            "historical_avg_likes": m.get("avg_likes"),
            "historical_avg_comments": m.get("avg_comments"),
            "prior_post_count": int(m.get("sample_post_count") or len(rec["recent_content"])),
            "data_source": rec["data_source"],
            "source": rec["data_source"],
            "observation_timestamp": rec["observation_timestamp"],
            "metrics_classification": rec.get("metrics_classification") or "verified_public_metrics",
            "pricing": pricing,
        }
        fee_meta = build_fee_metadata(norm_rec, default_midpoint_inr=0.0)
        norm_rec.update(fee_meta)
        norm_rec["cost"] = fee_meta["estimated_fee_inr"]
        norm_rec["provenance"] = build_provenance_metadata(norm_rec)
        out.append(norm_rec)
    return out


def get_server_creator_pool(
    campaign: dict[str, Any] | None = None,
    price_preset: str = "standard",
    curated_path: Path = CURATED_CREATORS_PATH,
) -> list[dict[str, Any]]:
    """Return demo creator pool with strict source separation and transparent fee metadata.

    - YouTube India: reads EXCLUSIVELY from `indian_creators_curated.json`. Historical
      2017-2018 INvideos.csv records are NEVER returned as current creator recommendations.
    - Instagram: prefers validated curated records when present; otherwise uses the
      explicitly labeled simulated planning catalog (`simulated_indian_creators.csv`).
    """
    preset = PRICE_PRESETS.get(price_preset, PRICE_PRESETS["standard"])
    mult = float(preset["multiplier"])
    requested_platforms = normalize_platforms((campaign or {}).get("platforms"))

    masked_pool: list[dict[str, Any]] = []
    if "instagram" in requested_platforms:
        curated_ig = load_curated_creators(platform="instagram", curated_path=curated_path)
        if curated_ig:
            for rec in curated_ig:
                masked_pool.append({**rec, "price_preset": price_preset})
        else:
            base_records = _select_from_simulated_catalog(campaign, limit=30)
            if not base_records:
                base_records = _load_reels_pool_records()
            if not base_records:
                base_records = [
                    {"followers": 45000, "historical_avg_likes": 900, "historical_avg_comments": 35, "prior_post_count": 12, "cost": 85000, "category": "skincare beauty", "source": "internal_demo_fallback"},
                    {"followers": 80000, "historical_avg_likes": 1400, "historical_avg_comments": 50, "prior_post_count": 8, "cost": 145000, "category": "fashion lifestyle", "source": "internal_demo_fallback"},
                    {"followers": 24000, "historical_avg_likes": 14500, "historical_avg_comments": 0, "prior_post_count": 5, "cost": 65000, "category": "skincare sunscreen", "source": "internal_demo_fallback"},
                    {"followers": 120000, "historical_avg_likes": 2400, "historical_avg_comments": 85, "prior_post_count": 16, "cost": 210000, "category": "skincare college", "source": "internal_demo_fallback"},
                    {"followers": 310000, "historical_avg_likes": 5200, "historical_avg_comments": 140, "prior_post_count": 20, "cost": 390000, "category": "beauty lifestyle", "source": "internal_demo_fallback"},
                    {"followers": 620000, "historical_avg_likes": 8900, "historical_avg_comments": 210, "prior_post_count": 24, "cost": 580000, "category": "fashion lifestyle", "source": "internal_demo_fallback"},
                ]
            for idx, rec in enumerate(base_records):
                scaled_cost = max(5_000, int(round(float(rec["cost"]) * mult / 1_000.0) * 1_000))
                src_label = str(rec.get("source") or "simulated_indian_creators.csv")
                item: dict[str, Any] = {
                    **rec,
                    "platform": "instagram",
                    "creator_id": _mask_label(idx),
                    "cost": float(scaled_cost),
                    "data_source": src_label,
                    "observation_timestamp": None,
                    "metrics_classification": "historical_dataset_observation" if "reels_clean.csv" in src_label else "simulated_or_estimated",
                    "price_preset": price_preset,
                }
                fee_meta = build_fee_metadata(item, default_midpoint_inr=float(scaled_cost), preset_label=price_preset)
                item.update(fee_meta)
                item["provenance"] = build_provenance_metadata(item)
                masked_pool.append(item)

    if "youtube_india" in requested_platforms:
        # Strictly curated current creators ONLY — historical INvideos.csv (2017-2018) is excluded.
        curated_yt = load_curated_creators(platform="youtube_india", curated_path=curated_path)
        for rec in curated_yt:
            if rec.get("estimated_fee_inr", 0.0) <= 0 and rec.get("historical_avg_views"):
                mid = max(15_000, int(round((2.8 * (float(rec["historical_avg_views"]) ** 0.78) * mult) / 5_000.0) * 5_000))
                fee_meta = build_fee_metadata({**rec, "fee_type": "internal_heuristic_estimate"}, default_midpoint_inr=float(mid), preset_label=price_preset)
                rec = {**rec, **fee_meta, "cost": fee_meta["estimated_fee_inr"]}
            masked_pool.append({**rec, "price_preset": price_preset})

    return masked_pool
