"""Fetch real multi-year India-relevant topic demand time series from Wikimedia Pageviews (CC0).

Uses BOTH English Wikipedia (India-relevant skincare, beauty, fashion, fitness, food,
tech, and cultural/festival anchors) AND Hindi Wikipedia (`hi.wikipedia`, overwhelmingly
Indian audience), spanning 2018-01-01 to 2026-12-31. Includes retries and deliberately
sparse/obscure topics to validate Trend Scout's automatic muting guardrail.
"""

from __future__ import annotations

import concurrent.futures
import gzip
import json
import time
import urllib.error
import urllib.parse
import urllib.request
from pathlib import Path

import pandas as pd

OUTPUT_PATH = Path("ml/data/raw/trend_pageviews/wikimedia_india_weekly_trends.csv")
USER_AGENT = "SpendWiseIndiaResearch/1.0 (academic prototype; non-commercial)"
START_DATE = "20180101"
END_DATE = "20261231"

# (project, article, topic_label, category, keywords_str, is_sparse_test)
TOPICS: list[tuple[str, str, str, str, str, bool]] = [
    # Skincare & Sunscreen (EN)
    ("en.wikipedia", "Sunscreen", "sunscreen", "skincare", "sunscreen spf uv skincare summer tan", False),
    ("en.wikipedia", "Skin_care", "skin care", "skincare", "skincare skin routine beauty glow", False),
    ("en.wikipedia", "Retinol", "retinol", "skincare", "retinol skincare antiaging serum", False),
    ("en.wikipedia", "Nicotinamide", "niacinamide", "skincare", "niacinamide skincare serum pores acne", False),
    ("en.wikipedia", "Hyaluronic_acid", "hyaluronic acid", "skincare", "hyaluronic acid hydration moisturizer serum", False),
    ("en.wikipedia", "Moisturizer", "moisturizer", "skincare", "moisturizer cream skincare hydration winter", False),
    ("en.wikipedia", "Acne", "acne", "skincare", "acne pimples skincare college teen", False),
    ("en.wikipedia", "Lip_balm", "lip balm", "skincare", "lip balm lipcare skincare winter", False),
    ("en.wikipedia", "Salicylic_acid", "salicylic acid", "skincare", "salicylic acid acne cleanser skincare", False),
    ("en.wikipedia", "Vitamin_C", "vitamin c", "skincare", "vitamin c serum skincare brightening", False),
    ("en.wikipedia", "Aloe_vera", "aloe vera", "skincare", "aloe vera gel soothing skincare india", False),
    ("en.wikipedia", "Ayurveda", "ayurveda", "skincare", "ayurveda herbal natural skincare wellness india", False),
    ("en.wikipedia", "Turmeric", "turmeric", "skincare", "turmeric haldi skincare glow india", False),
    ("en.wikipedia", "Neem", "neem", "skincare", "neem acne herbal skincare india", False),
    # Beauty & Personal Care (EN)
    ("en.wikipedia", "Cosmetics", "cosmetics", "beauty", "cosmetics makeup beauty glam", False),
    ("en.wikipedia", "Lipstick", "lipstick", "beauty", "lipstick makeup beauty lip", False),
    ("en.wikipedia", "Mascara", "mascara", "beauty", "mascara eye makeup beauty", False),
    ("en.wikipedia", "Foundation_(cosmetics)", "foundation", "beauty", "foundation makeup beauty skin", False),
    ("en.wikipedia", "Perfume", "perfume", "beauty", "perfume fragrance scent beauty deodorant", False),
    ("en.wikipedia", "Hair_care", "hair care", "beauty", "haircare shampoo hair beauty oil", False),
    ("en.wikipedia", "Shampoo", "shampoo", "beauty", "shampoo haircare scalp hair", False),
    ("en.wikipedia", "Nykaa", "nykaa", "beauty", "nykaa beauty skincare india shopping", False),
    # Fashion & Ethnic Wear (EN)
    ("en.wikipedia", "Streetwear", "streetwear", "fashion", "streetwear fashion hoodie college", False),
    ("en.wikipedia", "Fast_fashion", "fast fashion", "fashion", "fast fashion clothing style trend", False),
    ("en.wikipedia", "Athleisure", "athleisure", "fashion", "athleisure gym activewear fashion", False),
    ("en.wikipedia", "Sneakers", "sneakers", "fashion", "sneakers shoes fashion streetwear", False),
    ("en.wikipedia", "Sustainable_fashion", "sustainable fashion", "fashion", "sustainable fashion eco thrift", False),
    ("en.wikipedia", "Sari", "sari", "fashion", "sari saree india ethnic fashion festive", False),
    ("en.wikipedia", "Kurta", "kurta", "fashion", "kurta india ethnic fashion festive", False),
    ("en.wikipedia", "Lehenga", "lehenga", "fashion", "lehenga wedding festive india fashion", False),
    # Fitness & Wellness (EN)
    ("en.wikipedia", "Yoga", "yoga", "fitness", "yoga wellness fitness india", False),
    ("en.wikipedia", "Pilates", "pilates", "fitness", "pilates fitness workout core", False),
    ("en.wikipedia", "Creatine", "creatine", "fitness", "creatine gym fitness supplement protein", False),
    ("en.wikipedia", "Whey_protein", "whey protein", "fitness", "whey protein fitness gym supplement", False),
    ("en.wikipedia", "Running", "running", "fitness", "running marathon cardio fitness shoes", False),
    # Food & Beverage (EN)
    ("en.wikipedia", "Matcha", "matcha", "food", "matcha tea drink cafe wellness", False),
    ("en.wikipedia", "Masala_chai", "masala chai", "food", "chai tea masala india beverage", False),
    ("en.wikipedia", "Biryani", "biryani", "food", "biryani food india restaurant delivery", False),
    ("en.wikipedia", "Air_fryer", "air fryer", "food", "air fryer kitchen appliance cooking", False),
    ("en.wikipedia", "Bubble_tea", "bubble tea", "food", "bubble tea boba drink college", False),
    ("en.wikipedia", "Cold_brew_coffee", "cold brew coffee", "food", "cold brew coffee cafe summer", False),
    # Tech & Gadgets (EN)
    ("en.wikipedia", "Smartphone", "smartphone", "tech", "smartphone phone mobile tech gadget", False),
    ("en.wikipedia", "Smartwatch", "smartwatch", "tech", "smartwatch wearable tech fitness", False),
    ("en.wikipedia", "Laptop", "laptop", "tech", "laptop computer college student tech", False),
    ("en.wikipedia", "Headphones", "headphones", "tech", "headphones earbuds audio tech gadget", False),
    ("en.wikipedia", "Mechanical_keyboard", "mechanical keyboard", "tech", "mechanical keyboard tech gaming", False),
    ("en.wikipedia", "Power_bank", "power bank", "tech", "power bank charger tech travel", False),
    # Indian Cultural & Seasonal Anchors (EN)
    ("en.wikipedia", "Diwali", "diwali", "festival_india", "diwali india festive gift sale", False),
    ("en.wikipedia", "Holi", "holi", "festival_india", "holi india color festival sunscreen skincare", False),
    ("en.wikipedia", "Monsoon", "monsoon", "seasonal_india", "monsoon rain india humidity skincare", False),
    ("en.wikipedia", "Indian_Premier_League", "ipl cricket", "sports_india", "ipl cricket india sports launch campaign", False),
    ("en.wikipedia", "Bollywood", "bollywood", "entertainment_india", "bollywood movie celebrity india", False),
    ("en.wikipedia", "Navaratri", "navaratri", "festival_india", "navaratri garba festive ethnic india", False),
    # Additional India beauty/skincare/ethnic topics (2018-2026)
    ("en.wikipedia", "Ceramide", "ceramide", "skincare", "ceramide barrier moisturizer skincare", False),
    ("en.wikipedia", "Cleanser", "cleanser", "skincare", "cleanser face wash skincare acne", False),
    ("en.wikipedia", "Toner_(skin_care)", "toner", "skincare", "toner skincare routine glow", False),
    ("en.wikipedia", "Kohl_(cosmetics)", "kajal", "beauty", "kajal kohl eye makeup india beauty", False),
    ("en.wikipedia", "Henna", "henna", "beauty", "henna mehndi india wedding hair beauty", False),
    ("en.wikipedia", "Shalwar_kameez", "salwar kameez", "fashion", "salwar kameez kurti india ethnic fashion", False),
    ("en.wikipedia", "Body_lotion", "body lotion", "skincare", "body lotion moisturizer skincare winter", False),
    # Hindi Wikipedia (Indian audience proxy)
    ("hi.wikipedia", "योग", "yoga (hi)", "fitness_hi", "yoga fitness india wellness hindi", False),
    ("hi.wikipedia", "दीपावली", "diwali (hi)", "festival_hi", "diwali festive india hindi", False),
    ("hi.wikipedia", "होली", "holi (hi)", "festival_hi", "holi color sunscreen india hindi", False),
    ("hi.wikipedia", "आयुर्वेद", "ayurveda (hi)", "skincare_hi", "ayurveda skincare herbal india hindi", False),
    ("hi.wikipedia", "क्रिकेट", "cricket (hi)", "sports_hi", "cricket ipl sports india hindi", False),
    ("hi.wikipedia", "त्वचा", "skin (hi)", "skincare_hi", "skin skincare beauty india hindi", False),
    ("hi.wikipedia", "हल्दी", "turmeric (hi)", "skincare_hi", "turmeric haldi skincare india hindi", False),
    ("hi.wikipedia", "चाय", "chai (hi)", "food_hi", "chai tea beverage india hindi", False),
    ("hi.wikipedia", "साड़ी", "sari (hi)", "fashion_hi", "sari saree ethnic fashion india hindi", False),
    ("hi.wikipedia", "स्मार्टफ़ोन", "smartphone (hi)", "tech_hi", "smartphone mobile tech india hindi", False),
    # Deliberately sparse/obscure topics to test automatic muting
    ("en.wikipedia", "Nonexistent_Brand_Topic_XYZ", "nonexistent xyz", "sparse_test", "xyz_obscure_test", True),
    ("en.wikipedia", "Mineral_sunscreen_stick_microtrend", "mineral stick microtrend", "sparse_test", "microtrend_sparse_test", True),
]


def fetch_article_daily(project: str, article: str, retries: int = 2) -> list[dict]:
    encoded = urllib.parse.quote(article, safe="")
    url = (
        f"https://wikimedia.org/api/rest_v1/metrics/pageviews/per-article/"
        f"{project}/all-access/user/{encoded}/daily/{START_DATE}/{END_DATE}"
    )
    req = urllib.request.Request(
        url,
        headers={"User-Agent": USER_AGENT, "Accept-Encoding": "gzip"},
    )
    for attempt in range(1, retries + 1):
        try:
            with urllib.request.urlopen(req, timeout=15) as resp:
                raw = resp.read()
                if resp.headers.get("Content-Encoding", "").lower() == "gzip":
                    raw = gzip.decompress(raw)
                payload = json.loads(raw.decode("utf-8"))
                return payload.get("items", [])
        except urllib.error.HTTPError as exc:
            if exc.code == 404:
                return []
            if attempt == retries:
                print(f"  [WARN] HTTP {exc.code} for {project}:{article}", flush=True)
                return []
            time.sleep(0.8 * attempt)
        except Exception as exc:
            if attempt == retries:
                print(f"  [WARN] {type(exc).__name__} for {project}:{article}: {exc}", flush=True)
                return []
            time.sleep(0.8 * attempt)
    return []


def _fetch_one(spec: tuple[str, str, str, str, str, bool]) -> tuple[str, list[dict]]:
    project, article, topic_label, category, keywords, is_sparse_test = spec
    time.sleep(0.20)
    items = fetch_article_daily(project, article, retries=4)
    if not items:
        return f"  [SPARSE/404] {project}:{article}", []
    df = pd.DataFrame(items)
    df["date"] = pd.to_datetime(df["timestamp"].str.slice(0, 8), format="%Y%m%d", utc=True)
    df["views"] = pd.to_numeric(df["views"], errors="coerce").fillna(0.0)
    weekly = (
        df.set_index("date")["views"]
        .resample("W-SUN")
        .agg(["sum", "mean", "count"])
        .reset_index()
    )
    weekly = weekly[weekly["count"] >= 5].copy()
    lang = "hi" if project.startswith("hi.") else "en"
    out_rows = [
        {
            "topic": topic_label,
            "article": article,
            "wiki_project": project,
            "lang": lang,
            "category": category,
            "keywords": keywords,
            "week_start_utc": r["date"].strftime("%Y-%m-%d"),
            "weekly_views": float(r["sum"]),
            "daily_avg_views": float(r["mean"]),
            "days_observed": int(r["count"]),
            "is_sparse_test": int(is_sparse_test),
        }
        for _, r in weekly.iterrows()
    ]
    return f"  [OK] {lang}:{topic_label:24s} | weeks={len(weekly):3d} | med={weekly['sum'].median():,.0f}", out_rows


def main() -> None:
    rows: list[dict] = []
    found_topics = 0
    sparse_topics = 0
    with concurrent.futures.ThreadPoolExecutor(max_workers=2) as ex:
        for msg, topic_rows in ex.map(_fetch_one, TOPICS):
            print(msg, flush=True)
            if topic_rows:
                found_topics += 1
                rows.extend(topic_rows)
            else:
                sparse_topics += 1

    out_df = pd.DataFrame(rows)
    OUTPUT_PATH.parent.mkdir(parents=True, exist_ok=True)
    out_df.to_csv(OUTPUT_PATH, index=False)
    print(
        f"\nSaved {len(out_df):,} weekly rows across {found_topics} active topics "
        f"({sparse_topics} 404/sparse) to {OUTPUT_PATH}",
        flush=True,
    )


if __name__ == "__main__":
    main()
