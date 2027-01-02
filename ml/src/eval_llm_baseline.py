"""Anonymised LLM-Guess Baseline Evaluation Harness (Official Brief Page 7).

Builds a deterministic, strictly anonymised stratified test slice of held-out future
posts (`60` Instagram from Zenodo 18965670 + `60` YouTube India from INvideos.csv)
with ZERO creator names, handles, titles, descriptions, or identifying text.

Computes exact `influencer-intel-v4` and `recent-median` metrics on that EXACT slice,
writes the prompt pack (`ml/reports/llm_baseline_prompts.jsonl`) with ground truth
stored separately (`ml/reports/llm_baseline_eval_slice.csv`), and supports running
ANY cloud LLM once a key is provided:

    $env:GEMINI_API_KEY="YOUR_KEY"
    .\\.venv\\Scripts\\python.exe ml\\src\\eval_llm_baseline.py --run --provider gemini

Also supports scoring any externally generated JSONL predictions:

    .\\.venv\\Scripts\\python.exe ml\\src\\eval_llm_baseline.py --score-file path/to/preds.jsonl

Never fabricates LLM predictions when no API key is configured.
"""

from __future__ import annotations

import argparse
import json
import os
import re
import time
import urllib.error
import urllib.request
from pathlib import Path
from typing import Any

import joblib
import numpy as np
import pandas as pd

from train_influencer_intel_v3 import (
    _apply_tier_prior,
    _fit_tier_prior_map,
    build_grammy_instagram_features,
    build_youtube_india_features,
    compute_metrics,
)

V4_ARTIFACT = Path("ml/artifacts/influencer_intel_v4.joblib")
PROMPTS_OUT = Path("ml/reports/llm_baseline_prompts.jsonl")
SLICE_OUT = Path("ml/reports/llm_baseline_eval_slice.csv")
REPORT_OUT = Path("ml/reports/llm_baseline_report.json")
GEMINI_INTERACTIONS_URL = "https://generativelanguage.googleapis.com/v1beta/interactions"


def _load_dotenv_if_present(dotenv_path: Path = Path(".env")) -> None:
    if not dotenv_path.exists():
        return
    try:
        for raw_line in dotenv_path.read_text(encoding="utf-8").splitlines():
            line = raw_line.strip()
            if not line or line.startswith("#") or "=" not in line:
                continue
            k, v = line.split("=", 1)
            key, val = k.strip(), v.strip().strip('"').strip("'")
            if key and val and key not in os.environ:
                os.environ[key] = val
    except OSError:
        return


def _predict_v4_batch(entry: dict[str, Any], df: pd.DataFrame) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    X = df[entry["feature_cols"]]
    tier_map = entry["tier_prior_map"]
    if "follower_tier" in df.columns:
        prior = _apply_tier_prior(df, tier_map)
    else:
        prior = np.full(len(df), float(tier_map.get(-1, 5.0)), dtype=float)
    bcol = entry["baseline_col"]
    raw_b = df[bcol].to_numpy(dtype=float) if bcol in df.columns else np.full(len(df), np.nan)
    base = np.where(np.isfinite(raw_b), raw_b, prior)

    keys = entry["model_keys"]
    weights = entry["blend_weights"]
    pred_lift = sum(float(w) * np.asarray(entry["point_models"][k].predict(X), dtype=float) for w, k in zip(weights, keys))
    q_vals = np.asarray(entry["multiquantile_model"].predict(X), dtype=float)

    mondrian = entry.get("mondrian_cqr_adjustments_log") or {}
    if mondrian and "follower_tier" in df.columns:
        adjs = np.array([float(mondrian.get(int(g), entry["cqr_adjustment_log"])) for g in df["follower_tier"].to_numpy()], dtype=float)
    else:
        adjs = np.full(len(df), float(entry["cqr_adjustment_log"]), dtype=float)

    yp = base + pred_lift
    lo = np.minimum(base + q_vals[:, 0] - adjs, yp)
    hi = np.maximum(base + q_vals[:, 2] + adjs, yp)
    return yp, lo, hi, base


def build_anonymised_slice(n_per_platform: int = 60, seed: int = 42) -> tuple[pd.DataFrame, list[dict[str, Any]]]:
    """Sample strictly anonymised held-out test posts with exact v4 + recent-median predictions."""
    bundle = joblib.load(V4_ARTIFACT)
    ig_df, _ = build_grammy_instagram_features()
    yt_df, _ = build_youtube_india_features()

    ig_test = ig_df[ig_df["split"] == "test"].copy()
    yt_test = yt_df[yt_df["split"] == "test"].copy()

    # Keep rows with at least 1 prior post so "recent average" is meaningful for LLM too
    ig_test = ig_test[ig_test["prior_post_count"] >= 1].sample(min(n_per_platform, len(ig_test)), random_state=seed)
    yt_test = yt_test[yt_test["prior_post_count"] >= 1].sample(min(n_per_platform, len(yt_test)), random_state=seed)

    ig_yp, ig_lo, ig_hi, ig_b = _predict_v4_batch(bundle["models"]["instagram_likes"], ig_test)
    yt_yp, yt_lo, yt_hi, yt_b = _predict_v4_batch(bundle["models"]["youtube_india_views"], yt_test)

    records: list[dict[str, Any]] = []
    prompts: list[dict[str, Any]] = []

    for i, (_, r) in enumerate(ig_test.iterrows()):
        sid = f"IG_{i+1:03d}"
        hist_med = int(round(np.expm1(float(r["l_roll10_med"])))) if pd.notna(r["l_roll10_med"]) else None
        hist_last = int(round(np.expm1(float(r["l_last"])))) if pd.notna(r["l_last"]) else None
        fmt = "Video/Reel" if int(r["is_video"]) == 1 else ("Carousel" if int(r["is_carousel"]) == 1 else "Single Image")
        info = {
            "platform": "Instagram",
            "target": "likes",
            "followers": int(r["followers"]),
            "format": fmt,
            "prior_post_count": int(r["prior_post_count"]),
            "recent_10_post_median_likes": hist_med,
            "last_post_likes": hist_last,
            "caption_char_length": int(np.expm1(float(r["log_caption_len"]))),
            "hashtag_count": int(r["hashtag_count"]),
            "post_hour_utc": int(r["post_hour"]),
            "is_weekend": bool(int(r["is_weekend"])),
        }
        prompts.append(
            {
                "sample_id": sid,
                "platform": "instagram_likes",
                "anonymised_features": info,
                "prompt": (
                    "Estimate the LIKES this anonymised Instagram post will receive, given ONLY these pre-post statistics "
                    "(names and caption text are intentionally hidden). "
                    "Return STRICT JSON ONLY: {\"point\": <int>, \"low_80\": <int>, \"high_80\": <int>}.\n"
                    f"DATA: {json.dumps(info)}"
                ),
            }
        )
        records.append(
            {
                "sample_id": sid,
                "platform": "instagram_likes",
                "y_true_log": float(r["target_log_likes"]),
                "v4_pred_log": float(ig_yp[i]),
                "v4_lo_log": float(ig_lo[i]),
                "v4_hi_log": float(ig_hi[i]),
                "recent_med_log": float(ig_b[i]),
            }
        )

    for i, (_, r) in enumerate(yt_test.iterrows()):
        sid = f"YT_{i+1:03d}"
        hist_med = int(round(np.expm1(float(r["v_roll10_med"])))) if pd.notna(r["v_roll10_med"]) else None
        hist_last = int(round(np.expm1(float(r["v_last"])))) if pd.notna(r["v_last"]) else None
        info = {
            "platform": "YouTube India",
            "target": "views",
            "category_id": int(r["category_id"]),
            "prior_video_count": int(r["prior_post_count"]),
            "recent_10_video_median_views": hist_med,
            "last_video_views": hist_last,
            "tag_count": int(r["tag_count"]),
            "title_char_length": int(r["title_char_len"]),
            "has_indic_script_title": bool(int(r["title_has_indic_script"])),
            "publish_hour_utc": int(r["publish_hour"]),
            "is_weekend": bool(int(r["is_weekend"])),
            "observation_age_hours": int(round(float(r["age_hours"]))),
        }
        prompts.append(
            {
                "sample_id": sid,
                "platform": "youtube_india_views",
                "anonymised_features": info,
                "prompt": (
                    "Estimate the VIEWS this anonymised Indian YouTube video will receive, given ONLY these pre-post statistics "
                    "(channel name and title text are intentionally hidden). "
                    "Return STRICT JSON ONLY: {\"point\": <int>, \"low_80\": <int>, \"high_80\": <int>}.\n"
                    f"DATA: {json.dumps(info)}"
                ),
            }
        )
        records.append(
            {
                "sample_id": sid,
                "platform": "youtube_india_views",
                "y_true_log": float(r["target_log_views"]),
                "v4_pred_log": float(yt_yp[i]),
                "v4_lo_log": float(yt_lo[i]),
                "v4_hi_log": float(yt_hi[i]),
                "recent_med_log": float(yt_b[i]),
            }
        )

    slice_df = pd.DataFrame(records)
    PROMPTS_OUT.parent.mkdir(parents=True, exist_ok=True)
    with PROMPTS_OUT.open("w", encoding="utf-8") as f:
        for p in prompts:
            f.write(json.dumps(p) + "\n")
    slice_df.to_csv(SLICE_OUT, index=False)
    return slice_df, prompts


def _call_llm_guess(prompt: str, provider: str, model: str) -> dict[str, Any] | None:
    if provider == "gemini":
        key = os.environ.get("GEMINI_API_KEY") or os.environ.get("GOOGLE_API_KEY")
        if not key:
            raise RuntimeError("Set GEMINI_API_KEY before running --provider gemini --run.")
        body = json.dumps({"model": model, "input": prompt}).encode("utf-8")
        req = urllib.request.Request(
            GEMINI_INTERACTIONS_URL,
            data=body,
            headers={"x-goog-api-key": key, "Content-Type": "application/json"},
            method="POST",
        )
        with urllib.request.urlopen(req, timeout=30) as resp:
            data = json.loads(resp.read().decode("utf-8"))
        text = data.get("output_text") or ""
        if not text:
            for step in data.get("steps") or []:
                if isinstance(step, dict) and step.get("type") == "model_output":
                    for c in step.get("content") or []:
                        if isinstance(c, dict) and c.get("type") == "text" and isinstance(c.get("text"), str):
                            text += c["text"]
        if not text:
            for item in data.get("outputs") or []:
                if isinstance(item, dict) and isinstance(item.get("text"), str):
                    text += item["text"]
    else:
        if provider == "groq":
            url = "https://api.groq.com/openai/v1/chat/completions"
            key = os.environ["GROQ_API_KEY"]
        elif provider == "openrouter":
            url = "https://openrouter.ai/api/v1/chat/completions"
            key = os.environ["OPENROUTER_API_KEY"]
        else:
            url = os.environ["LLM_BASE_URL"].rstrip("/") + "/chat/completions"
            key = os.environ["LLM_API_KEY"]
        body = json.dumps({"model": model, "messages": [{"role": "user", "content": prompt}]}).encode("utf-8")
        req = urllib.request.Request(
            url, data=body, headers={"Authorization": f"Bearer {key}", "Content-Type": "application/json"}, method="POST"
        )
        with urllib.request.urlopen(req, timeout=30) as resp:
            data = json.loads(resp.read().decode("utf-8"))
        text = str(data["choices"][0]["message"]["content"])

    start, end = text.find("{"), text.rfind("}")
    if start == -1 or end <= start:
        return None
    try:
        parsed = json.loads(text[start : end + 1])
        return {
            "point": max(0.0, float(parsed["point"])),
            "low_80": max(0.0, float(parsed["low_80"])),
            "high_80": max(0.0, float(parsed["high_80"])),
        }
    except (ValueError, KeyError, TypeError, json.JSONDecodeError):
        return None


def _summarize_slice(slice_df: pd.DataFrame, llm_preds_map: dict[str, dict[str, float]] | None, provider_label: str | None) -> dict[str, Any]:
    out: dict[str, Any] = {
        "status": "completed" if llm_preds_map else "awaiting_llm_api_key",
        "llm_provider": provider_label,
        "prompts_file": str(PROMPTS_OUT),
        "slice_file": str(SLICE_OUT),
        "note": (
            "Strictly anonymised held-out test posts (zero creator names, handles, titles, or descriptions). "
            "No LLM baseline numbers are fabricated when an API key is absent."
        ),
        "platforms": {},
    }
    for plat in ("instagram_likes", "youtube_india_views"):
        sub = slice_df[slice_df["platform"] == plat].copy()
        entry: dict[str, Any] = {
            "n_posts": int(len(sub)),
            "influencer_intel_v4": compute_metrics(
                sub["y_true_log"].to_numpy(),
                sub["v4_pred_log"].to_numpy(),
                sub["v4_lo_log"].to_numpy(),
                sub["v4_hi_log"].to_numpy(),
            ),
            "recent_median_baseline": compute_metrics(
                sub["y_true_log"].to_numpy(),
                sub["recent_med_log"].to_numpy(),
            ),
            "llm_guess_baseline": None,
        }
        if llm_preds_map:
            matched = sub[sub["sample_id"].isin(llm_preds_map)].copy()
            if len(matched) >= 10:
                lp = np.array([np.log1p(llm_preds_map[s]["point"]) for s in matched["sample_id"]])
                llo = np.array([np.log1p(min(llm_preds_map[s]["low_80"], llm_preds_map[s]["point"])) for s in matched["sample_id"]])
                lhi = np.array([np.log1p(max(llm_preds_map[s]["high_80"], llm_preds_map[s]["point"])) for s in matched["sample_id"]])
                entry["llm_guess_baseline"] = {
                    "n_answered": int(len(matched)),
                    **compute_metrics(matched["y_true_log"].to_numpy(), lp, llo, lhi),
                }
        out["platforms"][plat] = entry
    return out


def main() -> None:
    _load_dotenv_if_present()
    parser = argparse.ArgumentParser(description="Build/run anonymised LLM-guess baseline evaluation.")
    parser.add_argument("--n-per-platform", type=int, default=60)
    parser.add_argument("--run", action="store_true", help="Call configured cloud LLM on all anonymised prompts.")
    parser.add_argument("--provider", default="gemini", choices=["gemini", "groq", "openrouter", "openai_compat"])
    parser.add_argument("--model", default="gemini-3.5-flash-lite")
    parser.add_argument("--score-file", type=Path, default=None, help="Score an existing JSONL of LLM predictions.")
    args = parser.parse_args()

    slice_df, prompts = build_anonymised_slice(n_per_platform=args.n_per_platform)
    print(f"Prepared {len(prompts)} anonymised test prompts -> {PROMPTS_OUT}")

    llm_map: dict[str, dict[str, float]] | None = None
    label: str | None = None

    if args.score_file and args.score_file.exists():
        llm_map = {}
        for line in args.score_file.read_text(encoding="utf-8").splitlines():
            if not line.strip():
                continue
            obj = json.loads(line)
            llm_map[obj["sample_id"]] = obj
        label = f"scored_file:{args.score_file.name}"
    elif args.run:
        llm_map = {}
        label = f"{args.provider}:{args.model}"
        for idx, p in enumerate(prompts, start=1):
            try:
                guess = _call_llm_guess(p["prompt"], args.provider, args.model)
                if guess:
                    llm_map[p["sample_id"]] = guess
            except Exception as exc:
                print(f"  [WARN] {p['sample_id']} failed: {exc}")
            if idx % 20 == 0:
                print(f"  Progress: {idx}/{len(prompts)} (answered={len(llm_map)})", flush=True)
            time.sleep(0.15)
        preds_path = Path("ml/reports/llm_baseline_predictions.jsonl")
        with preds_path.open("w", encoding="utf-8") as f:
            for sid, val in llm_map.items():
                f.write(json.dumps({"sample_id": sid, **val}) + "\n")
        print(f"Saved {len(llm_map)} LLM predictions -> {preds_path}")

    report = _summarize_slice(slice_df, llm_map, label)
    REPORT_OUT.write_text(json.dumps(report, indent=2), encoding="utf-8")
    print(f"Saved report -> {REPORT_OUT} (status={report['status']})")
    for plat, vals in report["platforms"].items():
        v4 = vals["influencer_intel_v4"]
        rm = vals["recent_median_baseline"]
        print(f"  [{plat}] v4 RMSE={v4['log_rmse']} (cov={v4['interval_80_coverage']*100:.1f}%) | recent_med RMSE={rm['log_rmse']} | llm={vals['llm_guess_baseline']}")


if __name__ == "__main__":
    main()
