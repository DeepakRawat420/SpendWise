"""Provider-agnostic grounded LLM Language Layer for SpendWise (cloud-first, zero local LLM).

Priority order when env vars are set:
1. Google AI Studio Gemini API (`GEMINI_API_KEY` or `GOOGLE_API_KEY`) via current
   Interactions API (`POST https://generativelanguage.googleapis.com/v1beta/interactions`),
   defaulting to `gemini-3.5-flash-lite` (fast structured parsing) and
   `gemini-3.6-flash` (colleague-style reasoning). Zero deprecated sampling params.
2. Groq free tier (`GROQ_API_KEY`, OpenAI-compatible REST).
3. OpenRouter free tier (`OPENROUTER_API_KEY`, OpenAI-compatible REST).
4. Any OpenAI-compatible endpoint (`LLM_BASE_URL` + `LLM_API_KEY` + `LLM_MODEL`).
5. Grounded Deterministic Engine (default when no API key is configured — zero invented
   numbers, handles clarifying questions, pushback intents, and colleague explanations).

Strict guardrail (Official Brief Page 6):
Every number cited by an LLM response is verified against the actual facts payload;
if any ungrounded figure appears or an API call fails, the system falls back cleanly
to the grounded deterministic summary.
"""

from __future__ import annotations

import json
import os
import re
import urllib.error
import urllib.request
from pathlib import Path
from typing import Any

from backend.app.services.creator_pool import (
    extract_age_range,
    extract_explicit_platforms,
    normalize_platforms,
    parse_goal_prompt,
)

GEMINI_INTERACTIONS_URL = "https://generativelanguage.googleapis.com/v1beta/interactions"


def _load_dotenv_if_present(dotenv_path: Path = Path(".env")) -> None:
    """Load key=value pairs from .env into os.environ without overwriting existing vars."""
    if not dotenv_path.exists():
        return
    try:
        for raw_line in dotenv_path.read_text(encoding="utf-8").splitlines():
            line = raw_line.strip()
            if not line or line.startswith("#") or "=" not in line:
                continue
            k, v = line.split("=", 1)
            key = k.strip()
            val = v.strip().strip('"').strip("'")
            if key and val and key not in os.environ:
                os.environ[key] = val
    except OSError:
        return


_load_dotenv_if_present()
GEMINI_PARSE_MODEL = os.environ.get("GEMINI_PARSE_MODEL", "gemini-3.5-flash-lite")
GEMINI_REASON_MODEL = os.environ.get("GEMINI_REASON_MODEL", "gemini-3.5-flash-lite")


def detect_llm_provider() -> dict[str, Any]:
    """Return active cloud LLM provider info without ever exposing secret values."""
    _load_dotenv_if_present()
    if os.environ.get("GEMINI_API_KEY") or os.environ.get("GOOGLE_API_KEY"):
        return {
            "provider": "gemini",
            "mode": "live_llm",
            "parse_model": GEMINI_PARSE_MODEL,
            "reason_model": GEMINI_REASON_MODEL,
            "label": f"Gemini Live ({GEMINI_REASON_MODEL})",
        }
    if os.environ.get("GROQ_API_KEY"):
        model = os.environ.get("GROQ_MODEL", "llama-3.3-70b-versatile")
        return {
            "provider": "groq",
            "mode": "live_llm",
            "parse_model": model,
            "reason_model": model,
            "label": f"Groq Live ({model})",
        }
    if os.environ.get("OPENROUTER_API_KEY"):
        model = os.environ.get("OPENROUTER_MODEL", "meta-llama/llama-3.3-70b-instruct:free")
        return {
            "provider": "openrouter",
            "mode": "live_llm",
            "parse_model": model,
            "reason_model": model,
            "label": f"OpenRouter Live ({model})",
        }
    if os.environ.get("LLM_BASE_URL") and os.environ.get("LLM_API_KEY"):
        model = os.environ.get("LLM_MODEL", "default")
        return {
            "provider": "openai_compat",
            "mode": "live_llm",
            "parse_model": model,
            "reason_model": model,
            "label": f"Cloud LLM ({model})",
        }
    return {
        "provider": "deterministic",
        "mode": "grounded_fallback",
        "parse_model": "rule_parser_v2",
        "reason_model": "grounded_template_v2",
        "label": "Grounded Engine (set GEMINI_API_KEY for live Gemini)",
    }


def _extract_gemini_text(payload: dict[str, Any]) -> str:
    """Safely extract final model_output text from a Gemini Interactions REST response."""
    if isinstance(payload.get("output_text"), str) and payload["output_text"].strip():
        return payload["output_text"].strip()
    parts: list[str] = []
    for step in payload.get("steps") or []:
        if isinstance(step, dict) and step.get("type") == "model_output":
            for c in step.get("content") or []:
                if isinstance(c, dict) and c.get("type") == "text" and isinstance(c.get("text"), str):
                    parts.append(c["text"])
    if parts:
        return "\n".join(parts).strip()
    for item in payload.get("outputs") or []:
        if isinstance(item, dict):
            if isinstance(item.get("text"), str):
                parts.append(item["text"])
            elif isinstance(item.get("content"), list):
                for c in item["content"]:
                    if isinstance(c, dict) and isinstance(c.get("text"), str):
                        parts.append(c["text"])
    return "\n".join(parts).strip()


def call_cloud_llm(prompt: str, purpose: str = "reason", timeout: int = 25) -> tuple[str | None, str]:
    """Call the configured cloud LLM (zero local models). Returns (text_or_None, provider)."""
    info = detect_llm_provider()
    provider = info["provider"]
    if provider == "deterministic":
        return None, provider

    try:
        if provider == "gemini":
            key = os.environ.get("GEMINI_API_KEY") or os.environ.get("GOOGLE_API_KEY") or ""
            model = info["parse_model"] if purpose == "parse" else info["reason_model"]
            body = json.dumps(
                {
                    "model": model,
                    "input": prompt,
                }
            ).encode("utf-8")
            req = urllib.request.Request(
                GEMINI_INTERACTIONS_URL,
                data=body,
                headers={"x-goog-api-key": key, "Content-Type": "application/json"},
                method="POST",
            )
            with urllib.request.urlopen(req, timeout=timeout) as resp:
                return _extract_gemini_text(json.loads(resp.read().decode("utf-8"))), provider

        if provider == "groq":
            url = "https://api.groq.com/openai/v1/chat/completions"
            key = os.environ["GROQ_API_KEY"]
        elif provider == "openrouter":
            url = "https://openrouter.ai/api/v1/chat/completions"
            key = os.environ["OPENROUTER_API_KEY"]
        else:
            url = os.environ["LLM_BASE_URL"].rstrip("/") + "/chat/completions"
            key = os.environ["LLM_API_KEY"]

        model = info["parse_model"] if purpose == "parse" else info["reason_model"]
        body = json.dumps(
            {
                "model": model,
                "messages": [{"role": "user", "content": prompt}],
            }
        ).encode("utf-8")
        req = urllib.request.Request(
            url,
            data=body,
            headers={"Authorization": f"Bearer {key}", "Content-Type": "application/json"},
            method="POST",
        )
        with urllib.request.urlopen(req, timeout=timeout) as resp:
            data = json.loads(resp.read().decode("utf-8"))
            text = data["choices"][0]["message"]["content"]
            return str(text).strip(), provider
    except (urllib.error.URLError, urllib.error.HTTPError, KeyError, IndexError, ValueError, TimeoutError):
        return None, f"{provider}_fallback"


def _extract_json_block(text: str) -> dict[str, Any] | None:
    if not text:
        return None
    fenced = re.search(r"```(?:json)?\s*(\{.*?\})\s*```", text, flags=re.DOTALL)
    raw = fenced.group(1) if fenced else text
    start = raw.find("{")
    end = raw.rfind("}")
    if start == -1 or end <= start:
        return None
    try:
        parsed = json.loads(raw[start : end + 1])
        return parsed if isinstance(parsed, dict) else None
    except json.JSONDecodeError:
        return None


def _parse_pushback_constraints(text: str) -> dict[str, Any]:
    """Extract deterministic constraint modifiers from natural pushback."""
    lower = (text or "").lower()
    constraints: dict[str, Any] = {
        "exclude_moderate_risk": False,
        "micro_only": False,
        "reserve_min_pct": 0.0,
        "why_not_creator": None,
        "actions_applied": [],
    }
    if any(p in lower for p in ("safe only", "safer", "low risk", "low-risk", "exclude flagged", "no flagged", "no moderate", "trust only")):
        constraints["exclude_moderate_risk"] = True
        constraints["actions_applied"].append("Excluded moderate-risk/flagged creators")
    if any(p in lower for p in ("micro only", "micro-only", "micro creator", "micro-creator", "micro creators", "nano", "small creator", "smaller creator", "under 100k")):
        constraints["micro_only"] = True
        constraints["actions_applied"].append("Restricted pool to creators with <=100k followers")
    res_match = re.search(r"(?:hold|keep|reserve)\s*(?:at\s*least\s*)?(\d{1,2})\s*%", lower)
    if res_match:
        pct = max(5, min(60, int(res_match.group(1))))
        constraints["reserve_min_pct"] = pct / 100.0
        constraints["actions_applied"].append(f"Held at least {pct}% in Wave-2 Reserve")
    wn_match = re.search(r"why\s+not\s+(creator\s+[a-z0-9]+)", lower)
    if wn_match:
        constraints["why_not_creator"] = wn_match.group(1).strip()
    return constraints


def _detect_clarifying_question(goal_text: str, campaign: dict[str, Any]) -> str | None:
    """Return AT MOST 1 clarifying question ONLY when the answer materially changes the plan."""
    lower = (goal_text or "").lower()
    has_explicit_budget = bool(re.search(r"(?:₹|rs\.?|inr)\s*\d|\d+\s*(?:lakh|lac|crore|cr|k\b)", lower))
    has_explicit_category = any(
        kw in lower
        for kw in (
            "sunscreen", "skincare", "beauty", "makeup", "fashion", "sari", "saree", "kurta",
            "lehenga", "fitness", "gym", "protein", "tech", "gadget", "phone", "laptop",
            "food", "beverage", "chai", "coffee", "hair", "acne", "serum",
        )
    )
    has_explicit_objective = any(
        kw in lower
        for kw in ("awareness", "reach", "views", "launch", "conversion", "sales", "buy", "install", "signup")
    )

    if not has_explicit_budget:
        return "What is your total campaign budget in INR? (I assumed ₹10,00,000 so you can see a starting plan.)"
    if not has_explicit_category:
        return "Which product category fits best (e.g., skincare, fashion, fitness, food, tech)? That changes both Trend Scout forecasts and creator fit."
    if not has_explicit_objective:
        return "Is this campaign optimising mainly for broad reach/awareness or higher-intent conversions? (Defaulted to conversions; awareness shifts spend toward higher-reach slots.)"
    return None


def parse_campaign_intent(
    goal_text: str,
    pushback_text: str | None = None,
    base_campaign: dict[str, Any] | None = None,
) -> tuple[dict[str, Any], dict[str, Any], str | None, dict[str, Any]]:
    """Parse plain-language goal + pushback into structured campaign, constraints, optional question, and LLM meta."""
    campaign = parse_goal_prompt(goal_text, pushback_text=pushback_text, base_campaign=base_campaign)
    constraints = _parse_pushback_constraints(f"{goal_text or ''} {pushback_text or ''}")
    question = _detect_clarifying_question(goal_text, campaign)
    llm_meta = detect_llm_provider()

    if llm_meta["provider"] != "deterministic":
        parse_prompt = (
            "You are SpendWise's campaign brief parser for the Indian creator market (Instagram, YouTube India; NO TikTok).\n"
            "Extract ONLY facts explicitly implied by the user text. Never invent creator metrics.\n"
            f"Goal: {goal_text}\n"
            f"Pushback (optional): {pushback_text or 'None'}\n"
            f"Current defaults: {json.dumps(campaign)}\n"
            "Return STRICT JSON with keys: "
            "category (string), objective ('conversions'|'awareness'), target_audience (string), "
            "age_range (string like '18-24' or null), location (string), "
            "platforms (list containing only 'instagram' and/or 'youtube_india'), "
            "budget (number in INR), max_creator_share (0.10-1.0), "
            "exclude_moderate_risk (bool), micro_only (bool), reserve_min_pct (0.0-0.6), "
            "clarifying_question (string or null — ask ONLY 1 question if missing info would materially change the plan)."
        )
        raw_out, used = call_cloud_llm(parse_prompt, purpose="parse", timeout=15)
        parsed = _extract_json_block(raw_out or "")
        llm_meta["parse_used"] = used
        explicit_plats = extract_explicit_platforms(f"{goal_text or ''} {pushback_text or ''}")
        explicit_age = extract_age_range(f"{goal_text or ''} {pushback_text or ''}")
        if parsed:
            for k in ("category", "objective", "target_audience", "location"):
                if isinstance(parsed.get(k), str) and parsed[k].strip():
                    campaign[k] = parsed[k].strip()
            if isinstance(parsed.get("age_range"), str) and parsed["age_range"].strip() and not explicit_age:
                campaign["age_range"] = parsed["age_range"].strip()
            elif explicit_age:
                campaign["age_range"] = explicit_age
            if explicit_plats:
                # Never let the LLM drop an explicitly requested platform (or invent TikTok).
                campaign["platforms"] = normalize_platforms(explicit_plats)
            elif isinstance(parsed.get("platforms"), list) and parsed["platforms"]:
                campaign["platforms"] = normalize_platforms(parsed["platforms"])
            b_val = parsed.get("budget")
            if isinstance(b_val, (int, float)) and not isinstance(b_val, bool) and b_val > 0:
                campaign["budget"] = float(b_val)
            ms_val = parsed.get("max_creator_share")
            if isinstance(ms_val, (int, float)) and not isinstance(ms_val, bool) and 0.10 <= ms_val <= 1.0:
                campaign["max_creator_share"] = round(float(ms_val), 2)
            if isinstance(parsed.get("exclude_moderate_risk"), bool):
                constraints["exclude_moderate_risk"] = parsed["exclude_moderate_risk"]
            if isinstance(parsed.get("micro_only"), bool):
                constraints["micro_only"] = parsed["micro_only"]
            rm_val = parsed.get("reserve_min_pct")
            if isinstance(rm_val, (int, float)) and not isinstance(rm_val, bool) and 0.0 <= rm_val <= 0.6:
                constraints["reserve_min_pct"] = float(rm_val)
            q_val = parsed.get("clarifying_question")
            if isinstance(q_val, str) and q_val.strip():
                question = q_val.strip()
            elif q_val is None:
                question = None
    else:
        llm_meta["parse_used"] = "deterministic"

    campaign["platforms"] = normalize_platforms(campaign.get("platforms"))

    # Enforce hard reserve floor via budget scaling when requested
    if constraints["reserve_min_pct"] > 0:
        campaign["reserve_min_pct"] = constraints["reserve_min_pct"]

    return campaign, constraints, question, llm_meta


def _verify_numbers_grounded(text: str, facts_blob: str) -> bool:
    """Verify every large numeric token in LLM output actually exists in facts (anti-hallucination guard)."""
    allowed = {
        tok.replace(",", "")
        for tok in re.findall(r"\d[\d,]*(?:\.\d+)?", facts_blob)
    }
    # Always allow small ordinal/window numbers referenced in prose (e.g., 1, 2, 4, 8, 80)
    allowed.update({"0", "1", "2", "3", "4", "5", "6", "7", "8", "10", "12", "14", "20", "30", "50", "60", "80", "100"})
    for tok in re.findall(r"\d[\d,]*(?:\.\d+)?", text):
        norm = tok.replace(",", "")
        if norm not in allowed:
            try:
                val = float(norm)
                if val >= 10 and not any(abs(val - float(a)) <= 0.5 for a in allowed if re.match(r"^\d+(?:\.\d+)?$", a)):
                    return False
            except ValueError:
                continue
    return True


def _fmt_inr(val: float | int | None) -> str:
    """Format an INR amount using Indian lakh/crore comma grouping (e.g. ₹6,85,000)."""
    n = int(round(float(val or 0)))
    neg = n < 0
    s = str(abs(n))
    if len(s) > 3:
        last3 = s[-3:]
        rest = s[:-3]
        groups: list[str] = []
        while len(rest) > 2:
            groups.append(rest[-2:])
            rest = rest[:-2]
        if rest:
            groups.append(rest)
        s = ",".join(reversed(groups)) + "," + last3
    return f"{'-' if neg else ''}₹{s}"


def _build_provenance_distinction(
    decision: dict[str, Any],
    provenance_summary: dict[str, Any] | None = None,
) -> dict[str, Any]:
    """Separate profile/metric provenance, model predictions, and heuristic fees cleanly."""
    selected = decision.get("selected_creators") or []
    verified_sel = 0
    simulated_sel = 0
    historical_sel = 0
    verified_platforms: set[str] = set()
    simulated_platforms: set[str] = set()
    historical_platforms: set[str] = set()

    for c in selected:
        prov = c.get("provenance") if isinstance(c.get("provenance"), dict) else {}
        plat = str(c.get("platform") or "instagram").lower()
        cls = str(prov.get("metrics_classification") or "").strip().lower()
        is_hist = bool(prov.get("is_historical")) or cls == "historical_dataset_observation"
        is_ver = bool(prov.get("is_verified_public")) or (cls == "verified_public_metrics" and not is_hist)
        if is_ver:
            verified_sel += 1
            verified_platforms.add(plat)
        elif is_hist:
            historical_sel += 1
            historical_platforms.add(plat)
        else:
            simulated_sel += 1
            simulated_platforms.add(plat)

    prov_sum = provenance_summary or {}
    verified_cand = int(prov_sum.get("verified_public_count", verified_sel) or 0)
    simulated_cand = int(prov_sum.get("simulated_or_estimated_count", simulated_sel) or 0)
    historical_cand = int(prov_sum.get("historical_count", historical_sel) or 0)

    fee_sum = decision.get("fee_transparency_summary") or {}
    fee_range = decision.get("estimated_fee_range_total") or {}
    unv_fees = int(fee_sum.get("unverified_estimate_count") or 0)
    ver_quotes = int(fee_sum.get("verified_quote_count") or 0)
    lic_fees = int(fee_sum.get("licensed_pricing_count") or 0)

    if verified_sel > 0 and simulated_sel == 0 and historical_sel == 0:
        ver_status = (
            f"All {verified_sel} selected creator profile(s) and historical public metrics "
            f"({', '.join(sorted(verified_platforms))}) are verified public information — NOT simulated."
        )
        sim_status = (
            "None of the selected creator profiles or engagement metrics are simulated or estimated records."
        )
    elif verified_sel > 0:
        ver_status = (
            f"{verified_sel} selected creator profile(s) ({', '.join(sorted(verified_platforms))}) "
            "have verified public profiles and metrics — NOT simulated."
        )
        sim_status = (
            f"{simulated_sel} selected record(s) ({', '.join(sorted(simulated_platforms)) or 'none'}) are simulated/estimated"
            + (
                f" and {historical_sel} ({', '.join(sorted(historical_platforms))}) are historical dataset observations."
                if historical_sel > 0
                else "."
            )
        )
    elif historical_sel > 0:
        ver_status = "No selected creator profiles have verified current public metrics."
        sim_status = (
            f"{historical_sel} selected record(s) ({', '.join(sorted(historical_platforms))}) are historical dataset observations"
            + (f" and {simulated_sel} are simulated/estimated." if simulated_sel > 0 else ".")
        )
    else:
        ver_status = "No selected creator profiles have verified current public metrics."
        sim_status = (
            f"All {simulated_sel} selected creator record(s) ({', '.join(sorted(simulated_platforms)) or 'none'}) "
            "are simulated or estimated planning records."
        )

    return {
        "verified_public_profiles_and_metrics": {
            "selected_count": verified_sel,
            "candidate_count": verified_cand,
            "platforms": sorted(verified_platforms),
            "status": ver_status,
        },
        "simulated_or_estimated_creator_records": {
            "selected_count": simulated_sel,
            "candidate_count": simulated_cand,
            "historical_selected_count": historical_sel,
            "historical_candidate_count": historical_cand,
            "platforms": sorted(simulated_platforms),
            "historical_platforms": sorted(historical_platforms),
            "status": sim_status,
        },
        "model_generated_predictions": {
            "description": (
                "Projected likes, comments, YouTube views, and uncertainty ranges are ML model-generated predictions, "
                "separate from observed public creator metrics and separate from simulated creator records."
            ),
            "is_separate_from_profile_provenance": True,
        },
        "internal_heuristic_fee_estimates": {
            "unverified_estimate_count": unv_fees,
            "verified_quote_count": ver_quotes,
            "licensed_pricing_count": lic_fees,
            "estimated_fee_range_inr": (
                f"{_fmt_inr(fee_range.get('min_inr'))}–{_fmt_inr(fee_range.get('max_inr'))}"
                if fee_range.get("min_inr") is not None and fee_range.get("max_inr") is not None
                else None
            ),
            "max_fee_exceeds_budget": bool(fee_range.get("max_fee_exceeds_budget", fee_sum.get("max_fee_exceeds_budget", False))),
            "max_fee_overage_inr": _fmt_inr(fee_range.get("max_fee_overage_inr")) if fee_range.get("max_fee_overage_inr") else None,
            "description": (
                "Creator fees include unverified internal heuristic planning estimates (NOT confirmed quotes or asking prices). "
                "An estimated fee does NOT make a verified creator profile or its public engagement metrics simulated."
                if unv_fees > 0
                else "All selected creator fees reflect verified quotes or licensed pricing data."
            ),
        },
    }


def _verify_provenance_wording(text: str, prov_dist: dict[str, Any]) -> bool:
    """Block LLM phrasing that mislabels verified public creator profiles/metrics as simulated."""
    if not text:
        return True
    lower = text.lower()
    ver = prov_dist["verified_public_profiles_and_metrics"]
    sim = prov_dist["simulated_or_estimated_creator_records"]
    ver_sel = int(ver["selected_count"])
    sim_sel = int(sim["selected_count"])
    hist_sel = int(sim["historical_selected_count"])
    ver_plats = set(ver["platforms"])
    sim_plats = set(sim["platforms"])
    hist_plats = set(sim["historical_platforms"])

    if ver_sel > 0 and sim_sel == 0 and hist_sel == 0:
        # Never allow calling verified-only selections/profiles/metrics "simulated" or "synthetic"
        bad_patterns = (
            r"\bsimulated\s+(?:selections?|creators?|profiles?|channels?|accounts?|metrics?|engagement|data|picks?|pool|influencers?|records?|youtube|instagram)\b",
            r"\bsynthetic\s+(?:selections?|creators?|profiles?|channels?|accounts?|metrics?|engagement|data|picks?|pool|influencers?|records?|youtube|instagram)\b",
            r"\b(?:these|the|selected|all)\s+simulated\b",
            r"\b(?:selections?|creators?|profiles?|channels?|accounts?|metrics?|engagement|picks?|pool|influencers?|records?|youtube|instagram)\s+(?:are|were|is)\s+(?:all\s+|currently\s+|entirely\s+|mostly\s+)?(?:simulated|synthetic)\b",
        )
        for pat in bad_patterns:
            for m in re.finditer(pat, lower):
                prefix = lower[max(0, m.start() - 20) : m.start()]
                if any(neg in prefix for neg in ("not ", "never ", "zero ", "no ", "aren't ", "arent ", "without ")):
                    continue
                return False

    if "youtube_india" in ver_plats and "youtube_india" not in sim_plats and "youtube_india" not in hist_plats:
        for pat in (
            r"\bsimulated\s+youtube\b",
            r"\byoutube\s+(?:creators?|profiles?|channels?|metrics?|selections?)\s+(?:are|were|is)\s+simulated\b",
        ):
            for m in re.finditer(pat, lower):
                prefix = lower[max(0, m.start() - 20) : m.start()]
                if any(neg in prefix for neg in ("not ", "never ", "no ")):
                    continue
                return False

    return True


def _build_deterministic_colleague_note(
    campaign: dict[str, Any],
    decision: dict[str, Any],
    trend_report: dict[str, Any],
    joint_range: dict[str, Any],
    constraints: dict[str, Any],
    diff_summary: dict[str, Any] | None,
    provenance_summary: dict[str, Any] | None = None,
) -> str:
    sel = decision.get("selected_creators", [])
    rej = decision.get("rejected_creators", [])
    budget = decision.get("total_budget") or 0
    alloc = decision.get("allocated_budget") or 0
    reserve = decision.get("remaining_budget") or 0
    perf = decision.get("expected_campaign_performance", {})
    exp_likes = int(perf.get("expected_total_likes") or 0)
    exp_yt_views = int(perf.get("expected_total_youtube_views") or 0)
    lo = int(joint_range.get("likes_lower") or 0)
    hi = int(joint_range.get("likes_upper") or 0)
    by_plat = perf.get("by_platform") or {}
    yt_txt = f" plus {exp_yt_views:,} model-predicted YouTube views" if exp_yt_views > 0 else ""
    plat_txt = ", ".join(by_plat.keys()) if by_plat else ", ".join(campaign.get("platforms") or ["instagram"])
    age_txt = f", ages {campaign['age_range']}" if campaign.get("age_range") else ""

    hold_count = sum(1 for c in sel if "Hold" in (c.get("tension_badge") or {}).get("label", ""))
    flagged_excl = sum(1 for c in rej if "Flagged" in (c.get("tension_badge") or {}).get("label", ""))

    if trend_report.get("muted"):
        trend_line = "Trend Scout is muted because no reliable near-term signal was available for this topic, so picks lean on creator fundamentals."
    else:
        topics = trend_report.get("relevant_topics") or []
        if topics and topics[0].get("near_term_1w_pct") is not None:
            top_t = topics[0]
            sig = top_t.get("signal") or str(top_t.get("direction") or "Stable").title()
            mkt = top_t.get("market") or str(top_t.get("lang") or "en").upper()
            trend_line = (
                f"Trend Scout marks '{top_t['topic']}' ({mkt}) as {sig} "
                f"({top_t['near_term_1w_pct']:+.1f}% near-term 1-week movement)."
            )
        else:
            trend_line = "Trend Scout signals are neutral."

    tension_line = ""
    if hold_count or flagged_excl:
        parts = []
        if hold_count:
            parts.append(f"{hold_count} pick(s) marked Hold & Cap for manual verification")
        if flagged_excl:
            parts.append(f"{flagged_excl} unusual-pattern account(s) excluded pending review")
        tension_line = " " + "; ".join(parts) + "."

    constraint_line = ""
    if constraints.get("actions_applied"):
        constraint_line = " Applied: " + "; ".join(constraints["actions_applied"]) + "."

    diff_line = f" Update: {diff_summary['what_changed']}" if diff_summary else ""

    fee_sum = decision.get("fee_transparency_summary") or {}
    unv_fees = int(fee_sum.get("unverified_estimate_count") or 0)
    fee_range = decision.get("estimated_fee_range_total") or {}
    fee_note = (
        f" (unverified estimated fees ranging {_fmt_inr(fee_range.get('min_inr'))}–{_fmt_inr(fee_range.get('max_inr'))}, not confirmed quotes)"
        if (unv_fees > 0 and fee_range.get("min_inr") is not None and fee_range.get("max_inr") is not None)
        else ""
    )
    overage_note = (
        f" Upper-bound estimated fees exceed the budget by {_fmt_inr(fee_range.get('max_fee_overage_inr'))}; verify quotes before booking."
        if fee_range.get("max_fee_exceeds_budget") and fee_range.get("max_fee_overage_inr")
        else ""
    )

    prov_dist = _build_provenance_distinction(decision, provenance_summary)
    ver_sel = prov_dist["verified_public_profiles_and_metrics"]["selected_count"]
    sim_sel = prov_dist["simulated_or_estimated_creator_records"]["selected_count"]
    hist_sel = prov_dist["simulated_or_estimated_creator_records"]["historical_selected_count"]
    if ver_sel > 0 and sim_sel == 0 and hist_sel == 0:
        prov_line = (
            f" All {ver_sel} selected creator profile(s) and historical engagement metrics are verified public information (not simulated), "
            "while projected outcomes are model-generated predictions and heuristic fees are planning estimates."
        )
    elif ver_sel > 0 and (sim_sel > 0 or hist_sel > 0):
        prov_line = (
            f" Provenance: {ver_sel} selected creator(s) have verified public profiles/metrics and "
            f"{sim_sel + hist_sel} use simulated/historical records; projected outcomes are model-generated predictions."
        )
    elif sim_sel > 0:
        prov_line = (
            f" Provenance: {sim_sel} selected creator record(s) are simulated/estimated planning inputs; "
            "projected outcomes are model-generated predictions."
        )
    else:
        prov_line = ""

    return (
        f"For {campaign.get('category')} ({campaign.get('target_audience')}{age_txt}, {campaign.get('objective')}, platforms: {plat_txt}), "
        f"back {len(sel)} creators for {_fmt_inr(alloc)}{fee_note} of {_fmt_inr(budget)} and hold {_fmt_inr(reserve)} in Wave-2 Reserve. "
        f"Model-predicted total: {exp_likes:,} likes (joint 80% range: {lo:,}–{hi:,}){yt_txt}. "
        f"{trend_line}{tension_line}{prov_line}{overage_note}{constraint_line}{diff_line}"
    )


def generate_colleague_note(
    campaign: dict[str, Any],
    decision: dict[str, Any],
    trend_report: dict[str, Any],
    joint_range: dict[str, Any],
    constraints: dict[str, Any],
    diff_summary: dict[str, Any] | None,
    llm_meta: dict[str, Any],
    provenance_summary: dict[str, Any] | None = None,
    platform_coverage: dict[str, Any] | None = None,
) -> str:
    """Generate a concise, zero-hallucination colleague summary explaining the plan and trade-offs."""
    prov_dist = _build_provenance_distinction(decision, provenance_summary)
    fallback = _build_deterministic_colleague_note(
        campaign,
        decision,
        trend_report,
        joint_range,
        constraints,
        diff_summary,
        provenance_summary=provenance_summary,
    )
    if llm_meta.get("provider") == "deterministic":
        llm_meta["reason_used"] = "deterministic"
        return fallback

    topics = trend_report.get("relevant_topics") or []
    if not trend_report.get("muted") and topics and topics[0].get("near_term_1w_pct") is not None:
        t0 = topics[0]
        sig = t0.get("signal") or str(t0.get("direction") or "Stable").title()
        mkt = t0.get("market") or str(t0.get("lang") or "en").upper()
        top_topic_summary = (
            f"{t0['topic']} ({mkt}): {sig} ({t0['near_term_1w_pct']:+.1f}% near-term 1-week signal)"
        )
    else:
        top_topic_summary = "unavailable/muted (no reliable near-term 1-week signal)"

    perf = decision.get("expected_campaign_performance", {})
    compact_facts = {
        "category": campaign.get("category"),
        "audience": campaign.get("target_audience"),
        "age_range": campaign.get("age_range"),
        "location": campaign.get("location"),
        "platforms_requested": campaign.get("platforms"),
        "objective": campaign.get("objective"),
        "budget": _fmt_inr(decision.get("total_budget")),
        "allocated_spend": _fmt_inr(decision.get("allocated_budget")),
        "wave2_reserve": _fmt_inr(decision.get("remaining_budget")),
        "selected_count": len(decision.get("selected_creators", [])),
        "excluded_count": len(decision.get("rejected_creators", [])),
        "combined_likes_ig_plus_yt": f"{int(perf.get('expected_total_likes') or 0):,}" if int(perf.get("expected_total_youtube_views") or 0) > 0 else None,
        "expected_instagram_likes": f"{int((perf.get('by_platform') or {}).get('instagram', {}).get('expected_likes') or 0):,}" if "instagram" in (perf.get("by_platform") or {}) else None,
        "expected_youtube_likes": f"{int((perf.get('by_platform') or {}).get('youtube_india', {}).get('expected_likes') or 0):,}" if "youtube_india" in (perf.get("by_platform") or {}) else None,
        "expected_youtube_views": f"{int(perf.get('expected_total_youtube_views') or 0):,}" if int(perf.get("expected_total_youtube_views") or 0) > 0 else None,
        "by_platform": {
            p_name: {
                "selected": info.get("selected_count"),
                "spend": _fmt_inr(info.get("allocated_budget")),
                "expected_likes": f"{int(info.get('expected_likes') or 0):,}",
                "expected_views": f"{int(info.get('expected_views') or 0):,}" if p_name == "youtube_india" else None,
            }
            for p_name, info in (perf.get("by_platform") or {}).items()
        },
        "joint_80_likes_range": f"{int(joint_range.get('likes_lower') or 0):,}–{int(joint_range.get('likes_upper') or 0):,}",
        "top_picks": [
            {
                "id": c["creator_id"],
                "platform": c.get("platform", "instagram"),
                "spend": _fmt_inr(c["allocated_budget"]),
                "expected_likes": f"{int(c.get('predicted_likes') or 0):,}",
                "expected_views": f"{int(c.get('predicted_views') or 0):,}" if c.get("platform") == "youtube_india" else None,
                "profile_and_metrics_status": (c.get("provenance") or {}).get("metrics_classification", "simulated_or_estimated"),
                "fee_status": c.get("fee_type", "internal_heuristic_estimate"),
                "badge": c["tension_badge"]["label"],
                "watchout": c["what_could_prove_wrong"],
            }
            for c in decision.get("selected_creators", [])[:4]
        ],
        "provenance_distinction": prov_dist,
        "platform_coverage": {k: v.get("status") for k, v in (platform_coverage or {}).items()} if platform_coverage else None,
        "trend_forecast": top_topic_summary,
        "update_diff": diff_summary.get("what_changed") if diff_summary else None,
        "applied_constraints": constraints.get("actions_applied"),
    }
    facts_str = json.dumps(compact_facts, ensure_ascii=False)
    prompt = (
        "You are SpendWise, a sharp, concise colleague helping an Indian brand manager decide creator spend.\n"
        "RULES:\n"
        "1. Write 2-4 crisp plain-English sentences. Never print JSON field names (like wave2_reserve) or raw decimals (like 685000.0).\n"
        "2. Use the exact formatted INR amounts (like ₹6,85,000) and numbers from FACTS below — NEVER invent any number.\n"
        "3. Report Instagram likes, YouTube likes, and YouTube views SEPARATELY using exact platform labels — NEVER label combined likes as Instagram likes and NEVER combine views into likes. Call out any Hold & Cap / verification check honestly (never accuse anyone of fraud).\n"
        "4. Keep these FOUR categories strictly distinct using `provenance_distinction`: (a) verified public creator profiles and metrics, (b) simulated or estimated creator records, (c) ML model-generated performance predictions, and (d) internal heuristic fee estimates. "
        "NEVER call a verified public creator profile, its selection, or its public engagement metrics 'simulated' or 'synthetic' just because its fee is an internal heuristic estimate or its projected outcome is model-predicted. "
        "Only label records/metrics 'simulated' when `simulated_or_estimated_creator_records.selected_count > 0`, and always call heuristic fees 'estimated fees' (NOT confirmed quotes or asking prices). Note any insufficient platform coverage or upper-bound fee overage clearly.\n"
        "5. Mention the Wave-2 Reserve and the near-term trend signal cleanly (Rising, Declining, Stable, or Emerging). NEVER claim or mention 4-week or 8-week forecasts.\n"
        f"FACTS: {facts_str}"
    )
    out, used = call_cloud_llm(prompt, purpose="reason", timeout=20)
    if out and _verify_numbers_grounded(out, facts_str):
        if _verify_provenance_wording(out, prov_dist):
            llm_meta["reason_used"] = used
            return out.strip()
        llm_meta["reason_used"] = f"{used}_provenance_guard_fallback"
        return fallback
    llm_meta["reason_used"] = f"{used}_numeric_guard_fallback"
    return fallback
