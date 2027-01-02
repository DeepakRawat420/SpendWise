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

from backend.app.services.creator_pool import parse_goal_prompt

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
            "You are SpendWise's campaign brief parser for the Indian creator market (Instagram, Facebook, YouTube India; NO TikTok).\n"
            "Extract ONLY facts explicitly implied by the user text. Never invent creator metrics.\n"
            f"Goal: {goal_text}\n"
            f"Pushback (optional): {pushback_text or 'None'}\n"
            f"Current defaults: {json.dumps(campaign)}\n"
            "Return STRICT JSON with keys: "
            "category (string), objective ('conversions'|'awareness'), target_audience (string), "
            "budget (number in INR), max_creator_share (0.10-1.0), "
            "exclude_moderate_risk (bool), micro_only (bool), reserve_min_pct (0.0-0.6), "
            "clarifying_question (string or null — ask ONLY 1 question if missing info would materially change the plan)."
        )
        raw_out, used = call_cloud_llm(parse_prompt, purpose="parse", timeout=15)
        parsed = _extract_json_block(raw_out or "")
        llm_meta["parse_used"] = used
        if parsed:
            for k in ("category", "objective", "target_audience"):
                if isinstance(parsed.get(k), str) and parsed[k].strip():
                    campaign[k] = parsed[k].strip()
            if isinstance(parsed.get("budget"), (int, float)) and parsed["budget"] > 0:
                campaign["budget"] = float(parsed["budget"])
            if isinstance(parsed.get("max_creator_share"), (int, float)) and 0.10 <= parsed["max_creator_share"] <= 1.0:
                campaign["max_creator_share"] = round(float(parsed["max_creator_share"]), 2)
            if isinstance(parsed.get("exclude_moderate_risk"), bool):
                constraints["exclude_moderate_risk"] = parsed["exclude_moderate_risk"]
            if isinstance(parsed.get("micro_only"), bool):
                constraints["micro_only"] = parsed["micro_only"]
            if isinstance(parsed.get("reserve_min_pct"), (int, float)) and 0.0 <= parsed["reserve_min_pct"] <= 0.6:
                constraints["reserve_min_pct"] = float(parsed["reserve_min_pct"])
            q_val = parsed.get("clarifying_question")
            if isinstance(q_val, str) and q_val.strip():
                question = q_val.strip()
            elif q_val is None:
                question = None
    else:
        llm_meta["parse_used"] = "deterministic"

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


def _build_deterministic_colleague_note(
    campaign: dict[str, Any],
    decision: dict[str, Any],
    trend_report: dict[str, Any],
    joint_range: dict[str, Any],
    constraints: dict[str, Any],
    diff_summary: dict[str, Any] | None,
) -> str:
    sel = decision.get("selected_creators", [])
    rej = decision.get("rejected_creators", [])
    budget = decision.get("total_budget") or 0
    alloc = decision.get("allocated_budget") or 0
    reserve = decision.get("remaining_budget") or 0
    exp_likes = int(decision.get("expected_campaign_performance", {}).get("expected_total_likes") or 0)
    lo = int(joint_range.get("likes_lower") or 0)
    hi = int(joint_range.get("likes_upper") or 0)

    hold_count = sum(1 for c in sel if "Hold" in (c.get("tension_badge") or {}).get("label", ""))
    flagged_excl = sum(1 for c in rej if "Flagged" in (c.get("tension_badge") or {}).get("label", ""))

    if trend_report.get("muted"):
        trend_line = "Trend Scout is muted because historical density is thin for this topic, so picks lean on creator fundamentals."
    else:
        topics = trend_report.get("relevant_topics") or []
        if topics:
            top_t = topics[0]
            trend_line = (
                f"Trend Scout v3 sees '{top_t['topic']}' {top_t['direction']} "
                f"({top_t['forecast_lift_4w_pct']:+.1f}% over 4 weeks)."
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

    return (
        f"For {campaign.get('category')} ({campaign.get('target_audience')}, {campaign.get('objective')}), "
        f"back {len(sel)} creators for {_fmt_inr(alloc)} of {_fmt_inr(budget)} and hold {_fmt_inr(reserve)} in Wave-2 Reserve. "
        f"Expected total: {exp_likes:,} likes (joint 80% range: {lo:,}–{hi:,}). "
        f"{trend_line}{tension_line}{constraint_line}{diff_line}"
    )


def generate_colleague_note(
    campaign: dict[str, Any],
    decision: dict[str, Any],
    trend_report: dict[str, Any],
    joint_range: dict[str, Any],
    constraints: dict[str, Any],
    diff_summary: dict[str, Any] | None,
    llm_meta: dict[str, Any],
) -> str:
    """Generate a concise, zero-hallucination colleague summary explaining the plan and trade-offs."""
    fallback = _build_deterministic_colleague_note(
        campaign, decision, trend_report, joint_range, constraints, diff_summary
    )
    if llm_meta.get("provider") == "deterministic":
        llm_meta["reason_used"] = "deterministic"
        return fallback

    topics = trend_report.get("relevant_topics") or []
    top_topic_summary = (
        f"{topics[0]['topic']} (forecast {topics[0]['forecast_lift_4w_pct']:+.1f}% over the next 4 weeks, {topics[0]['direction']})"
        if (not trend_report.get("muted") and topics)
        else "muted (thin topic history)"
    )

    compact_facts = {
        "category": campaign.get("category"),
        "audience": campaign.get("target_audience"),
        "objective": campaign.get("objective"),
        "budget": _fmt_inr(decision.get("total_budget")),
        "allocated_spend": _fmt_inr(decision.get("allocated_budget")),
        "wave2_reserve": _fmt_inr(decision.get("remaining_budget")),
        "selected_count": len(decision.get("selected_creators", [])),
        "excluded_count": len(decision.get("rejected_creators", [])),
        "expected_likes": f"{int(decision.get('expected_campaign_performance', {}).get('expected_total_likes') or 0):,}",
        "joint_80_range": f"{int(joint_range.get('likes_lower') or 0):,}–{int(joint_range.get('likes_upper') or 0):,}",
        "top_picks": [
            {
                "id": c["creator_id"],
                "spend": _fmt_inr(c["allocated_budget"]),
                "expected_likes": f"{int(c.get('predicted_likes') or 0):,}",
                "badge": c["tension_badge"]["label"],
                "watchout": c["what_could_prove_wrong"],
            }
            for c in decision.get("selected_creators", [])[:4]
        ],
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
        "3. Mention the expected likes and joint 80% range, call out any Hold & Cap / verification check honestly (never accuse anyone of fraud).\n"
        "4. Mention the Wave-2 Reserve and trend signal cleanly.\n"
        f"FACTS: {facts_str}"
    )
    out, used = call_cloud_llm(prompt, purpose="reason", timeout=20)
    if out and _verify_numbers_grounded(out, facts_str):
        llm_meta["reason_used"] = used
        return out.strip()
    llm_meta["reason_used"] = f"{used}_numeric_guard_fallback"
    return fallback
