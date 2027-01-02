"""Experimental FastAPI server for SPENDWISE AI/ML demo."""

from __future__ import annotations

from pathlib import Path
from typing import Any

from fastapi import FastAPI, HTTPException
from fastapi.responses import HTMLResponse, RedirectResponse
from fastapi.staticfiles import StaticFiles
from pydantic import BaseModel, Field

from backend.app.agents.trend_scout.scout import analyze_trends
from backend.app.orchestrator.pipeline import run_campaign_plan
from backend.app.services.creator_pool import CURATED_CREATORS_PATH, get_server_creator_pool
from backend.app.services.goal_planner import run_goal_plan
from backend.app.services.llm_layer import detect_llm_provider
from ml.src.predict import SUPPORTED_MODEL_VERSION, predict_post_performance

FRONTEND_HTML = Path("frontend/index.html")
FRONTEND_DIST = Path("frontend/dist")

app = FastAPI(title="SPENDWISE AI/ML Experimental API", version="0.1.0")
if (FRONTEND_DIST / "assets").exists():
    app.mount("/assets", StaticFiles(directory=str(FRONTEND_DIST / "assets")), name="frontend-assets")


class PredictRequest(BaseModel):
    platform: str = "instagram"
    followers: float | None = Field(default=None, ge=0)
    is_sponsored: bool = True
    historical_avg_likes: float | None = Field(default=None, ge=0)
    historical_avg_comments: float | None = Field(default=None, ge=0)
    historical_avg_views: float | None = Field(default=None, ge=0)
    historical_avg_shares: float | None = Field(default=None, ge=0)
    prior_post_count: int = Field(default=0, ge=0)
    length_sec: float | None = Field(default=None, ge=0)
    hashtag_count: int | None = Field(default=None, ge=0)
    caption: str | None = None
    title: str | None = None
    is_verified: bool = False
    is_video: bool = False
    is_carousel: bool = False
    model_version: str = SUPPORTED_MODEL_VERSION


class CreatorInput(BaseModel):
    creator_id: str
    platform: str = "instagram"
    followers: float | None = Field(default=None, ge=0)
    historical_avg_likes: float | None = Field(default=None, ge=0)
    historical_avg_comments: float | None = Field(default=None, ge=0)
    historical_avg_views: float | None = Field(default=None, ge=0)
    prior_post_count: int = Field(default=0, ge=0)
    category_id: int | None = None
    hashtag_count: int | None = Field(default=None, ge=0)
    cost: float = Field(..., gt=0)
    estimated_fee_inr: float | None = Field(default=None, gt=0)
    fee_min_inr: float | None = Field(default=None, ge=0)
    fee_max_inr: float | None = Field(default=None, ge=0)
    fee_type: str | None = None
    fee_source: str | None = None
    fee_confidence: str | None = None
    data_source: str | None = None
    observation_timestamp: str | None = None
    metrics_classification: str | None = None
    profile_url: str | None = None
    verified_handle: str | None = None
    creator_name: str | None = None
    country_evidence: str | None = None
    language: str | None = None
    category: str = ""


class CampaignInput(BaseModel):
    category: str = "skincare"
    objective: str = "conversions"
    target_audience: str = "college students"
    age_range: str | None = None
    location: str = "India"
    platforms: list[str] = Field(default_factory=lambda: ["instagram"])
    budget: float = Field(..., gt=0)
    max_creator_share: float = Field(default=0.60, gt=0, le=1.0)


class PlanRequest(BaseModel):
    campaign: CampaignInput
    creators: list[CreatorInput]
    model_version: str = SUPPORTED_MODEL_VERSION


class GoalPlanRequest(BaseModel):
    goal_text: str = Field(..., min_length=1)
    pushback_text: str | None = None
    price_preset: str = "standard"
    wave2_observed_likes: float | None = Field(default=None, ge=0)
    previous_plan: dict[str, Any] | None = None
    override_creators: list[CreatorInput] | None = None
    model_version: str = SUPPORTED_MODEL_VERSION


def _serve_page(page_name: str, fallback: Path | None = None) -> str:
    dist_page = FRONTEND_DIST / page_name
    if dist_page.exists():
        return dist_page.read_text(encoding="utf-8")
    if fallback and fallback.exists():
        return fallback.read_text(encoding="utf-8")
    raise HTTPException(status_code=404, detail=f"{page_name} not built. Run npm run build in frontend/.")


@app.get("/", response_class=HTMLResponse)
def serve_frontend() -> str:
    return _serve_page("index.html", fallback=FRONTEND_HTML)


@app.get("/planner.html", response_class=HTMLResponse)
def serve_planner_page() -> str:
    return _serve_page("planner.html")


@app.get("/estimator.html", response_class=HTMLResponse)
def serve_estimator_page() -> str:
    return _serve_page("estimator.html")


@app.get("/benchmarks.html", response_class=HTMLResponse)
def serve_benchmarks_page() -> str:
    return _serve_page("benchmarks.html")


@app.get("/methodology.html", response_class=HTMLResponse)
def serve_methodology_page() -> str:
    return _serve_page("methodology.html")


@app.get("/creators.html")
def redirect_creators_page() -> RedirectResponse:
    return RedirectResponse(url="/methodology.html?tab=pool", status_code=307)


@app.get("/models.html")
def redirect_models_page() -> RedirectResponse:
    return RedirectResponse(url="/benchmarks.html", status_code=307)


@app.get("/provenance.html")
def redirect_provenance_page() -> RedirectResponse:
    return RedirectResponse(url="/methodology.html", status_code=307)


@app.get("/trends.html", response_class=HTMLResponse)
def serve_trends_page() -> str:
    return _serve_page("trends.html")


@app.get("/api/creators/directory")
def api_creators_directory(price_preset: str = "standard") -> dict[str, Any]:
    """Read-only directory exposing curated verified creators and simulated IG fallback metadata."""
    import json

    curated_payload: dict[str, Any] = {}
    if CURATED_CREATORS_PATH.exists():
        curated_payload = json.loads(CURATED_CREATORS_PATH.read_text(encoding="utf-8"))
    yt_pool = get_server_creator_pool({"platforms": ["youtube_india"]}, price_preset=price_preset)
    ig_pool = get_server_creator_pool({"platforms": ["instagram"]}, price_preset=price_preset)
    return {
        "updated_at_utc": curated_payload.get("updated_at_utc"),
        "purpose": curated_payload.get("purpose"),
        "coverage_summary": curated_payload.get("coverage_summary") or {},
        "youtube_india_creators": yt_pool,
        "instagram_creators": ig_pool,
    }


@app.get("/api/trends")
def api_trends(category: str = "skincare sunscreen") -> dict[str, Any]:
    """Read-only 1-week Trend Scout signal query (zero 4w/8w horizons)."""
    return analyze_trends({"category": category, "location": "India", "platforms": ["instagram", "youtube_india"]})


@app.get("/api/health")
def health() -> dict[str, Any]:
    return {
        "status": "ok",
        "model_version": SUPPORTED_MODEL_VERSION,
        "market_focus": "India-first (Instagram, 2026-2027 IG growth, Facebook, YouTube India, 2026 YT Shorts; zero TikTok)",
        "trend_scout_version": "trend-scout-v3",
        "campaign_auditor_version": "campaign-auditor-v3",
    }


@app.get("/api/llm-status")
def api_llm_status() -> dict[str, Any]:
    """Return active cloud LLM provider configuration (never exposes secrets)."""
    return detect_llm_provider()


@app.get("/api/models/summary")
def api_models_summary() -> dict[str, Any]:
    """Return verified evaluation summaries for all three SpendWise ML models."""
    import json

    report_files = {
        "influencer_intel_v4": Path("ml/reports/evaluation_report_v4.json"),
        "trend_scout_v3": Path("ml/reports/trend_scout_v3_report.json"),
        "campaign_auditor_v3": Path("ml/reports/campaign_auditor_v3_report.json"),
    }
    summary: dict[str, Any] = {}
    for key, path in report_files.items():
        if path.exists():
            summary[key] = json.loads(path.read_text(encoding="utf-8"))
        else:
            summary[key] = {"status": "missing"}
    return summary


@app.post("/api/predict")
def api_predict(req: PredictRequest) -> dict[str, Any]:
    payload = req.model_dump(exclude={"model_version"}, exclude_none=True)
    try:
        return predict_post_performance(payload, model_version=req.model_version)
    except ValueError as exc:
        raise HTTPException(status_code=400, detail=str(exc)) from exc


@app.post("/api/plan")
def api_plan(req: PlanRequest) -> dict[str, Any]:
    try:
        return run_campaign_plan(
            campaign=req.campaign.model_dump(),
            creators=[c.model_dump() for c in req.creators],
            model_version=req.model_version,
        )
    except ValueError as exc:
        raise HTTPException(status_code=400, detail=str(exc)) from exc


@app.get("/api/sample-pool")
def api_sample_pool(price_preset: str = "standard") -> dict[str, Any]:
    return {"creators": get_server_creator_pool(price_preset=price_preset)}


@app.post("/api/goal-plan")
def api_goal_plan(req: GoalPlanRequest) -> dict[str, Any]:
    try:
        overrides = [c.model_dump() for c in req.override_creators] if req.override_creators else None
        return run_goal_plan(
            goal_text=req.goal_text,
            pushback_text=req.pushback_text,
            price_preset=req.price_preset,
            wave2_observed_likes=req.wave2_observed_likes,
            previous_plan=req.previous_plan,
            override_creators=overrides,
            model_version=req.model_version,
        )
    except ValueError as exc:
        raise HTTPException(status_code=400, detail=str(exc)) from exc
