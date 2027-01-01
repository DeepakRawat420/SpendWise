"""Experimental FastAPI server for SPENDWISE AI/ML demo."""

from __future__ import annotations

from pathlib import Path
from typing import Any

from fastapi import FastAPI, HTTPException
from fastapi.responses import HTMLResponse
from pydantic import BaseModel, Field

from backend.app.orchestrator.pipeline import run_campaign_plan
from ml.src.predict import SUPPORTED_MODEL_VERSION, predict_post_performance

FRONTEND_HTML = Path("frontend/index.html")

app = FastAPI(title="SPENDWISE AI/ML Experimental API", version="0.1.0")


class PredictRequest(BaseModel):
    followers: float | None = Field(default=None, ge=0)
    is_sponsored: bool = True
    historical_avg_likes: float | None = Field(default=None, ge=0)
    historical_avg_comments: float | None = Field(default=None, ge=0)
    prior_post_count: int = Field(default=0, ge=0)
    length_sec: float | None = Field(default=None, ge=0)
    hashtag_count: int | None = Field(default=None, ge=0)
    caption: str | None = None
    is_verified: bool = False
    model_version: str = SUPPORTED_MODEL_VERSION


class CreatorInput(BaseModel):
    creator_id: str
    followers: float = Field(..., ge=0)
    historical_avg_likes: float | None = Field(default=None, ge=0)
    historical_avg_comments: float | None = Field(default=None, ge=0)
    prior_post_count: int = Field(default=0, ge=0)
    cost: float = Field(..., gt=0)
    category: str = ""


class CampaignInput(BaseModel):
    category: str = "skincare"
    objective: str = "conversions"
    target_audience: str = "college students"
    location: str = "India"
    budget: float = Field(..., gt=0)
    max_creator_share: float = Field(default=0.60, gt=0, le=1.0)


class PlanRequest(BaseModel):
    campaign: CampaignInput
    creators: list[CreatorInput]


@app.get("/", response_class=HTMLResponse)
def serve_frontend() -> str:
    if not FRONTEND_HTML.exists():
        raise HTTPException(status_code=404, detail="frontend/index.html not found.")
    return FRONTEND_HTML.read_text(encoding="utf-8")


@app.get("/api/health")
def health() -> dict[str, Any]:
    return {"status": "ok", "model_version": SUPPORTED_MODEL_VERSION}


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
        )
    except ValueError as exc:
        raise HTTPException(status_code=400, detail=str(exc)) from exc
