# SPENDWISE — Experimental AI/ML Workbench

An AI-powered Influencer Marketing Operating System that combines ML engagement prediction, engagement-quality auditing, hashtag trend analysis, and deterministic budget optimization.

## Quick Start

```bash
.venv/bin/uvicorn backend.app.main:app --host 127.0.0.1 --port 8000
```

Open **http://127.0.0.1:8000** in your browser.

---

## Website Functions

The experimental UI (`frontend/index.html`) is organized into two tabs backed by FastAPI (`backend/app/main.py`):

### 1. Campaign Planner (`POST /api/plan`)
Simulates an end-to-end campaign planning run across all three AI agents and the deterministic optimizer:
- **Campaign Requirements**: Enter `Category`, `Objective`, `Target Audience`, `Location`, `Budget (₹)`, and `Max Creator Share` (concentration cap per creator).
- **Candidate Creators (JSON)**: Edit or add creators (`followers`, `historical_avg_likes`, `historical_avg_comments`, `prior_post_count`, `cost`, `category`). Use **Reset Sample Creators** to restore the default test set.
- **Run AI Campaign Plan**:
  - **Deterministic Budget & Expected Outcomes**: Shows total budget, allocated spend, remaining budget, expected total likes/comments, and an **80% conservative budget** alternative scenario.
  - **Selected Creators**: Lists creators chosen by the SciPy MILP optimizer (`backend/app/optimizer/allocator.py`), their allocated budget, ML-predicted likes/comments, risk badge, and selection reason.
  - **Rejected Creators & Auditor Evidence**: Lists creators excluded due to budget/concentration constraints, lower risk-adjusted utility, or `elevated` engagement-quality risk flagged by Campaign Auditor (`backend/app/agents/campaign_auditor/auditor.py`).
  - **Trend Scout Report**: Displays campaign-matching hashtags, keyword matches, and explicit sparse-data limitations from Trend Scout (`backend/app/agents/trend_scout/scout.py`).

### 2. Single Post Predictor (`POST /api/predict`)
Calls Influencer Intel (`ml/src/predict.py`) directly for a single post/creator:
- **Inputs**: `Followers`, `Prior Post Count`, `Historical Avg Likes`, `Historical Avg Comments`, `Reel Length (sec)`, `Hashtag Count`, `Sponsored?`, and `Verified?`.
- **Predict Post Performance**:
  - Returns **Predicted Likes**, **Predicted Comments**, **Predicted Views (Experimental)**, and **Engagement Rate**.
  - Displays **80% Confidence Intervals (CI)** calibrated on validation residuals, `input_quality`, **Top Factors** driving the prediction, and explicit dataset limitations.
