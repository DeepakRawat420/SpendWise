# SpendWise — Uncertainty-Aware Creator Budget Co-Pilot

India-first AI-native creator campaign co-pilot (**Instagram primary**, **2026–2027 IG follower growth**, **Facebook**, **YouTube India & 2025–2026 YouTube Shorts**; **zero TikTok data**). Built for **EnCode × Live2.ai — Spend It Right**.

> **Complete verified ML stats & dataset inventory:** [docs/model-stats.md](docs/model-stats.md) · [Model Card](ml/reports/model_card.md) · [Data Dictionary](docs/data-dictionary.md)

A brand manager enters a plain-language goal (e.g., *"Sunscreen for college students, ₹10 lakh."*). SpendWise returns a risk-adjusted spending plan with **creator-specific 80% Mondrian CQR intervals**, **jointly simulated campaign totals**, **Tension Badges** when specialist agents disagree, **live counterfactual pushback**, **Wave-2 reserve checks**, and a **Time Machine** comparison against a naive most-followed baseline.

---

## Quick Start (Windows PowerShell)

```powershell
python -m venv .venv
.\.venv\Scripts\python.exe -m pip install -r requirements.txt
.\.venv\Scripts\python.exe -m pytest -v
.\.venv\Scripts\python.exe -m uvicorn backend.app.main:app --host 127.0.0.1 --port 8000
```

Open **http://127.0.0.1:8000** in your browser.

---

## Enable Live Cloud LLM (Optional — No Local LLM Required)

SpendWise runs immediately with zero API keys using its **Grounded Deterministic Engine**. To enable live colleague-style reasoning and free-form brief parsing with zero hallucinated numbers, add a free **Google AI Studio** key (uses the current Interactions API, defaulting to `gemini-3.5-flash-lite` for fast parsing and reasoning; override with `GEMINI_REASON_MODEL=gemini-3.6-flash` if desired):

Create a local `.env` file (already ignored by `.gitignore`):

```env
GEMINI_API_KEY=YOUR_GOOGLE_AI_STUDIO_KEY
```

Or pass it in PowerShell for the current session:

```powershell
$env:GEMINI_API_KEY = "YOUR_GOOGLE_AI_STUDIO_KEY"
.\.venv\Scripts\python.exe -m uvicorn backend.app.main:app --host 127.0.0.1 --port 8000
```

Also supported via env vars: `GROQ_API_KEY`, `OPENROUTER_API_KEY`, or `LLM_BASE_URL` + `LLM_API_KEY` + `LLM_MODEL`. Check active provider anytime at `GET /api/llm-status`.

### Anonymised LLM-Guess Baseline (Official Brief Page 7 — Completed)

Evaluated on **120 strictly anonymised held-out future posts** (`60` Instagram + `60` YouTube India; zero names, handles, titles, or descriptions; **`117/120` answered** by `gemini-3.5-flash-lite`, full report in [llm_baseline_report.json](ml/reports/llm_baseline_report.json)):

| Platform Slice | Model | `log_RMSE` | `log_R²` | WMAPE | **80% Range Coverage** | Winkler (↓) |
| :--- | :--- | ---: | ---: | ---: | ---: | ---: |
| **Instagram Likes** (`n=60` / `58` LLM) | **`Influencer Intel v4`** | `0.9268` | **`0.8605`** | **`37.98%`** | **`76.67%`** | **`3.2135`** |
| Instagram Likes | Gemini (`3.5-flash-lite`) | `0.9284` | `0.8592` | `57.19%` | **`44.83%`** *(overconfident)* | `4.2571` |
| **YouTube India Views** (`n=60` / `59` LLM) | **`Influencer Intel v4`** | **`0.6892`** | **`0.7088`** | **`46.10%`** | **`75.00%`** | **`2.1665`** |
| YouTube India Views | Gemini (`3.5-flash-lite`) | `0.7617` | `0.6501` | `59.52%` | `69.49%` | `2.8052` |

To reproduce:

```powershell
.\.venv\Scripts\python.exe ml\src\eval_llm_baseline.py --run --provider gemini --model gemini-3.5-flash-lite
```

---

## Architecture — 3 Trained ML Models + Optimizer + Co-Pilot

| Component | Artifact & Code | Summary |
| :--- | :--- | :--- |
| **Influencer Intel v4** | [train_influencer_intel_v4.py](ml/src/train_influencer_intel_v4.py) · [predict.py](ml/src/predict.py) | 10-head Ridge+GBDT stacker with Mondrian Split CQR 80% intervals (IG likes `R²=0.8943`, IG comments `R²=0.7871`, 2026–2027 IG follower growth `ρ=0.7236`, YT India views `R²=0.6892`, YT India likes `R²=0.8377`, FB shares `R²=0.4086`). |
| **Trend Scout v3** | [train_trend_scout_v3.py](ml/src/train_trend_scout_v3.py) · [scout.py](backend/app/agents/trend_scout/scout.py) | Multi-horizon (`1w`/`4w`/`8w`) forecaster on 32,830 weekly EN + Hindi Wikimedia Pageviews rows (2018–2026, CC0) + moving Diwali/Holi/Navaratri calendar (`+31–33%` vs. persistence). Auto-mutes thin topics. |
| **Campaign Auditor v3** | [train_auditor_v3.py](ml/src/train_auditor_v3.py) · [auditor.py](backend/app/agents/campaign_auditor/auditor.py) | Calibrated ensemble on labeled Instagram accounts (automated ROC-AUC `0.9913`, fake profile `0.9943`; scale-invariant behavioral ablation `0.9891` / `0.9966`) + Zenodo tier baselines/Isolation Forest. Verification-check framing only. |
| **Portfolio Optimizer** | [allocator.py](backend/app/optimizer/allocator.py) | Deterministic SciPy MILP maximizing risk- & trend-adjusted engagement with uncertainty-width penalty, budget caps, concentration cap, and Wave-2 reserve floor. |
| **LLM Language Layer** | [llm_layer.py](backend/app/services/llm_layer.py) | Parses plain-language goals/pushback, asks at most 1 clarifying question when material, explains agent trade-offs, and enforces numeric grounding so no number is ever invented. |

See [ml/reports/model_card.md](ml/reports/model_card.md) and [docs/data-dictionary.md](docs/data-dictionary.md) for full metrics, datasets, licenses, failure modes, and ethical guardrails.

---

## Project Structure

```text
SpendWise/
├── backend/app/          FastAPI server, agents (trend_scout, campaign_auditor), optimizer, orchestrator, services
├── frontend/             Vite multi-page SaaS app (index, planner, estimator, trends, benchmarks, methodology)
├── ml/
│   ├── artifacts/        Trained model binaries (.joblib)
│   ├── data/             curated/ schema + pool, processed/, raw/ (gitignored)
│   ├── reports/          Active evaluation reports + model_card.md (archive/ holds older v1-v3 reports)
│   └── src/              Active training, feature, eval & inference modules (archive/ holds superseded scripts)
├── docs/                 API contract, architecture, data dictionary, provenance & model stats
└── tests/                Pytest regression suite
```

## Key API Endpoints

- `GET /` — Editorial landing page (`frontend/index.html`)
- `GET /planner.html` — 4-step guided Campaign Planner
- `GET /estimator.html` — Single-creator Deal Estimator (`POST /api/predict`)
- `GET /trends.html` — Near-term 1-week Trend Signals (`GET /api/trends`)
- `GET /benchmarks.html` — Model Benchmarks & baseline comparisons (`GET /api/models/summary`)
- `GET /methodology.html` — Methodology, pre-booking checklist & Reference Pool tab (`GET /api/creators/directory`)
- `GET /api/health` — Server + active model versions (`v4 / v3 / v3`)
- `GET /api/llm-status` — Active cloud LLM provider (never exposes secrets)
- `POST /api/goal-plan` — Conversational planning, pushback diffs, Wave-2 check-ins, and Time Machine baseline
- `POST /api/predict` — Direct multi-platform inference (`instagram`, `instagram_growth`, `youtube_india`, `youtube_shorts`, `facebook`)
- `POST /api/plan` — Structured JSON planning endpoint
