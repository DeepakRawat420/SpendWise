# SpendWise

**Uncertainty-aware creator campaign budgeting for India.**  
Built for **EnCode × Live2.ai — Spend It Right** · India-first (**Instagram & YouTube India**, plus historical Facebook & 2026–2027 growth benchmarks) · **Zero TikTok data**.

[Model Stats](docs/model-stats.md) · [Model Card](ml/reports/model_card.md) · [Architecture](docs/architecture.md) · [API Contract](docs/api-contract.md) · [Data Dictionary](docs/data-dictionary.md) · [Provenance & Pricing](docs/data-provenance-and-pricing.md)

---

## Why SpendWise?

Most creator-planning tools wrap an LLM around follower counts and return confident, uncalibrated numbers. In our strictly anonymised benchmark on **120 held-out future posts** (`60` Instagram + `60` YouTube India; zero creator names, handles, titles, or captions), a general LLM's 80% interval only captured **44.83%** of actual Instagram outcomes.

SpendWise replaces guesswork with **three trained ML systems**, a **deterministic SciPy MILP budget optimizer**, and a **grounded explanation layer** where numbers come exclusively from model outputs and backend calculations:

- **76.67% vs. 44.83%** — 80%-interval hit rate on held-out Instagram likes (SpendWise `v4` vs. `gemini-3.5-flash-lite`)
- **79.69%** — 1-week Trend Scout 80%-interval hit rate across 70 English & Hindi topics (`+33.17%` vs. persistence)
- **0.9913 / 0.9943** — Campaign Auditor ROC-AUC on labeled Instagram automation/profile review datasets (framed strictly as human verification checks)
- **Zero unverified fees on named creators** — Public creator names show `Quote required`; budget optimization uses anonymized tier slots whenever real written quotes are unavailable

---

## Product Pages

The frontend is a **Vite + HTML5/CSS3/ES Modules** multi-page SaaS workspace featuring Light and Dark modes, editorial cobalt/archival-cream design, animated engraving hero & panorama, smooth scrolling (Lenis), dual-shutter page transitions, a global **`Ctrl+K` command palette**, a persistent **Shortlist Drawer**, and safe CSV exports.

| Route | Page | What It Does |
| :--- | :--- | :--- |
| `/` | **Home** | Full-bleed viewport hero with anchored animated balance scale, key figures, `76.67%` vs. `44.83%` range proof, live verified YouTube India stats (public metrics only, no estimated fees), and 4-step workflow strip. |
| `/planner.html` | **Campaign Planner** | 4-step onboarding wizard (Brand & Goal → Audience → Platforms & Budget → Guardrails & Review), live cross-platform budget split, Wave-2 reserve check, `"Most-Followed"` Time Machine comparison, counterfactual rejections, refinement controls, CSV export, and Copy Summary. |
| `/estimator.html` | **Deal Estimator** | Single-creator quote checker powered live by `POST /api/predict`: platform switch, cold-start vs. full-history presets, opt-in `v5-exp` routing, calibrated 80% range bars, and cost-per-1K projected likes/views vs. your entered INR quote. |
| `/trends.html` | **Trend Signals** | Near-term **1-week** Indian demand signals (Emerging / Rising / Stable / Declining) across English and Hindi topics, pinned topics, and one-click handoff into the Campaign Planner. |
| `/benchmarks.html` | **Model Benchmarks** | Executive scorecard, Instagram range-coverage comparison, Trend Scout & Auditor summaries, and platform-filterable 10-head accuracy table with inline 80% hit-rate bars. |
| `/methodology.html` | **Methodology & Data** | Two tabs: **(1) Rules & Checklist** (data labeling, fee heuristic transparency, persisted 5-step pre-booking checklist, Fee Guide CSV) and **(2) Reference Pool** (15 verified YouTube India channels with 5 recent videos + 15 sample Instagram planning profiles, Table/Cards view, Shortlist saves, CSV export). |

*Legacy routes `/creators.html`, `/models.html`, and `/provenance.html` return clean HTTP `307` redirects.*

---

## Architecture

```mermaid
flowchart LR
  UI["Vite Multi-Page UI<br/>(Planner · Estimator · Trends · Benchmarks · Methodology)"]
  API["FastAPI Backend<br/>(backend/app/main.py)"]
  TS["Trend Scout v3<br/>(1-week EN+HI demand)"]
  II["Influencer Intel v4 / v5-exp<br/>(Ridge+GBDT + CQR 80% ranges)"]
  CA["Campaign Auditor v3<br/>(Review flags, not verdicts)"]
  OPT["SciPy MILP Allocator<br/>(Budget, cap & Wave-2 reserve)"]
  LLM["Grounded LLM Layer<br/>(Gemini / OpenAI-compat / Deterministic)"]

  UI --> API
  API --> TS
  API --> II
  API --> CA
  TS --> OPT
  II --> OPT
  CA --> OPT
  OPT --> LLM
  LLM --> UI
```

---

## Quick Start (Windows PowerShell)

### 1. Install & run the backend (serves the built UI automatically)

```powershell
python -m venv .venv
.\.venv\Scripts\python.exe -m pip install -r requirements.txt
.\.venv\Scripts\python.exe -m pytest -q
.\.venv\Scripts\python.exe -m uvicorn backend.app.main:app --host 127.0.0.1 --port 8000
```

Open **http://127.0.0.1:8000**.

### 2. Optional — Rebuild frontend after UI edits

Pre-built assets live in `frontend/dist/` (gitignored). To rebuild or develop with Vite HMR:

```powershell
cd frontend
npm install
npm run build   # production build served by FastAPI
# npm run dev   # optional Vite dev server on :5173 (proxies /api to :8000)
```

### 3. Optional — Enable live cloud LLM (no local LLM required)

SpendWise works out of the box with **zero API keys** via its **Grounded Deterministic Engine**. To turn on live Gemini prose explanations and flexible brief parsing, create a local `.env` file (gitignored):

```env
GEMINI_API_KEY=YOUR_GOOGLE_AI_STUDIO_KEY
```

Defaults to `gemini-3.5-flash-lite` (override with `GEMINI_REASON_MODEL`). Also supports `GROQ_API_KEY`, `OPENROUTER_API_KEY`, or `LLM_BASE_URL` + `LLM_API_KEY` + `LLM_MODEL`. Check active provider anytime at `GET /api/llm-status`.

---

## Verified ML Performance

Full per-head breakdowns, splits, feature importances, and dataset licenses live in [docs/model-stats.md](docs/model-stats.md) and [ml/reports/model_card.md](ml/reports/model_card.md).

### Summary of Active Models

| Model | Role | Key Verified Result |
| :--- | :--- | :--- |
| **Influencer Intel v4** *(default)* | 10-head Ridge + GBDT stacker with Mondrian Split CQR 80% intervals | Beats recent-median baseline on **9 of 10 heads** (`+3.04%` to `+33.75%`). IG Likes `R² = 0.8943` (`80.39%` cov.); YT India Likes `R² = 0.8377` (`80.63%` cov.); YT India Views `R² = 0.6892` (`78.50%` cov.); 2026–2027 IG follower growth `ρ = 0.7236`. |
| **Influencer Intel v5-exp** *(opt-in)* | Targeted audit upgrade with explicit cold-start routing & independent calibration | Selectable via `model_version="influencer-intel-v5-exp"` on `/api/predict` and `/api/goal-plan` (see [feature_contracts_v5_exp.md](ml/reports/feature_contracts_v5_exp.md)). |
| **Trend Scout v3** | EN + Hindi Wikimedia Pageviews (32,830 rows, 70 topics, 2018–2026) + Indian lunar festivals | Unseen `2025–2026` 1-week forecast: `rmse_log = 0.2164`, **`+33.17%`** vs. persistence, **`79.69%`** ACQR coverage. *Active planner surfaces 1-week near-term signals only.* |
| **Campaign Auditor v3** | Instagram trust & anomaly ensemble (`InstaFake` + 57k Zenodo tier baselines) | Automated history ROC-AUC **`0.9913`** (`1.43%` organic FPR); fake profile ROC-AUC **`0.9943`** (`0.50%` FPR); scale-invariant ablation **`0.9891` / `0.9966`**. |

### Anonymised LLM-Guess Baseline (`n = 120` held-out posts)

Full output: [ml/reports/llm_baseline_report.json](ml/reports/llm_baseline_report.json) (`117/120` answered by `gemini-3.5-flash-lite`).

| Slice | Model | `log_RMSE` | `log_R²` | WMAPE | 80% Coverage | Winkler (↓) |
| :--- | :--- | ---: | ---: | ---: | ---: | ---: |
| **Instagram Likes** (`n=60` / `58` LLM) | **Influencer Intel v4** | `0.9268` | **`0.8605`** | **`37.98%`** | **`76.67%`** | **`3.2135`** |
| Instagram Likes | Gemini (`3.5-flash-lite`) | `0.9284` | `0.8592` | `57.19%` | `44.83%` | `4.2571` |
| **YouTube India Views** (`n=60` / `59` LLM) | **Influencer Intel v4** | **`0.6892`** | **`0.7088`** | **`46.10%`** | **`75.00%`** | **`2.1665`** |
| YouTube India Views | Gemini (`3.5-flash-lite`) | `0.7617` | `0.6501` | `59.52%` | `69.49%` | `2.8052` |

To reproduce:

```powershell
.\.venv\Scripts\python.exe ml\src\eval_llm_baseline.py --run --provider gemini --model gemini-3.5-flash-lite
```

---

## Data Transparency & Ethical Guardrails

The official EnCode × Live2.ai problem statement notes that *"small, partial or older data is fine; your prototype can treat a past date as today and plan from there."* SpendWise pairs that flexibility with strict labeling:

- **Verified public profiles (`15` YouTube India channels):** Real channel URLs, subscriber counts, and 5 recent uploads with public view/like/comment counts ([indian_creators_curated.json](ml/data/curated/indian_creators_curated.json)). No unauthorized scraping is used.
- **Sample Instagram planning profiles (`15` profiles):** Clearly marked `Sample Data` so cross-platform workflows can be tested safely without fabricating live Instagram scrapes.
- **No estimated fees attached to named creators:** Public profiles on `/` and `/methodology.html?tab=pool` list **`Quote required`** instead of invented INR pricing. In `/planner.html`, unquoted verified creators appear as anonymized category slots (e.g., `Skincare Slot YT-01`) beside planning budget estimates, and real names/handles are scrubbed from narrative explanations and CSV exports.
- **Verification-only risk flags:** Campaign Auditor outputs highlight unusual patterns for human review — never automated fraud accusations.
- **Known historical dataset caveats:** `INvideos.csv` spans 2017–2018; `InstaFake` reflects 2018–2019 snapshots; `youtube_shorts_2026_views` has a small `n = 162` test slice; Instagram post datasets use snapshot follower counts.

---

## API Reference

| Method & Route | Purpose |
| :--- | :--- |
| `GET /api/health` | Service health & active model versions (`v4 / v3 / v3`). |
| `GET /api/llm-status` | Active LLM provider & model configuration (never exposes secrets). |
| `GET /api/models/summary` | JSON evaluation summaries for all three active ML models. |
| `GET /api/creators/directory` | Curated verified YouTube India pool + sample Instagram pool + provenance metadata. |
| `GET /api/trends?category=...` | Near-term 1-week Trend Scout signal query (zero 4w/8w outputs). |
| `POST /api/predict` | Single-creator multi-platform forecast + calibrated 80% intervals (`model_version` opt-in for `v5-exp`). |
| `POST /api/goal-plan` | Full campaign planning, pushback diffs, Wave-2 check-ins, and Time Machine comparison. |
| `POST /api/plan` | Structured JSON campaign planning endpoint. |
| `GET /api/sample-pool` | Default candidate pool used by the planner override inspector. |

Quick smoke test (PowerShell):

```powershell
Invoke-RestMethod -Uri http://127.0.0.1:8000/api/health
```

---

## Project Structure

```text
SpendWise/
├── README.md
├── requirements.txt
├── backend/app/
│   ├── main.py                      FastAPI routes, static assets & legacy 307 redirects
│   ├── agents/
│   │   ├── campaign_auditor/        Engagement & profile review checks
│   │   └── trend_scout/             1-week EN+HI Wikimedia trend signal engine
│   ├── optimizer/                   SciPy MILP budget allocator & reserve constraints
│   ├── orchestrator/                Cross-platform campaign pipeline
│   └── services/                    Creator pool, goal planner & grounded LLM layer
├── frontend/
│   ├── index.html                   Editorial landing page
│   ├── planner.html                 4-step campaign onboarding & plan explorer
│   ├── estimator.html               Single-creator quote & range estimator
│   ├── trends.html                  Near-term trend signals
│   ├── benchmarks.html              Model accuracy & baseline comparisons
│   ├── methodology.html             Data rules, checklist & Reference Pool tab
│   ├── vite.config.js               Multi-page Vite build config
│   ├── public/assets/               Light/dark engraving artwork & favicon
│   └── src/
│       ├── styles/                  tokens, components, transitions, landing, workspace
│       └── js/                      shell (Ctrl+K, shortlist), workspace, transitions, pages/
├── ml/
│   ├── artifacts/                   Trained joblib models (v1–v5_exp, trend v2–v3, auditor v1–v3)
│   ├── data/                        curated/ schema + pool, processed/, raw/ (gitignored)
│   ├── reports/                     Active JSON/MD reports, model_card.md, archive/
│   └── src/                         Active train, feature, eval & predict code, archive/
├── docs/
│   ├── api-contract.md
│   ├── architecture.md
│   ├── curated-creator-schema.md
│   ├── data-dictionary.md
│   ├── data-provenance-and-pricing.md
│   └── model-stats.md
└── tests/                           Pytest suite (agents, optimizer, planner, provenance)
```

---

## Documentation Index

- [docs/model-stats.md](docs/model-stats.md) — Complete verified dataset counts, splits, metrics & ablations
- [docs/data-provenance-and-pricing.md](docs/data-provenance-and-pricing.md) — Provenance rules & fee heuristic methodology
- [docs/curated-creator-schema.md](docs/curated-creator-schema.md) — JSON Schema guide for verified public creator profiles
- [docs/architecture.md](docs/architecture.md) — System design & multi-agent orchestration notes
- [docs/api-contract.md](docs/api-contract.md) — Endpoint request/response contract
- [docs/data-dictionary.md](docs/data-dictionary.md) — Feature & dataset field definitions
- [ml/reports/model_card.md](ml/reports/model_card.md) — Model cards, limitations & intended use
- [ml/reports/curated_creators_verification_report.md](ml/reports/curated_creators_verification_report.md) — Public verification audit for the 15 YouTube India channels
- [ml/reports/targeted_ml_corrections_v5_exp.md](ml/reports/targeted_ml_corrections_v5_exp.md) — Cold-start routing & independent calibration report
