# MediClaim — Neuro-Symbolic Prior-Authorization Platform

End-to-end health-insurance prior-authorization ML platform combining layout-aware document ingestion, hybrid policy retrieval, clinical code & drug-safety linking, calibrated gradient-boosted denial-risk scoring with SHAP explanations, deterministic policy rules, human-in-the-loop (HITL) routing, a tamper-evident SHA-256 + Ed25519 audit ledger, and a Next.js App Router dashboard.

> **Prototype / Demo Disclaimer:** Default model artifacts are trained on `SYNTHETIC_DEMO_DATA` (linear latent score + logistic noise, NOT clinical ground truth). All adjudication responses preserve the **`PENDING_HUMAN_APPROVAL`** invariant — final decisions always require explicit human review.

## Repository Layout

- `ingest.py` — Stage 1 perception (`docling` primary when installed; `pdfplumber` + `pytesseract` fallback; fail-loudly via `MEDICLAIM_ENABLE_DOCLING=true`).
- `embeddings.py` — Stage 2 hybrid retrieval (`BAAI/bge-m3` via `FlagEmbedding` when enabled; local TF-IDF fallback) + `rerank_policy_hits` exclusion/sub-limit/waiting-period reranker.
- `code_and_drug_linker.py` — Stage 3 ICD-10 / CPT / HBP / RxNorm / SNOMED_CT extraction, coder overrides, and RxNav / openFDA drug-safety checks (offline-safe by default).
- `catalog_loader.py` — Swappable JSON/CSV coding catalog loader (`US_BENCHMARK` / `INDIA_NHCX` PM-JAY HBP 2.2) via `MEDICLAIM_CATALOG_PATH`.
- `features.py` — Stage 4 leakage-safe 19-feature contract (`use_inner_oof=True` leave-one-row-out target encoding).
- `cv_strategy.py` — Stage 5 chronological holdout, `StratifiedGroupKFold`, and rolling `TimeSeriesSplit`.
- `train_risk_model.py` — Stage 6 LightGBM / XGBoost / CatBoost / HistGBM comparison, OOF weighted ensemble, and train-only categorical dtype alignment.
- `calibrate_explain.py` — Stage 7 `FrozenEstimator` calibration (`sigmoid`/`temperature`/`isotonic`), threshold sweeps, SHAP `RiskExplainer`, and `SplitConformalAbstainer`.
- `rules_and_ledger.py` — Stage 8 deterministic rules, strict citation verification (`>= 12` chars, `>= 3` tokens, page cross-check), canonical JS-safe SHA-256 ledger, `Ed25519LedgerSigner`, `KmsLedgerSignerScaffold`, and NHCX FHIR R4 `ClaimResponse` validator.
- `app.py` — Stage 9 FastAPI serving layer (`/health`, `/intake/extract`, `/adjudicate`, `/claims`, `/claims/{id}`, `/claims/{id}/review`, `/ledger/verify`, `/chat/explain`) with optional `ENV=production` Bearer auth/RBAC guard and DPDP consent gating.
- `persistence.py` — Repository abstraction (`SQLiteConsentAndReadRepository` default, `PostgresClaimRepositoryScaffold` via `DATABASE_URL`), DPDP `consent_records`, and `redact_phi_text`.
- `monitor.py` & `shadow_mode.py` — Stage 10 PSI drift, rolling override rates, rolling ECE, and shadow-mode evaluation against human TPA decisions.
- `experiments/` — Read-only benchmark scripts and markdown reports:
  - `baseline_and_slices.py` → `baseline_slice_report.md`
  - `next_stage_benchmark.py` → `next_stage_report.md`
- `frontend/` — Next.js (App Router, TypeScript, Tailwind CSS) dashboard wired to the live FastAPI backend via `NEXT_PUBLIC_MEDICLAIM_API_URL`.

## Quickstart

### 1. Run the Backend Test Suite

From the parent directory containing `mediclaim_ml/` (or with `PYTHONPATH` set to the parent directory):

```bash
# PowerShell
$env:PYTHONPATH='C:\'
python -m pytest -v
```

Latest verified run: **`137 passed, 0 failed, 1 warning`** (`StarletteDeprecationWarning`).

### 2. Start the FastAPI Backend

```bash
# Lightweight CPU demo mode (defaults)
uvicorn mediclaim_ml.app:app --host 127.0.0.1 --port 8000
```

Key optional environment flags (disabled by default for lightweight CPU demo mode):

- `MEDICLAIM_ENABLE_DOCLING=true` — Require Docling (fail loudly if unavailable)
- `MEDICLAIM_ENABLE_NEURAL_RETRIEVAL=true` — Require `FlagEmbedding` (`BAAI/bge-m3`) (fail loudly if unavailable)
- `MEDICLAIM_CATALOG_PATH=/path/to/catalog.json` — Load an official ICD-10 / SNOMED CT / PM-JAY HBP 2.2 catalog
- `ENV=production` + `MEDICLAIM_API_TOKEN` / `MEDICLAIM_REVIEWER_TOKEN` — Enable Bearer auth/RBAC guards
- `MEDICLAIM_REQUIRE_DPDP_CONSENT=true` — Enforce active DPDP consent before `/chat/explain`
- `DATABASE_URL=postgresql://...` — Activate PostgreSQL repository scaffold (requires `requirements-prod.txt`)

### 3. Start the Next.js Frontend

```bash
cd frontend
cp .env.local.example .env.local
npm install
npm run dev
```

Open `http://localhost:3000`.

### 4. Production Extras

Install optional heavy/production dependencies separately when needed:

```bash
pip install -r requirements-prod.txt
```
