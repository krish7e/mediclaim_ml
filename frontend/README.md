# MediClaim Frontend

Next.js (App Router, TypeScript, Tailwind CSS) dashboard for the **MediClaim** ML-powered health-insurance prior-authorization platform.

## Setup

1. Copy the environment example:

   ```bash
   cp .env.local.example .env.local
   ```

   Adjust `NEXT_PUBLIC_MEDICLAIM_API_URL` if your FastAPI backend is not running at `http://127.0.0.1:8000`.

2. Install dependencies:

   ```bash
   npm install
   ```

3. Start the development server (on `http://localhost:3000`, which matches the backend's default CORS allowlist):

   ```bash
   npm run dev
   ```

4. Build for production:

   ```bash
   npm run build
   npm start
   ```

## Routes

- `/` — Overview Dashboard (Hospital / Patient portal toggle, live `/health` status, threshold gauge, and recent claims queue)
- `/intake` — Patient Portal PDF upload, live Docling/fallback OCR via `POST /intake/extract`, quality metrics, chunk provenance, and editable code candidates
- `/claims/new` — Hospital Portal adjudication runner (`POST /adjudicate`) with clearly labeled Demo Test Inputs (Clean Claim & Hallucinated-Quote Drill)
- `/claims/[id]` — Claim inspection view with strict `Claim Status` vs `AI Signal` separation, SHAP feature impact chart, verified citations, hallucination drop banner, drug-safety flags, FHIR draft drawer, grounded chat slide-over, and sticky HITL review action bar (`POST /claims/{claim_id}/review`)
- `/ledger` — Tamper-evident SHA-256 hash-chained audit ledger with live `POST /ledger/verify` and a 1-Byte Tamper Test toggle
- `/chat` — Standalone Grounded Claim Chat wired to `POST /chat/explain`
