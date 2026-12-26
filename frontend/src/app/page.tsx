"use client";

import React from "react";
import Link from "next/link";
import {
  Activity,
  FileText,
  FileUp,
  Scale,
  ShieldAlert,
  ShieldCheck,
  Sparkles,
} from "lucide-react";
import { useMediClaim } from "@/components/MediClaimProvider";
import { StripedRiskBar } from "@/components/StripedRiskBar";
import { PillButton } from "@/components/PillButton";
import { OfflineBanner } from "@/components/OfflineBanner";
import {
  AiSignalBadge,
  ClaimStatusBadge,
  DarkMetaPill,
  HitlLaneBadge,
} from "@/components/StatusBadges";
import { formatCurrency, formatRiskPercent } from "@/lib/store";

export default function OverviewDashboardPage() {
  const {
    portalMode,
    setPortalMode,
    health,
    healthLoading,
    healthError,
    refreshHealth,
    claims,
  } = useMediClaim();

  const latestClaim = claims[0];
  const averageRisk =
    claims.length > 0
      ? claims.reduce(
          (acc, c) => acc + c.response.ml_risk.calibrated_denial_risk,
          0
        ) / claims.length
      : 0.184;
  const heroRisk = latestClaim
    ? latestClaim.response.ml_risk.calibrated_denial_risk
    : averageRisk;
  const heroAmount = latestClaim
    ? latestClaim.claim_input.requested_amount
    : 0;
  const pendingCount = claims.filter((c) => !c.sealed_review).length;
  const droppedTotal = claims.reduce(
    (acc, c) => acc + (c.response.dropped_unverified_quotes || 0),
    0
  );

  return (
    <div className="space-y-6">
      {/* Hero Wash Header */}
      <section className="hero-wash rounded-[32px] border border-border-subtle/70 p-6 sm:p-8 lg:p-10">
        <div className="flex flex-col lg:flex-row lg:items-center justify-between gap-6">
          <div className="space-y-3 max-w-2xl">
            <div className="flex items-center gap-2 flex-wrap">
              <span className="inline-flex items-center gap-1.5 rounded-full bg-white px-3.5 py-1 text-xs font-bold text-charcoal border border-border-subtle/80">
                <Activity className="w-3.5 h-3.5 text-charcoal" />
                {healthLoading
                  ? "Connecting to /health..."
                  : health?.ready
                  ? `API Ready • ${health.model_version}`
                  : "API Offline"}
              </span>
              {health?.coding_profile && (
                <DarkMetaPill>Profile: {health.coding_profile}</DarkMetaPill>
              )}
              {health?.claim_status_invariant && (
                <span className="inline-flex items-center rounded-full bg-charcoal/10 px-3 py-1 text-[11px] font-bold text-charcoal">
                  Invariant: {health.claim_status_invariant}
                </span>
              )}
            </div>

            <h1 className="text-3xl sm:text-4xl lg:text-5xl font-extrabold tracking-tight text-charcoal leading-[1.1]">
              MediClaim Control
            </h1>
            <p className="text-sm sm:text-base text-charcoal-muted max-w-xl leading-relaxed">
              Calibrated prior-authorization risk scoring, server-verified
              policy citations, drug-safety alerts, and tamper-evident audit
              chains—every AI signal remains pending human approval.
            </p>
          </div>

          {/* Portal Toggle Pill */}
          <div className="flex flex-col sm:items-end gap-3 shrink-0">
            <div
              role="tablist"
              aria-label="Portal view toggle"
              className="inline-flex items-center rounded-full bg-charcoal p-1.5"
            >
              <button
                type="button"
                role="tab"
                aria-selected={portalMode === "hospital"}
                onClick={() => setPortalMode("hospital")}
                className={`rounded-full px-5 py-2 text-xs font-bold transition-all cursor-pointer ${
                  portalMode === "hospital"
                    ? "bg-lime-primary text-charcoal"
                    : "text-white/80 hover:text-white"
                }`}
              >
                Hospital Portal
              </button>
              <button
                type="button"
                role="tab"
                aria-selected={portalMode === "patient"}
                onClick={() => setPortalMode("patient")}
                className={`rounded-full px-5 py-2 text-xs font-bold transition-all cursor-pointer ${
                  portalMode === "patient"
                    ? "bg-lime-primary text-charcoal"
                    : "text-white/80 hover:text-white"
                }`}
              >
                Patient Portal
              </button>
            </div>
            <div className="text-xs text-charcoal-muted">
              {portalMode === "hospital"
                ? "Reviewer adjudication, SHAP inspection & HITL sealing"
                : "Upload clinical PDFs for live OCR & code extraction"}
            </div>
          </div>
        </div>
      </section>

      {/* Live Backend Error Banner (zero silent fake fallbacks) */}
      {healthError && (
        <OfflineBanner
          title="FastAPI Backend Unreachable"
          error={healthError}
          onRetry={refreshHealth}
          retrying={healthLoading}
        />
      )}

      {/* Main Split: Left Charcoal Hero Card + Right Queue Grid */}
      <div className="grid grid-cols-1 lg:grid-cols-12 gap-6 items-start">
        {/* Left Charcoal Hero Card */}
        <section className="lg:col-span-5 rounded-[28px] bg-charcoal text-white p-6 sm:p-7 flex flex-col justify-between gap-6">
          <div className="space-y-4">
            <div className="flex items-center justify-between gap-3">
              <span className="text-xs font-semibold text-white/70 uppercase tracking-wider">
                {latestClaim
                  ? "Latest Calibrated Risk"
                  : "HITL Risk Threshold Scale"}
              </span>
              <span className="inline-flex items-center gap-1 rounded-full bg-white/10 px-2.5 py-1 text-[11px] font-semibold text-lime-primary tabular-nums">
                {health?.model_version || "lgbm-v0.1.0"}
              </span>
            </div>

            <div className="flex items-baseline justify-between gap-4 flex-wrap">
              <div>
                <div className="text-5xl sm:text-6xl font-bold tracking-tight tabular-nums leading-none">
                  {(heroRisk * 100).toFixed(1)}
                  <span className="text-2xl sm:text-3xl font-light text-white/70 ml-0.5">
                    %
                  </span>
                </div>
                <p className="mt-2 text-xs text-white/65">
                  {latestClaim
                    ? `Claim ${latestClaim.claim_id} • ${latestClaim.response.hitl_lane}`
                    : "Preview scale (no adjudicated claims in session yet)"}
                </p>
              </div>
              {latestClaim && (
                <div className="text-right">
                  <div className="text-[11px] text-white/55">Requested</div>
                  <div className="text-2xl font-bold tabular-nums text-lime-primary">
                    {formatCurrency(heroAmount)}
                  </div>
                </div>
              )}
            </div>

            <StripedRiskBar
              value={heroRisk}
              bubbleLabel={formatRiskPercent(heroRisk)}
              showThresholds
            />
          </div>

          <div className="space-y-3 pt-2 border-t border-white/10">
            <div className="grid grid-cols-3 gap-2.5 text-center">
              <div className="rounded-[18px] bg-white/[0.06] py-3 px-2">
                <div className="text-xl font-bold tabular-nums">
                  {claims.length}
                </div>
                <div className="text-[11px] text-white/60">Session Claims</div>
              </div>
              <div className="rounded-[18px] bg-white/[0.06] py-3 px-2">
                <div className="text-xl font-bold tabular-nums text-lime-primary">
                  {pendingCount}
                </div>
                <div className="text-[11px] text-white/60">Pending HITL</div>
              </div>
              <div className="rounded-[18px] bg-white/[0.06] py-3 px-2">
                <div
                  className={`text-xl font-bold tabular-nums ${
                    droppedTotal > 0 ? "text-[#fca5a5]" : "text-white"
                  }`}
                >
                  {droppedTotal}
                </div>
                <div className="text-[11px] text-white/60">Dropped Quotes</div>
              </div>
            </div>

            <PillButton
              variant="white"
              size="lg"
              fullWidth
              href={portalMode === "patient" ? "/intake" : "/claims/new"}
            >
              {portalMode === "patient"
                ? "Upload Clinical PDF"
                : "Start New Claim"}
            </PillButton>
          </div>
        </section>

        {/* Right Queue Grid */}
        <section className="lg:col-span-7 space-y-5">
          <div className="flex items-center justify-between gap-4">
            <div>
              <h2 className="text-xl font-extrabold tracking-tight text-charcoal">
                {portalMode === "patient"
                  ? "Patient Intake Workspace"
                  : "Priority Review Queue"}
              </h2>
              <p className="text-xs text-charcoal-muted">
                {portalMode === "patient"
                  ? "4-step document extraction pipeline with provenance & editable code candidates."
                  : "Real backend adjudications from this browser session. No mock approvals."}
              </p>
            </div>
            <Link
              href="/claims/new"
              className="text-xs font-bold text-charcoal underline underline-offset-4 hover:opacity-75 shrink-0"
            >
              + New Adjudication
            </Link>
          </div>

          {portalMode === "patient" ? (
            <div className="grid grid-cols-1 md:grid-cols-2 gap-4">
              {/* Featured Lime Card */}
              <div className="md:col-span-2 rounded-[28px] bg-lime-primary p-6 sm:p-7 flex flex-col justify-between gap-5">
                <div className="flex items-start justify-between gap-4">
                  <div className="space-y-2">
                    <span className="inline-flex items-center gap-1.5 rounded-full bg-white px-3 py-1 text-xs font-bold text-charcoal">
                      <Sparkles className="w-3.5 h-3.5" />
                      Live OCR & Code Linking
                    </span>
                    <h3 className="text-2xl font-extrabold text-charcoal leading-tight">
                      Submit Discharge Summary or Policy PDF
                    </h3>
                    <p className="text-sm text-charcoal/80 max-w-lg">
                      Extracts layout-aware chunks with SHA-256 provenance via{" "}
                      <span className="font-bold">POST /intake/extract</span>{" "}
                      and surfaces editable ICD-10, CPT, HBP, RxNorm, and
                      SNOMED_CT candidates.
                    </p>
                  </div>
                  <div className="shrink-0 w-12 h-12 rounded-2xl bg-white/70 border border-charcoal/10 flex items-center justify-center">
                    <FileUp className="w-6 h-6 text-charcoal" />
                  </div>
                </div>
                <PillButton variant="white" size="lg" fullWidth href="/intake">
                  Open Document Intake
                </PillButton>
              </div>

              <div className="rounded-[24px] bg-soft border border-border-subtle p-5 flex flex-col justify-between gap-4">
                <div>
                  <div className="flex items-center justify-between mb-3">
                    <DarkMetaPill>Step 1 → 4</DarkMetaPill>
                    <ShieldCheck className="w-5 h-5 text-charcoal" />
                  </div>
                  <h4 className="text-base font-bold text-charcoal">
                    Provenance-Preserving Chunks
                  </h4>
                  <p className="mt-1 text-xs text-charcoal-muted leading-relaxed">
                    Every extracted span keeps its exact page number, chunk ID,
                    and character offsets for audit-grade verification.
                  </p>
                </div>
                <Link
                  href="/ledger"
                  className="text-xs font-bold text-charcoal hover:underline"
                >
                  Inspect Audit Ledger →
                </Link>
              </div>

              <div className="rounded-[24px] bg-soft border border-border-subtle p-5 flex flex-col justify-between gap-4">
                <div>
                  <div className="flex items-center justify-between mb-3">
                    <DarkMetaPill>Grounded AI</DarkMetaPill>
                    <FileText className="w-5 h-5 text-charcoal" />
                  </div>
                  <h4 className="text-base font-bold text-charcoal">
                    Explainable Claim Chat
                  </h4>
                  <p className="mt-1 text-xs text-charcoal-muted leading-relaxed">
                    Ask questions grounded strictly in verified literal policy
                    quotes and SHAP risk drivers.
                  </p>
                </div>
                <Link
                  href="/chat"
                  className="text-xs font-bold text-charcoal hover:underline"
                >
                  Open Claim Chat →
                </Link>
              </div>
            </div>
          ) : claims.length === 0 ? (
            /* Featured Lime Empty-State Action Card */
            <div className="grid grid-cols-1 md:grid-cols-2 gap-4">
              <div className="md:col-span-2 rounded-[28px] bg-lime-primary p-6 sm:p-7 space-y-5">
                <div className="flex items-start justify-between gap-4">
                  <div className="space-y-2">
                    <span className="inline-flex items-center rounded-full bg-white px-3 py-1 text-xs font-bold text-charcoal">
                      Top Priority
                    </span>
                    <h3 className="text-2xl sm:text-3xl font-extrabold text-charcoal tracking-tight">
                      Run Your First Live Adjudication
                    </h3>
                    <p className="text-sm text-charcoal/80 max-w-lg">
                      Submit a clean claim or run the hallucinated-quote drill
                      directly against the live FastAPI{" "}
                      <span className="font-mono font-bold">/adjudicate</span>{" "}
                      endpoint to inspect SHAP drivers, citations, and ledger
                      hashes.
                    </p>
                  </div>
                  <div className="shrink-0 w-12 h-12 rounded-2xl border-2 border-charcoal/80 flex items-center justify-center bg-white/40">
                    <ShieldCheck className="w-6 h-6 text-charcoal" />
                  </div>
                </div>
                <div className="flex items-center gap-2 flex-wrap">
                  <DarkMetaPill>ICD-10 / CPT</DarkMetaPill>
                  <DarkMetaPill>SHAP Drivers</DarkMetaPill>
                  <DarkMetaPill>SHA-256 Ledger</DarkMetaPill>
                </div>
                <PillButton
                  variant="white"
                  size="lg"
                  fullWidth
                  href="/claims/new"
                >
                  Open Adjudication Runner
                </PillButton>
              </div>

              <div className="rounded-[24px] bg-soft border border-border-subtle p-5 space-y-3">
                <div className="flex items-center justify-between">
                  <DarkMetaPill>Patient Intake</DarkMetaPill>
                  <FileUp className="w-5 h-5 text-charcoal" />
                </div>
                <div className="text-lg font-bold text-charcoal">
                  PDF OCR Extraction
                </div>
                <p className="text-xs text-charcoal-muted">
                  Extract document chunks and inspect quality ratios from real
                  PDF uploads.
                </p>
                <PillButton variant="white" size="sm" fullWidth href="/intake">
                  Go to Intake
                </PillButton>
              </div>

              <div className="rounded-[24px] bg-soft border border-border-subtle p-5 space-y-3">
                <div className="flex items-center justify-between">
                  <DarkMetaPill>Audit Chain</DarkMetaPill>
                  <Scale className="w-5 h-5 text-charcoal" />
                </div>
                <div className="text-lg font-bold text-charcoal">
                  Tamper Verification
                </div>
                <p className="text-xs text-charcoal-muted">
                  Verify SHA-256 hash chaining live via POST /ledger/verify.
                </p>
                <PillButton variant="white" size="sm" fullWidth href="/ledger">
                  Verify Ledger
                </PillButton>
              </div>
            </div>
          ) : (
            <div className="grid grid-cols-1 md:grid-cols-2 gap-4">
              {claims.map((record, idx) => {
                const isFeatured = idx === 0;
                const risk = record.response.ml_risk.calibrated_denial_risk;
                const dropped = record.response.dropped_unverified_quotes;
                return (
                  <div
                    key={record.claim_id}
                    className={`rounded-[28px] p-6 flex flex-col justify-between gap-4 border ${
                      isFeatured
                        ? "md:col-span-2 bg-lime-primary border-lime-primary"
                        : "bg-soft border-border-subtle"
                    }`}
                  >
                    <div className="space-y-3">
                      <div className="flex items-start justify-between gap-3">
                        <div className="flex items-center gap-2 flex-wrap">
                          <ClaimStatusBadge
                            sealedDecision={record.sealed_review?.final_decision}
                          />
                          <HitlLaneBadge lane={record.response.hitl_lane} />
                        </div>
                        <div
                          className={`shrink-0 w-10 h-10 rounded-full flex items-center justify-center border ${
                            isFeatured
                              ? "border-charcoal/25 bg-white/60"
                              : "border-border-subtle bg-white"
                          }`}
                        >
                          {dropped > 0 ? (
                            <ShieldAlert className="w-5 h-5 text-red-accent" />
                          ) : (
                            <ShieldCheck className="w-5 h-5 text-charcoal" />
                          )}
                        </div>
                      </div>

                      <div>
                        <div className="text-xl sm:text-2xl font-extrabold text-charcoal tracking-tight tabular-nums">
                          {record.claim_id}
                        </div>
                        <div className="mt-1 flex items-center gap-2 flex-wrap text-xs font-medium text-charcoal/80 tabular-nums">
                          <span>
                            {formatCurrency(
                              record.claim_input.requested_amount
                            )}
                          </span>
                          <span>•</span>
                          <span>Patient {record.claim_input.patient_id}</span>
                          <span>•</span>
                          <span>{record.claim_input.claim_type}</span>
                        </div>
                      </div>

                      <div className="flex items-center gap-1.5 flex-wrap">
                        <DarkMetaPill>
                          ICD-10: {record.claim_input.icd10_code}
                        </DarkMetaPill>
                        <DarkMetaPill>
                          Risk: {formatRiskPercent(risk)}
                        </DarkMetaPill>
                        <AiSignalBadge signal={record.response.ai_signal} />
                        {dropped > 0 && (
                          <span className="inline-flex items-center rounded-full bg-red-bg px-2.5 py-1 text-[11px] font-bold text-red-text">
                            {dropped} Dropped Quote(s)
                          </span>
                        )}
                      </div>
                    </div>

                    <PillButton
                      variant="white"
                      size={isFeatured ? "lg" : "md"}
                      fullWidth
                      href={`/claims/${encodeURIComponent(record.claim_id)}`}
                    >
                      Inspect & Review Claim
                    </PillButton>
                  </div>
                );
              })}
            </div>
          )}
        </section>
      </div>
    </div>
  );
}
