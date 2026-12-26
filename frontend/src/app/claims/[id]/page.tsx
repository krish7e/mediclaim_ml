"use client";

import React, { useMemo, useState } from "react";
import Link from "next/link";
import { useParams } from "next/navigation";
import {
  AlertTriangle,
  ArrowLeft,
  Check,
  ChevronDown,
  ChevronUp,
  Copy,
  ExternalLink,
  MessageSquareText,
  Pill,
  Send,
  ShieldAlert,
  ShieldCheck,
  X,
} from "lucide-react";
import { ApiError, askClaimChat, submitClaimReview } from "@/lib/api";
import { useMediClaim } from "@/components/MediClaimProvider";
import { StripedRiskBar } from "@/components/StripedRiskBar";
import { ShapImpactChart } from "@/components/ShapImpactChart";
import { PillButton } from "@/components/PillButton";
import { OfflineBanner } from "@/components/OfflineBanner";
import {
  AiSignalBadge,
  ClaimStatusBadge,
  DarkMetaPill,
  HitlLaneBadge,
} from "@/components/StatusBadges";
import { formatCurrency, formatRiskPercent, truncateHash } from "@/lib/store";
import type { AiSignal, ChatExplainResponse } from "@/lib/types";

interface ChatTurn {
  role: "user" | "assistant";
  text: string;
  response?: ChatExplainResponse;
}

export default function ClaimInspectionPage() {
  const params = useParams<{ id: string }>();
  const claimId = decodeURIComponent(params?.id || "");
  const { getClaimById, applySealedReview } = useMediClaim();

  const record = getClaimById(claimId);

  const [reviewerId, setReviewerId] = useState("REV-DR-KUMAR");
  const [overrideReason, setOverrideReason] = useState("");
  const [reviewLoading, setReviewLoading] = useState(false);
  const [reviewError, setReviewError] = useState<string | null>(null);
  const [reviewSuccess, setReviewSuccess] = useState<string | null>(null);

  const [fhirOpen, setFhirOpen] = useState(false);
  const [copied, setCopied] = useState(false);

  const [chatOpen, setChatOpen] = useState(false);
  const [chatInput, setChatInput] = useState("");
  const [chatLoading, setChatLoading] = useState(false);
  const [chatError, setChatError] = useState<string | null>(null);
  const [chatHistory, setChatHistory] = useState<ChatTurn[]>([]);

  const fhirJson = useMemo(() => {
    if (!record) return "";
    return JSON.stringify(record.response.fhir_claim_response_draft, null, 2);
  }, [record]);

  if (!record) {
    return (
      <div className="space-y-6">
        <Link
          href="/"
          className="inline-flex items-center gap-1.5 text-xs font-bold text-charcoal hover:underline"
        >
          <ArrowLeft className="w-4 h-4" />
          Back to Dashboard
        </Link>
        <div className="rounded-[28px] bg-soft border border-border-subtle p-10 text-center space-y-4">
          <h1 className="text-2xl font-extrabold text-charcoal">
            Claim {claimId} Not Found in Session
          </h1>
          <p className="text-sm text-charcoal-muted max-w-md mx-auto">
            This backend does not expose a list-claims endpoint, so the UI shows
            claims adjudicated in this browser session. Submit a claim on{" "}
            <span className="font-semibold text-charcoal">/claims/new</span> to
            inspect it live.
          </p>
          <div className="flex justify-center">
            <PillButton variant="lime" href="/claims/new">
              Run New Adjudication
            </PillButton>
          </div>
        </div>
      </div>
    );
  }

  const { claim_input: claim, response, sealed_review: sealed } = record;
  const risk = response.ml_risk.calibrated_denial_risk;

  const handleCopyFhir = async () => {
    try {
      await navigator.clipboard.writeText(fhirJson);
      setCopied(true);
      setTimeout(() => setCopied(false), 1800);
    } catch {
      // ignore clipboard errors
    }
  };

  const handleReview = async (decision: AiSignal) => {
    if (!reviewerId.trim()) {
      setReviewError("Reviewer ID is required to seal a human decision.");
      return;
    }
    setReviewLoading(true);
    setReviewError(null);
    setReviewSuccess(null);
    try {
      const res = await submitClaimReview(claim.claim_id, {
        reviewer_id: reviewerId.trim(),
        final_decision: decision,
        override_reason: overrideReason.trim() || undefined,
      });
      applySealedReview(claim.claim_id, res);
      setReviewSuccess(
        `Sealed ${res.final_decision} by ${res.reviewer_id}. Ledger hash ${truncateHash(
          res.ledger_entry.entry_hash
        )} appended (chain_valid: ${String(res.chain_valid)}).`
      );
    } catch (err) {
      setReviewError(
        err instanceof ApiError
          ? err.detail
          : err instanceof Error
          ? err.message
          : "Failed to seal human review."
      );
    } finally {
      setReviewLoading(false);
    }
  };

  const handleAskChat = async () => {
    const q = chatInput.trim();
    if (!q) return;
    setChatLoading(true);
    setChatError(null);
    setChatHistory((prev) => [...prev, { role: "user", text: q }]);
    setChatInput("");
    try {
      const res = await askClaimChat({
        claim_id: claim.claim_id,
        question: q,
        policy_chunks: record.policy_chunks,
        ml_risk: response.ml_risk,
      });
      setChatHistory((prev) => [
        ...prev,
        { role: "assistant", text: res.answer, response: res },
      ]);
    } catch (err) {
      setChatError(
        err instanceof ApiError
          ? err.detail
          : err instanceof Error
          ? err.message
          : "Chat request failed."
      );
    } finally {
      setChatLoading(false);
    }
  };

  return (
    <div className="space-y-6 pb-36">
      {/* Top navigation & summary */}
      <div className="flex flex-wrap items-center justify-between gap-3">
        <Link
          href="/"
          className="inline-flex items-center gap-1.5 rounded-full bg-soft px-4 py-2 text-xs font-bold text-charcoal hover:bg-lime-soft transition-colors"
        >
          <ArrowLeft className="w-3.5 h-3.5" />
          Back to Queue
        </Link>

        <div className="flex items-center gap-2 flex-wrap">
          <Link
            href="/ledger"
            className="inline-flex items-center gap-1.5 rounded-full bg-soft border border-border-subtle px-4 py-2 text-xs font-bold text-charcoal hover:bg-white transition-colors"
          >
            <ShieldCheck className="w-3.5 h-3.5" />
            Ledger ({response.audit_ledger.length} entries)
          </Link>
          <button
            type="button"
            onClick={() => setChatOpen(true)}
            className="inline-flex items-center gap-1.5 rounded-full bg-charcoal px-4 py-2 text-xs font-bold text-white hover:bg-[#313633] transition-colors cursor-pointer"
          >
            <MessageSquareText className="w-3.5 h-3.5 text-lime-primary" />
            Grounded Claim Chat
          </button>
        </div>
      </div>

      {/* Claim Header with STRICT VISUAL SEPARATION */}
      <section className="rounded-[28px] bg-soft border border-border-subtle p-6 sm:p-7 space-y-4">
        <div className="flex flex-col lg:flex-row lg:items-center justify-between gap-4">
          <div className="space-y-2">
            <div className="flex items-center gap-2 flex-wrap">
              {/* Primary invariant badge: never merged with AI signal */}
              <ClaimStatusBadge sealedDecision={sealed?.final_decision} />
              {/* Secondary AI signal + HITL lane pills */}
              <AiSignalBadge signal={response.ai_signal} />
              <HitlLaneBadge lane={response.hitl_lane} />
            </div>
            <h1 className="text-3xl sm:text-4xl font-extrabold tracking-tight text-charcoal tabular-nums">
              {claim.claim_id}
            </h1>
            <div className="flex items-center gap-2 flex-wrap">
              <DarkMetaPill>ICD-10: {claim.icd10_code}</DarkMetaPill>
              {claim.cpt_code && (
                <DarkMetaPill>CPT: {claim.cpt_code}</DarkMetaPill>
              )}
              <DarkMetaPill>Patient: {claim.patient_id}</DarkMetaPill>
              <DarkMetaPill>Payer: {claim.payer_id}</DarkMetaPill>
              <DarkMetaPill>Tier: {claim.hospital_tier}</DarkMetaPill>
            </div>
          </div>

          <div className="rounded-[22px] bg-white border border-border-subtle px-5 py-4 text-left lg:text-right shrink-0">
            <div className="text-[11px] font-semibold text-charcoal-muted uppercase tracking-wider">
              Requested Amount
            </div>
            <div className="text-3xl font-extrabold text-charcoal tabular-nums">
              {formatCurrency(claim.requested_amount)}
            </div>
            <div className="text-xs text-charcoal-muted tabular-nums">
              Remaining SI: {formatCurrency(claim.sum_insured_remaining)}
            </div>
          </div>
        </div>

        {/* Deterministic Rule Reasons */}
        {response.reasons && response.reasons.length > 0 && (
          <div className="pt-3 border-t border-border-subtle flex items-start gap-2 flex-wrap">
            <span className="text-xs font-bold text-charcoal-muted mr-1 mt-0.5">
              Rule Reasons:
            </span>
            {response.reasons.map((r, i) => (
              <span
                key={i}
                className="rounded-full bg-white border border-border-subtle px-3 py-1 text-xs font-medium text-charcoal"
              >
                {r}
              </span>
            ))}
          </div>
        )}
      </section>

      {reviewError && (
        <OfflineBanner title="Review Sealing Error" error={reviewError} />
      )}
      {reviewSuccess && (
        <div className="rounded-[22px] bg-lime-primary border border-charcoal/10 p-4 text-sm font-semibold text-charcoal flex items-center gap-3">
          <ShieldCheck className="w-5 h-5 shrink-0" />
          <span>{reviewSuccess}</span>
        </div>
      )}

      {/* Main Grid: Charcoal ML Risk & SHAP + Citations & Safety */}
      <div className="grid grid-cols-1 lg:grid-cols-12 gap-6 items-start">
        {/* Left: Charcoal ML Risk & SHAP Card */}
        <section className="lg:col-span-6 rounded-[28px] bg-charcoal text-white p-6 sm:p-7 space-y-6">
          <div className="flex items-start justify-between gap-3 flex-wrap">
            <div>
              <div className="text-xs font-semibold text-white/65 uppercase tracking-wider">
                Calibrated Denial / Query Risk
              </div>
              <div className="mt-1 text-5xl sm:text-6xl font-bold tracking-tight tabular-nums leading-none">
                {(risk * 100).toFixed(1)}
                <span className="text-2xl font-light text-white/70 ml-0.5">
                  %
                </span>
              </div>
            </div>
            <span className="rounded-full bg-white/10 px-3 py-1.5 text-xs font-semibold text-lime-primary tabular-nums">
              Model: {response.ml_risk.model_version}
            </span>
          </div>

          <StripedRiskBar
            value={risk}
            bubbleLabel={formatRiskPercent(risk)}
            showThresholds
          />

          <p className="text-xs text-white/70 italic border-t border-white/10 pt-3">
            ML risk estimate — supports human review, not a final decision.
          </p>

          <div className="space-y-3">
            <h2 className="text-base font-bold text-white">
              SHAP Feature Impact Drivers
            </h2>
            <ShapImpactChart drivers={response.ml_risk.top_shap_drivers} />
          </div>
        </section>

        {/* Right: Citations, Hallucination Drop Banner, Drug Safety & FHIR */}
        <div className="lg:col-span-6 space-y-6">
          {/* Hallucination Drop Warning Banner */}
          {response.dropped_unverified_quotes > 0 && (
            <div className="rounded-[24px] bg-red-bg border border-red-accent/40 p-5 flex items-start gap-3">
              <div className="shrink-0 w-10 h-10 rounded-full bg-red-accent flex items-center justify-center">
                <ShieldAlert className="w-5 h-5 text-white" />
              </div>
              <div>
                <div className="text-sm font-extrabold text-red-text">
                  {response.dropped_unverified_quotes} AI quote(s) failed
                  server-side substring verification and were dropped.
                </div>
                <p className="mt-1 text-xs text-red-text/85">
                  Only literal verified substrings present in the source policy
                  chunks are shown below. Potential hallucinations are blocked
                  and logged in the audit ledger.
                </p>
              </div>
            </div>
          )}

          {/* Verified Citations Panel */}
          <section className="rounded-[28px] bg-white border border-border-subtle p-6 space-y-4">
            <div className="flex items-center justify-between gap-2">
              <h2 className="text-lg font-extrabold text-charcoal">
                Verified Policy Citations ({response.verified_citations.length})
              </h2>
              <DarkMetaPill>
                Chain: {response.chain_valid ? "VALID" : "INVALID"}
              </DarkMetaPill>
            </div>

            {response.verified_citations.length === 0 ? (
              <div className="rounded-[20px] bg-soft p-5 text-xs text-charcoal-muted">
                No verified policy citations attached to this adjudication.
              </div>
            ) : (
              <div className="space-y-3">
                {response.verified_citations.map((cit, idx) => (
                  <div
                    key={`${cit.chunk_id}-${idx}`}
                    className="rounded-[20px] bg-soft border border-border-subtle p-4 space-y-2"
                  >
                    <div className="flex items-center gap-1.5 flex-wrap">
                      <DarkMetaPill>Chunk: {cit.chunk_id}</DarkMetaPill>
                      <DarkMetaPill>Page {cit.page_no}</DarkMetaPill>
                    </div>
                    <blockquote className="text-sm text-charcoal leading-relaxed border-l-2 border-lime-primary pl-3">
                      &ldquo;{cit.quote}&rdquo;
                    </blockquote>
                  </div>
                ))}
              </div>
            )}
          </section>

          {/* Drug-Interaction Safety Card */}
          <section className="rounded-[28px] bg-soft border border-border-subtle p-6 space-y-4">
            <div className="flex items-start justify-between gap-3">
              <div>
                <h2 className="text-lg font-extrabold text-charcoal flex items-center gap-2">
                  <Pill className="w-4 h-4 text-charcoal" />
                  Drug-Interaction Safety ({response.drug_flags.length})
                </h2>
                <p className="text-[11px] font-semibold text-charcoal-muted mt-0.5">
                  Decision-support evidence — not a substitute for clinician
                  review
                </p>
              </div>
              {claim.medications.length > 0 && (
                <DarkMetaPill>
                  {claim.medications.length} med(s)
                </DarkMetaPill>
              )}
            </div>

            {response.drug_flags.length === 0 ? (
              <div className="rounded-[18px] bg-white border border-border-subtle p-4 text-xs text-charcoal-muted">
                No RxNav / openFDA warnings flagged for{" "}
                {claim.medications.length > 0
                  ? claim.medications.join(", ")
                  : "this claim"}
                .
              </div>
            ) : (
              <div className="space-y-2.5">
                {response.drug_flags.map((flag, i) => {
                  const severity = String(flag.severity || "info").toUpperCase();
                  const isSevere = severity === "SEVERE";
                  const url = String(flag.source_url || flag.url || "");
                  return (
                    <div
                      key={i}
                      className={`rounded-[18px] p-4 border text-xs space-y-1.5 ${
                        isSevere
                          ? "bg-red-bg border-red-accent/30 text-red-text"
                          : "bg-amber-bg border-amber-accent/30 text-amber-text"
                      }`}
                    >
                      <div className="flex items-center justify-between gap-2 flex-wrap">
                        <span className="font-bold flex items-center gap-1.5">
                          <AlertTriangle className="w-3.5 h-3.5" />
                          {severity} {flag.drug ? `• ${String(flag.drug)}` : ""}
                        </span>
                        {flag.source ? (
                          <span className="font-mono text-[10px] opacity-80">
                            {String(flag.source)}
                          </span>
                        ) : null}
                      </div>
                      <p className="leading-relaxed">
                        {String(
                          flag.message ||
                            flag.description ||
                            JSON.stringify(flag)
                        )}
                      </p>
                      {url && (
                        <a
                          href={url}
                          target="_blank"
                          rel="noreferrer"
                          className="inline-flex items-center gap-1 font-bold underline"
                        >
                          Source Label <ExternalLink className="w-3 h-3" />
                        </a>
                      )}
                    </div>
                  );
                })}
              </div>
            )}
          </section>

          {/* Collapsible FHIR Draft Drawer */}
          <section className="rounded-[28px] bg-white border border-border-subtle overflow-hidden">
            <button
              type="button"
              onClick={() => setFhirOpen((prev) => !prev)}
              className="w-full px-6 py-4 flex items-center justify-between gap-3 hover:bg-soft transition-colors cursor-pointer"
            >
              <div className="flex items-center gap-2">
                <DarkMetaPill>FHIR Draft</DarkMetaPill>
                <span className="text-sm font-bold text-charcoal">
                  ClaimResponse Skeleton
                </span>
              </div>
              {fhirOpen ? (
                <ChevronUp className="w-4 h-4 text-charcoal" />
              ) : (
                <ChevronDown className="w-4 h-4 text-charcoal" />
              )}
            </button>
            {fhirOpen && (
              <div className="border-t border-border-subtle p-4 bg-charcoal text-white space-y-3">
                <div className="flex items-center justify-between">
                  <span className="text-[11px] font-mono text-white/60">
                    fhir_claim_response_draft
                  </span>
                  <button
                    type="button"
                    onClick={handleCopyFhir}
                    className="inline-flex items-center gap-1.5 rounded-full bg-white/10 hover:bg-white/20 px-3 py-1 text-xs font-semibold cursor-pointer"
                  >
                    {copied ? (
                      <>
                        <Check className="w-3.5 h-3.5 text-lime-primary" />
                        Copied
                      </>
                    ) : (
                      <>
                        <Copy className="w-3.5 h-3.5" />
                        Copy JSON
                      </>
                    )}
                  </button>
                </div>
                <pre className="text-[11px] font-mono text-lime-soft overflow-x-auto max-h-80 leading-relaxed">
                  {fhirJson}
                </pre>
              </div>
            )}
          </section>
        </div>
      </div>

      {/* Bottom Sticky Charcoal HITL Action Bar */}
      <div className="fixed bottom-20 md:bottom-4 left-1/2 -translate-x-1/2 z-30 w-[calc(100%-2rem)] max-w-[1160px]">
        <div className="rounded-[28px] md:rounded-full bg-charcoal text-white p-3 sm:px-5 sm:py-3 shadow-xl border border-white/10 flex flex-col lg:flex-row lg:items-center gap-3">
          <div className="flex flex-col sm:flex-row items-stretch sm:items-center gap-2 flex-1 min-w-0">
            <input
              type="text"
              value={reviewerId}
              onChange={(e) => setReviewerId(e.target.value)}
              placeholder="Reviewer ID"
              className="rounded-full bg-white/10 border border-white/15 px-3.5 py-2 text-xs font-semibold text-white placeholder:text-white/50 focus:outline-none focus:border-lime-primary sm:w-36"
            />
            <input
              type="text"
              value={overrideReason}
              onChange={(e) => setOverrideReason(e.target.value)}
              placeholder="Note / override reason (optional)"
              className="flex-1 rounded-full bg-white/10 border border-white/15 px-3.5 py-2 text-xs text-white placeholder:text-white/50 focus:outline-none focus:border-lime-primary min-w-0"
            />
          </div>

          <div className="flex items-center gap-2 flex-wrap justify-end shrink-0">
            <PillButton
              variant="lime"
              size="sm"
              disabled={reviewLoading}
              onClick={() => handleReview("APPROVE")}
            >
              Confirm Approve
            </PillButton>
            <PillButton
              variant="red"
              size="sm"
              disabled={reviewLoading}
              onClick={() => handleReview("DENY")}
            >
              Confirm Deny
            </PillButton>
            <PillButton
              variant="amber"
              size="sm"
              disabled={reviewLoading}
              onClick={() => handleReview("REQUEST_INFO")}
            >
              Request Info
            </PillButton>
          </div>
        </div>
      </div>

      {/* Grounded Claim Chat Slide-Over */}
      {chatOpen && (
        <div
          className="fixed inset-0 z-50 bg-charcoal/40 backdrop-blur-xs flex justify-end"
          onClick={() => setChatOpen(false)}
        >
          <div
            className="w-full max-w-md bg-white h-full shadow-2xl flex flex-col border-l border-border-subtle"
            onClick={(e) => e.stopPropagation()}
          >
            <div className="px-5 py-4 bg-charcoal text-white flex items-center justify-between">
              <div>
                <div className="text-sm font-bold flex items-center gap-2">
                  <MessageSquareText className="w-4 h-4 text-lime-primary" />
                  Grounded Claim Chat
                </div>
                <div className="text-[11px] text-white/60">
                  POST /chat/explain • {claim.claim_id}
                </div>
              </div>
              <button
                type="button"
                onClick={() => setChatOpen(false)}
                className="p-1.5 rounded-full hover:bg-white/10 cursor-pointer"
              >
                <X className="w-4 h-4" />
              </button>
            </div>

            <div className="flex-1 overflow-y-auto p-4 space-y-3 bg-soft/60">
              {chatHistory.length === 0 && (
                <div className="rounded-[20px] bg-white border border-border-subtle p-4 text-xs text-charcoal-muted leading-relaxed">
                  Ask why this claim received its calibrated risk score or which
                  verified policy clauses apply. Unverified clauses are never
                  stated.
                </div>
              )}
              {chatHistory.map((turn, idx) => (
                <div
                  key={idx}
                  className={`rounded-[20px] p-3.5 text-xs leading-relaxed space-y-2 ${
                    turn.role === "user"
                      ? "bg-charcoal text-white ml-8"
                      : "bg-white border border-border-subtle text-charcoal mr-4"
                  }`}
                >
                  <p>{turn.text}</p>
                  {turn.response && (
                    <div className="space-y-2 pt-2 border-t border-border-subtle">
                      {turn.response.refused_unverified_clauses && (
                        <div className="rounded-xl bg-amber-bg text-amber-text px-2.5 py-1.5 text-[11px] font-semibold">
                          Unverified clauses refused / insufficient verified
                          source evidence.
                        </div>
                      )}
                      {turn.response.verified_citations.length > 0 && (
                        <div className="flex flex-wrap gap-1">
                          {turn.response.verified_citations.map((c, ci) => (
                            <DarkMetaPill key={ci}>
                              {c.chunk_id} • p.{c.page_no}
                            </DarkMetaPill>
                          ))}
                        </div>
                      )}
                    </div>
                  )}
                </div>
              ))}
              {chatError && (
                <div className="rounded-[18px] bg-red-bg text-red-text p-3 text-xs">
                  {chatError}
                </div>
              )}
            </div>

            <div className="p-3 bg-white border-t border-border-subtle flex items-center gap-2">
              <input
                type="text"
                value={chatInput}
                onChange={(e) => setChatInput(e.target.value)}
                onKeyDown={(e) => {
                  if (e.key === "Enter") void handleAskChat();
                }}
                placeholder="Ask about citations or risk drivers..."
                className="flex-1 rounded-full bg-soft border border-border-subtle px-4 py-2 text-xs text-charcoal focus:outline-none focus:border-charcoal"
              />
              <button
                type="button"
                disabled={chatLoading || !chatInput.trim()}
                onClick={handleAskChat}
                className="w-9 h-9 rounded-full bg-charcoal text-lime-primary flex items-center justify-center disabled:opacity-50 cursor-pointer"
              >
                <Send className="w-4 h-4" />
              </button>
            </div>
          </div>
        </div>
      )}
    </div>
  );
}
