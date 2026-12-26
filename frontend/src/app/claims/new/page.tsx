"use client";

import React, { useState } from "react";
import { useRouter } from "next/navigation";
import { FlaskConical, ShieldAlert, Sparkles } from "lucide-react";
import { ApiError, adjudicateClaim } from "@/lib/api";
import {
  buildCleanDemoClaimInput,
  buildHallucinatedQuoteDrillInput,
} from "@/lib/demo-inputs";
import { useMediClaim } from "@/components/MediClaimProvider";
import { OfflineBanner } from "@/components/OfflineBanner";
import { PillButton } from "@/components/PillButton";
import { DarkMetaPill } from "@/components/StatusBadges";
import type { AdjudicateRequestPayload } from "@/lib/types";

export default function NewClaimAdjudicationPage() {
  const router = useRouter();
  const { upsertClaim } = useMediClaim();

  const [payloadText, setPayloadText] = useState<string>(() =>
    JSON.stringify(buildCleanDemoClaimInput(), null, 2)
  );
  const [submitting, setSubmitting] = useState(false);
  const [error, setError] = useState<string | null>(null);
  const [activePreset, setActivePreset] = useState<string>(
    "Clean Demo Claim Input"
  );

  const loadClean = () => {
    setPayloadText(JSON.stringify(buildCleanDemoClaimInput(), null, 2));
    setActivePreset("Clean Demo Claim Input");
    setError(null);
  };

  const loadHallucinationDrill = () => {
    setPayloadText(
      JSON.stringify(buildHallucinatedQuoteDrillInput(), null, 2)
    );
    setActivePreset("Hallucinated-Quote Drill Input");
    setError(null);
  };

  const runAdjudicate = async (overridePayload?: AdjudicateRequestPayload) => {
    setError(null);
    let parsed: AdjudicateRequestPayload;
    try {
      parsed =
        overridePayload ??
        (JSON.parse(payloadText) as AdjudicateRequestPayload);
    } catch (err) {
      setError(
        `Invalid JSON payload: ${
          err instanceof Error ? err.message : "parse error"
        }`
      );
      return;
    }

    setSubmitting(true);
    try {
      const response = await adjudicateClaim(parsed);
      upsertClaim({
        claimInput: parsed.claim,
        response,
        policyChunks: parsed.policy_chunks,
      });
      router.push(`/claims/${encodeURIComponent(response.claim_id)}`);
    } catch (err) {
      setError(
        err instanceof ApiError
          ? err.detail
          : err instanceof Error
          ? err.message
          : "Adjudication request failed."
      );
    } finally {
      setSubmitting(false);
    }
  };

  return (
    <div className="space-y-6">
      {/* Header */}
      <section className="rounded-[28px] bg-soft border border-border-subtle p-6 sm:p-8 flex flex-col lg:flex-row lg:items-center justify-between gap-6">
        <div className="space-y-2 max-w-2xl">
          <div className="flex items-center gap-2 flex-wrap">
            <DarkMetaPill>Hospital Portal</DarkMetaPill>
            <span className="inline-flex items-center rounded-full bg-white border border-border-subtle px-3 py-1 text-xs font-semibold text-charcoal">
              POST /adjudicate
            </span>
          </div>
          <h1 className="text-3xl font-extrabold tracking-tight text-charcoal">
            Run ML Adjudication
          </h1>
          <p className="text-sm text-charcoal-muted">
            Submit a structured claim payload directly to the live FastAPI
            adjudication engine. Demo buttons strictly populate{" "}
            <strong className="text-charcoal">Demo Test Inputs</strong> sent
            to the real backend—never fake responses.
          </p>
        </div>

        <div className="flex flex-wrap gap-2.5">
          <button
            type="button"
            onClick={loadClean}
            className="inline-flex items-center gap-2 rounded-full bg-lime-primary px-4 py-2.5 text-xs font-bold text-charcoal hover:brightness-95 transition cursor-pointer"
          >
            <Sparkles className="w-4 h-4" />
            Load Clean Demo Claim
          </button>
          <button
            type="button"
            onClick={loadHallucinationDrill}
            className="inline-flex items-center gap-2 rounded-full bg-red-bg border border-red-accent/30 px-4 py-2.5 text-xs font-bold text-red-text hover:bg-[#fecaca] transition cursor-pointer"
          >
            <ShieldAlert className="w-4 h-4 text-red-accent" />
            Load Hallucinated-Quote Drill
          </button>
        </div>
      </section>

      {error && (
        <OfflineBanner
          title="Adjudication Request Failed"
          error={error}
          onRetry={() => runAdjudicate()}
          retrying={submitting}
        />
      )}

      <div className="grid grid-cols-1 lg:grid-cols-12 gap-6">
        {/* Payload Editor */}
        <section className="lg:col-span-8 rounded-[28px] bg-charcoal text-white p-6 space-y-4">
          <div className="flex items-center justify-between gap-3 flex-wrap">
            <div className="flex items-center gap-2">
              <FlaskConical className="w-4 h-4 text-lime-primary" />
              <span className="text-sm font-bold">
                Request Payload ({activePreset})
              </span>
            </div>
            <span className="rounded-full bg-white/10 px-3 py-1 text-[11px] font-semibold text-white/80">
              Demo Test Input → Live Backend
            </span>
          </div>

          <textarea
            value={payloadText}
            onChange={(e) => {
              setPayloadText(e.target.value);
              setActivePreset("Custom Claim Input");
            }}
            spellCheck={false}
            rows={22}
            className="w-full rounded-[20px] bg-black/35 border border-white/15 p-4 text-xs font-mono text-lime-soft leading-relaxed focus:outline-none focus:border-lime-primary resize-y"
          />

          <div className="flex flex-col sm:flex-row items-center justify-between gap-3">
            <p className="text-xs text-white/60">
              All returned decisions remain{" "}
              <span className="font-mono text-white">
                PENDING_HUMAN_APPROVAL
              </span>{" "}
              until a reviewer seals them.
            </p>
            <PillButton
              variant="lime"
              size="lg"
              onClick={() => runAdjudicate()}
              disabled={submitting}
            >
              {submitting ? "Adjudicating..." : "Submit to /adjudicate"}
            </PillButton>
          </div>
        </section>

        {/* Side Guide */}
        <aside className="lg:col-span-4 space-y-4">
          <div className="rounded-[24px] bg-lime-primary p-6 space-y-3">
            <span className="inline-flex rounded-full bg-white px-3 py-1 text-[11px] font-bold text-charcoal">
              Demo Test Input 1
            </span>
            <h2 className="text-lg font-extrabold text-charcoal">
              Clean Demo Claim
            </h2>
            <p className="text-xs text-charcoal/80 leading-relaxed">
              Standard inpatient pneumonia claim (<code>J18.9</code>) with
              well-formed policy chunks and verbatim quotes. Verifies normal
              calibrated scoring and green/amber lane routing.
            </p>
          </div>

          <div className="rounded-[24px] bg-soft border border-border-subtle p-6 space-y-3">
            <span className="inline-flex rounded-full bg-red-bg px-3 py-1 text-[11px] font-bold text-red-text">
              Demo Test Input 2
            </span>
            <h2 className="text-lg font-extrabold text-charcoal">
              Hallucinated-Quote Drill
            </h2>
            <p className="text-xs text-charcoal-muted leading-relaxed">
              High-risk cardiac claim (<code>I21.9</code>) with waiting-period
              conflict, drug safety flags, and one fabricated quote that fails
              server-side substring verification and gets dropped.
            </p>
          </div>
        </aside>
      </div>
    </div>
  );
}
