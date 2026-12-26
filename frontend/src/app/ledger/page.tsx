"use client";

import React, { useMemo, useState } from "react";
import {
  ChevronDown,
  ChevronUp,
  Link2,
  ShieldAlert,
  ShieldCheck,
} from "lucide-react";
import { ApiError, verifyAuditLedger } from "@/lib/api";
import { useMediClaim } from "@/components/MediClaimProvider";
import { OfflineBanner } from "@/components/OfflineBanner";
import { PillButton } from "@/components/PillButton";
import { DarkMetaPill } from "@/components/StatusBadges";
import { truncateHash } from "@/lib/store";
import type { LedgerEntry } from "@/lib/types";

export default function AuditLedgerPage() {
  const { claims } = useMediClaim();
  const [selectedClaimId, setSelectedClaimId] = useState<string>(
    claims[0]?.claim_id || ""
  );
  const [tamperEnabled, setTamperEnabled] = useState(false);
  const [expandedIdx, setExpandedIdx] = useState<Record<number, boolean>>({});
  const [verifying, setVerifying] = useState(false);
  const [verifyVerdict, setVerifyVerdict] = useState<boolean | null>(null);
  const [error, setError] = useState<string | null>(null);

  const activeClaim = useMemo(() => {
    if (selectedClaimId) {
      const found = claims.find((c) => c.claim_id === selectedClaimId);
      if (found) return found;
    }
    return claims[0];
  }, [claims, selectedClaimId]);

  const baseEntries: LedgerEntry[] = activeClaim?.response.audit_ledger || [];

  const entriesToInspect: LedgerEntry[] = useMemo(() => {
    if (!tamperEnabled || baseEntries.length === 0) return baseEntries;
    const copy = baseEntries.map((entry, idx) => {
      if (idx !== Math.min(2, baseEntries.length - 1)) return entry;
      const modifiedPayload = { ...entry.payload };
      modifiedPayload["_tamper_byte"] = "X";
      return {
        ...entry,
        payload: modifiedPayload,
      };
    });
    return copy;
  }, [baseEntries, tamperEnabled]);

  const runVerify = async () => {
    if (entriesToInspect.length === 0) return;
    setVerifying(true);
    setError(null);
    try {
      const res = await verifyAuditLedger(entriesToInspect);
      setVerifyVerdict(res.chain_valid);
    } catch (err) {
      setError(
        err instanceof ApiError
          ? err.detail
          : err instanceof Error
          ? err.message
          : "Verification failed."
      );
    } finally {
      setVerifying(false);
    }
  };

  return (
    <div className="space-y-6">
      {/* Header */}
      <section className="rounded-[28px] bg-soft border border-border-subtle p-6 sm:p-8 flex flex-col lg:flex-row lg:items-center justify-between gap-6">
        <div className="space-y-2 max-w-2xl">
          <div className="flex items-center gap-2 flex-wrap">
            <DarkMetaPill>Tamper-Evident Chain</DarkMetaPill>
            <span className="inline-flex items-center rounded-full bg-white border border-border-subtle px-3 py-1 text-xs font-semibold text-charcoal">
              POST /ledger/verify
            </span>
          </div>
          <h1 className="text-3xl font-extrabold tracking-tight text-charcoal">
            Audit Ledger Integrity
          </h1>
          <p className="text-sm text-charcoal-muted">
            Every adjudication and human review appends a SHA-256 hash-chained
            entry. Verify integrity live against the backend or toggle the
            1-byte tamper drill.
          </p>
        </div>

        <div className="flex flex-col sm:items-end gap-3 shrink-0">
          <PillButton
            variant="white"
            size="lg"
            onClick={runVerify}
            disabled={verifying || entriesToInspect.length === 0}
          >
            {verifying ? "Verifying..." : "Verify Chain Integrity"}
          </PillButton>

          <label className="inline-flex items-center gap-2.5 rounded-full bg-charcoal px-4 py-2 text-xs font-semibold text-white cursor-pointer select-none">
            <input
              type="checkbox"
              checked={tamperEnabled}
              onChange={(e) => {
                setTamperEnabled(e.target.checked);
                setVerifyVerdict(null);
              }}
              className="accent-lime-primary w-3.5 h-3.5"
            />
            Simulate 1-Byte Tamper Test
          </label>
        </div>
      </section>

      {error && (
        <OfflineBanner
          title="Ledger Verification Error"
          error={error}
          onRetry={runVerify}
          retrying={verifying}
        />
      )}

      {/* Verdict Banner */}
      {verifyVerdict !== null && (
        <div
          className={`rounded-[24px] p-5 flex items-center justify-between gap-4 border ${
            verifyVerdict
              ? "bg-lime-primary border-charcoal/15 text-charcoal"
              : "bg-red-bg border-red-accent/40 text-red-text"
          }`}
        >
          <div className="flex items-center gap-3">
            {verifyVerdict ? (
              <ShieldCheck className="w-6 h-6 shrink-0" />
            ) : (
              <ShieldAlert className="w-6 h-6 shrink-0 text-red-accent" />
            )}
            <div>
              <div className="text-sm font-extrabold">
                {verifyVerdict
                  ? "chain_valid: true — Cryptographic Chain Intact"
                  : tamperEnabled
                  ? "chain_valid: false — Tampering Detected!"
                  : "chain_valid: false — Hash Mismatch Returned by Server"}
              </div>
              <div className="text-xs opacity-85">
                {verifyVerdict
                  ? "Every prev_hash link and SHA-256 entry_hash matched canonical server verification."
                  : tamperEnabled
                  ? "The 1-byte mutated payload broke the SHA-256 hash chain verified by POST /ledger/verify."
                  : "The server rejected the browser-reserialized ledger JSON (for example, JS JSON drops trailing .0 on floats such as 0.0 -> 0 during round-tripping)."}
              </div>
            </div>
          </div>
          <DarkMetaPill>
            {tamperEnabled ? "Tamper Mode ON" : "Clean Payload"}
          </DarkMetaPill>
        </div>
      )}

      {/* Claim selector */}
      {claims.length > 0 && (
        <div className="flex items-center gap-2 flex-wrap">
          <span className="text-xs font-bold text-charcoal-muted mr-1">
            Inspect Claim:
          </span>
          {claims.map((c) => {
            const active = activeClaim?.claim_id === c.claim_id;
            return (
              <button
                key={c.claim_id}
                type="button"
                onClick={() => {
                  setSelectedClaimId(c.claim_id);
                  setVerifyVerdict(null);
                  setExpandedIdx({});
                }}
                className={`rounded-full px-3.5 py-1.5 text-xs font-bold tabular-nums transition cursor-pointer ${
                  active
                    ? "bg-charcoal text-lime-primary"
                    : "bg-soft text-charcoal hover:bg-lime-soft"
                }`}
              >
                {c.claim_id}
              </button>
            );
          })}
        </div>
      )}

      {/* Vertical Hash-Chained Timeline */}
      {entriesToInspect.length === 0 ? (
        <div className="rounded-[28px] bg-soft border border-border-subtle p-10 text-center space-y-4">
          <h2 className="text-xl font-extrabold text-charcoal">
            No Audit Entries Yet
          </h2>
          <p className="text-sm text-charcoal-muted max-w-md mx-auto">
            Run a live adjudication on{" "}
            <span className="font-semibold text-charcoal">/claims/new</span> to
            generate a real SHA-256 hash-chained ledger.
          </p>
          <div className="flex justify-center">
            <PillButton variant="lime" href="/claims/new">
              Start New Adjudication
            </PillButton>
          </div>
        </div>
      ) : (
        <div className="relative pl-6 sm:pl-8 space-y-4">
          {/* Vertical connector line */}
          <div className="absolute left-2.5 sm:left-3.5 top-4 bottom-4 w-0.5 bg-border-subtle" />

          {entriesToInspect.map((entry, idx) => {
            const isExpanded = Boolean(expandedIdx[idx]);
            const isTamperedNode =
              tamperEnabled && idx === Math.min(2, entriesToInspect.length - 1);

            return (
              <div key={`${entry.stage}-${idx}`} className="relative">
                {/* Node dot */}
                <div
                  className={`absolute -left-[19px] sm:-left-[23px] top-6 w-3.5 h-3.5 rounded-full border-2 border-white ${
                    isTamperedNode
                      ? "bg-red-accent"
                      : entry.stage === "FINAL_DECISION_SEALED"
                      ? "bg-lime-primary ring-2 ring-charcoal"
                      : "bg-charcoal"
                  }`}
                />

                <div
                  className={`rounded-[22px] border p-5 transition-colors ${
                    isTamperedNode
                      ? "bg-red-bg/60 border-red-accent/45"
                      : "bg-white border-border-subtle"
                  }`}
                >
                  <div className="flex flex-col sm:flex-row sm:items-center justify-between gap-3">
                    <div className="flex items-center gap-2 flex-wrap">
                      <span
                        className={`rounded-full px-3 py-1 text-xs font-extrabold ${
                          entry.stage === "FINAL_DECISION_SEALED"
                            ? "bg-lime-primary text-charcoal"
                            : "bg-soft text-charcoal"
                        }`}
                      >
                        {idx + 1}. {entry.stage}
                      </span>
                      <span className="text-xs text-charcoal-muted tabular-nums">
                        {entry.ts}
                      </span>
                      {isTamperedNode && (
                        <span className="rounded-full bg-red-accent px-2.5 py-0.5 text-[11px] font-bold text-white">
                          1-Byte Mutated
                        </span>
                      )}
                    </div>

                    <button
                      type="button"
                      onClick={() =>
                        setExpandedIdx((prev) => ({
                          ...prev,
                          [idx]: !prev[idx],
                        }))
                      }
                      className="inline-flex items-center gap-1 rounded-full bg-soft px-3 py-1 text-xs font-bold text-charcoal hover:bg-lime-soft cursor-pointer self-start sm:self-auto"
                    >
                      Payload JSON
                      {isExpanded ? (
                        <ChevronUp className="w-3.5 h-3.5" />
                      ) : (
                        <ChevronDown className="w-3.5 h-3.5" />
                      )}
                    </button>
                  </div>

                  <div className="mt-3 flex items-center gap-2 flex-wrap">
                    <DarkMetaPill className="font-mono">
                      prev: {truncateHash(entry.prev_hash)}
                    </DarkMetaPill>
                    <Link2 className="w-3.5 h-3.5 text-charcoal-muted" />
                    <DarkMetaPill className="font-mono bg-charcoal/90">
                      hash: {truncateHash(entry.entry_hash)}
                    </DarkMetaPill>
                  </div>

                  {isExpanded && (
                    <pre className="mt-4 rounded-[16px] bg-charcoal text-lime-soft p-4 text-[11px] font-mono overflow-x-auto leading-relaxed">
                      {JSON.stringify(entry.payload, null, 2)}
                    </pre>
                  )}
                </div>
              </div>
            );
          })}
        </div>
      )}
    </div>
  );
}
