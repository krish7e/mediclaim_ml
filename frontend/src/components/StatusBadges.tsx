"use client";

import React from "react";
import { AlertTriangle, CheckCircle2, Clock, ShieldAlert, ShieldCheck } from "lucide-react";
import type { AiSignal, HitlLane } from "@/lib/types";

export function ClaimStatusBadge({
  sealedDecision,
}: {
  sealedDecision?: AiSignal;
}) {
  if (sealedDecision) {
    return (
      <span className="inline-flex items-center gap-1.5 rounded-full bg-charcoal px-3 py-1 text-xs font-semibold text-white">
        <ShieldCheck className="w-3.5 h-3.5 text-lime-primary" />
        SEALED: {sealedDecision}
      </span>
    );
  }

  return (
    <span className="inline-flex items-center gap-1.5 rounded-full bg-white border border-charcoal/15 px-3 py-1 text-xs font-bold text-charcoal tracking-wide">
      <Clock className="w-3.5 h-3.5 text-charcoal" />
      PENDING_HUMAN_APPROVAL
    </span>
  );
}

export function AiSignalBadge({ signal }: { signal: AiSignal }) {
  if (signal === "APPROVE") {
    return (
      <span className="inline-flex items-center gap-1.5 rounded-full bg-lime-soft px-3 py-1 text-xs font-semibold text-charcoal border border-lime-primary/60">
        <CheckCircle2 className="w-3.5 h-3.5 text-charcoal" />
        AI Signal: APPROVE
      </span>
    );
  }
  if (signal === "DENY") {
    return (
      <span className="inline-flex items-center gap-1.5 rounded-full bg-red-bg px-3 py-1 text-xs font-semibold text-red-text border border-red-accent/25">
        <ShieldAlert className="w-3.5 h-3.5 text-red-accent" />
        AI Signal: DENY
      </span>
    );
  }
  return (
    <span className="inline-flex items-center gap-1.5 rounded-full bg-amber-bg px-3 py-1 text-xs font-semibold text-amber-text border border-amber-accent/25">
      <AlertTriangle className="w-3.5 h-3.5 text-amber-accent" />
      AI Signal: REQUEST_INFO
    </span>
  );
}

export function HitlLaneBadge({ lane }: { lane: HitlLane }) {
  if (lane === "GREEN_FAST_TRACK") {
    return (
      <span className="inline-flex items-center gap-1.5 rounded-full bg-lime-primary px-3 py-1 text-xs font-bold text-charcoal">
        <span className="w-2 h-2 rounded-full bg-charcoal" />
        GREEN_FAST_TRACK
      </span>
    );
  }
  if (lane === "RED_CLINICIAN_REVIEW") {
    return (
      <span className="inline-flex items-center gap-1.5 rounded-full bg-red-bg px-3 py-1 text-xs font-bold text-red-text border border-red-accent/30">
        <span className="w-2 h-2 rounded-full bg-red-accent" />
        RED_CLINICIAN_REVIEW
      </span>
    );
  }
  return (
    <span className="inline-flex items-center gap-1.5 rounded-full bg-amber-bg px-3 py-1 text-xs font-bold text-amber-text border border-amber-accent/30">
      <span className="w-2 h-2 rounded-full bg-amber-accent" />
      AMBER_CODER_QUEUE
    </span>
  );
}

export function DarkMetaPill({
  children,
  className = "",
}: {
  children: React.ReactNode;
  className?: string;
}) {
  return (
    <span
      className={`inline-flex items-center gap-1 rounded-full bg-charcoal px-2.5 py-1 text-[11px] font-semibold text-white tabular-nums ${className}`}
    >
      {children}
    </span>
  );
}
