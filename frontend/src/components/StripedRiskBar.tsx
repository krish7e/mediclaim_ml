"use client";

import React from "react";
import { ChevronLeft, ChevronRight } from "lucide-react";
import { GREEN_MAX_RISK, RED_MIN_RISK } from "@/lib/types";

interface StripedRiskBarProps {
  /** Calibrated risk value in [0, 1] */
  value: number;
  /** Optional custom label for the floating pill bubble */
  bubbleLabel?: string;
  /** Show threshold lane labels underneath */
  showThresholds?: boolean;
  /** Compact height variant */
  size?: "md" | "lg";
}

export function StripedRiskBar({
  value,
  bubbleLabel,
  showThresholds = true,
  size = "lg",
}: StripedRiskBarProps) {
  const clamped = Math.max(0, Math.min(1, Number.isFinite(value) ? value : 0));
  const pct = clamped * 100;
  const greenPct = GREEN_MAX_RISK * 100;
  const redPct = RED_MIN_RISK * 100;

  const displayLabel = bubbleLabel ?? `${pct.toFixed(1)}%`;

  const fillClass =
    clamped >= RED_MIN_RISK
      ? "striped-red-fill"
      : clamped > GREEN_MAX_RISK
      ? "striped-amber-fill"
      : "striped-lime-fill";

  const heightClass = size === "lg" ? "h-7" : "h-5";
  const thumbSize = size === "lg" ? "w-9 h-9" : "w-7 h-7";
  const safeLeft = Math.max(6, Math.min(94, pct));

  return (
    <div className="w-full select-none pt-8 pb-1">
      <div className="relative">
        {/* Floating white pill value bubble above the thumb */}
        <div
          className="absolute -top-9 -translate-x-1/2 transition-all duration-300 ease-out"
          style={{ left: `${safeLeft}%` }}
        >
          <div className="px-2.5 py-0.5 rounded-full bg-white text-charcoal text-xs font-bold tabular-nums shadow-sm whitespace-nowrap">
            {displayLabel}
          </div>
          <div className="mx-auto w-0 h-0 border-l-[4px] border-l-transparent border-r-[4px] border-r-transparent border-t-[4px] border-t-white" />
        </div>

        {/* Track */}
        <div
          className={`relative w-full ${heightClass} rounded-full striped-track-bg overflow-hidden`}
        >
          {/* Active striped fill */}
          <div
            className={`h-full rounded-full transition-all duration-300 ease-out ${fillClass}`}
            style={{ width: `${Math.max(pct, 2)}%` }}
          />

          {/* Threshold tick marker: GREEN_MAX_RISK (15%) */}
          <div
            className="absolute top-0 bottom-0 w-0.5 bg-charcoal/80"
            style={{ left: `${greenPct}%` }}
            title={`GREEN_MAX_RISK: ${greenPct}%`}
          />

          {/* Threshold tick marker: RED_MIN_RISK (65%) */}
          <div
            className="absolute top-0 bottom-0 w-0.5 bg-charcoal/80"
            style={{ left: `${redPct}%` }}
            title={`RED_MIN_RISK: ${redPct}%`}
          />
        </div>

        {/* Crisp white circular thumb badge with chevrons */}
        <div
          className={`absolute top-1/2 -translate-y-1/2 -translate-x-1/2 ${thumbSize} rounded-full bg-white border-2 border-charcoal flex items-center justify-center text-charcoal transition-all duration-300 ease-out pointer-events-none`}
          style={{ left: `${safeLeft}%` }}
        >
          <ChevronLeft className="w-3 h-3 -mr-0.5 stroke-[2.5]" />
          <ChevronRight className="w-3 h-3 -ml-0.5 stroke-[2.5]" />
        </div>
      </div>

      {showThresholds && (
        <div className="mt-3 flex items-start justify-between text-xs text-white/75 tabular-nums">
          <div>
            <div className="font-semibold text-white">0%</div>
            <div className="text-[11px] text-white/55">Green ≤15%</div>
          </div>
          <div className="text-center">
            <div className="font-semibold text-white/90">15% – 65%</div>
            <div className="text-[11px] text-white/55">Amber Coder</div>
          </div>
          <div className="text-right">
            <div className="font-semibold text-white">100%</div>
            <div className="text-[11px] text-white/55">Red ≥65%</div>
          </div>
        </div>
      )}
    </div>
  );
}
