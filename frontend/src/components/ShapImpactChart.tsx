"use client";

import React from "react";
import type { ShapDriver } from "@/lib/types";

interface ShapImpactChartProps {
  drivers: ShapDriver[];
}

export function ShapImpactChart({ drivers }: ShapImpactChartProps) {
  if (!drivers || drivers.length === 0) {
    return (
      <div className="rounded-[20px] bg-white/5 border border-white/10 p-5 text-sm text-white/70">
        No SHAP feature drivers returned for this prediction.
      </div>
    );
  }

  const maxAbs = Math.max(
    0.05,
    ...drivers.map((d) => Math.abs(d.log_odds_impact))
  );

  return (
    <div className="space-y-3">
      <div className="flex items-center justify-between text-[11px] uppercase tracking-wider text-white/60 px-1">
        <span className="flex items-center gap-1.5">
          <span className="w-2.5 h-2.5 rounded-full bg-lime-primary inline-block" />
          Lowers denial risk
        </span>
        <span className="flex items-center gap-1.5">
          Increases denial risk
          <span className="w-2.5 h-2.5 rounded-full bg-[#f87171] inline-block" />
        </span>
      </div>

      <div className="space-y-2.5">
        {drivers.map((driver, idx) => {
          const isIncrease = driver.direction === "increases_denial_risk";
          const magnitudePct = Math.min(
            100,
            (Math.abs(driver.log_odds_impact) / maxAbs) * 100
          );
          const valueText =
            driver.value === null || driver.value === undefined
              ? "null"
              : typeof driver.value === "number"
              ? Number.isInteger(driver.value)
                ? String(driver.value)
                : driver.value.toFixed(3)
              : String(driver.value);

          return (
            <div
              key={`${driver.feature}-${idx}`}
              className="rounded-[16px] bg-white/[0.06] border border-white/10 px-3.5 py-2.5"
            >
              <div className="flex items-center justify-between gap-3 mb-2">
                <div className="min-w-0">
                  <div className="text-xs font-semibold text-white truncate">
                    {driver.feature}
                  </div>
                  <div className="text-[11px] text-white/60 tabular-nums">
                    value: <span className="text-white/90">{valueText}</span>
                  </div>
                </div>
                <span
                  className={`shrink-0 rounded-full px-2.5 py-0.5 text-[11px] font-bold tabular-nums ${
                    isIncrease
                      ? "bg-[#f87171]/20 text-[#fca5a5]"
                      : "bg-lime-primary/20 text-lime-primary"
                  }`}
                >
                  {driver.log_odds_impact >= 0 ? "+" : ""}
                  {driver.log_odds_impact.toFixed(4)}
                </span>
              </div>

              {/* Diverging bar from center line */}
              <div className="grid grid-cols-2 items-center h-2.5 gap-px">
                {/* Left half: lowers_denial_risk (lime) */}
                <div className="h-full bg-white/10 rounded-l-full overflow-hidden flex justify-end">
                  {!isIncrease && (
                    <div
                      className="h-full bg-lime-primary rounded-l-full transition-all duration-300"
                      style={{ width: `${magnitudePct}%` }}
                    />
                  )}
                </div>

                {/* Right half: increases_denial_risk (coral red) */}
                <div className="h-full bg-white/10 rounded-r-full overflow-hidden flex justify-start">
                  {isIncrease && (
                    <div
                      className="h-full bg-[#f87171] rounded-r-full transition-all duration-300"
                      style={{ width: `${magnitudePct}%` }}
                    />
                  )}
                </div>
              </div>
            </div>
          );
        })}
      </div>
    </div>
  );
}
