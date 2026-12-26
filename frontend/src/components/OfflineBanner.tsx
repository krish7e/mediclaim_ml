"use client";

import React from "react";
import { AlertCircle } from "lucide-react";
import { PillButton } from "./PillButton";

interface OfflineBannerProps {
  title?: string;
  error: string;
  onRetry?: () => void;
  retrying?: boolean;
}

export function OfflineBanner({
  title = "Backend Offline or Request Failed",
  error,
  onRetry,
  retrying = false,
}: OfflineBannerProps) {
  return (
    <div className="rounded-[24px] bg-soft border border-red-accent/35 p-4 md:p-5 flex flex-col sm:flex-row sm:items-center justify-between gap-4">
      <div className="flex items-start gap-3 min-w-0">
        <div className="shrink-0 w-10 h-10 rounded-full bg-red-bg flex items-center justify-center">
          <AlertCircle className="w-5 h-5 text-red-accent" />
        </div>
        <div className="min-w-0">
          <div className="text-sm font-bold text-red-text">{title}</div>
          <p className="mt-0.5 text-xs text-charcoal-muted break-words font-mono">
            {error}
          </p>
        </div>
      </div>
      {onRetry && (
        <div className="shrink-0">
          <PillButton
            variant="red"
            size="sm"
            onClick={onRetry}
            disabled={retrying}
          >
            {retrying ? "Retrying..." : "Retry"}
          </PillButton>
        </div>
      )}
    </div>
  );
}
