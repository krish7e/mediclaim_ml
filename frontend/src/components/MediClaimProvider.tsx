"use client";

import React, {
  createContext,
  useCallback,
  useContext,
  useEffect,
  useMemo,
  useState,
} from "react";
import { ApiError, fetchHealth } from "@/lib/api";
import { loadStoredClaims, saveStoredClaims } from "@/lib/store";
import type {
  AdjudicationResponse,
  ClaimInput,
  HealthResponse,
  IntakeExtractResponse,
  ReviewResponse,
  StoredClaimRecord,
} from "@/lib/types";

export type PortalMode = "hospital" | "patient";

interface MediClaimContextValue {
  portalMode: PortalMode;
  setPortalMode: (mode: PortalMode) => void;
  health: HealthResponse | null;
  healthLoading: boolean;
  healthError: string | null;
  refreshHealth: () => Promise<void>;
  claims: StoredClaimRecord[];
  upsertClaim: (args: {
    claimInput: ClaimInput;
    response: AdjudicationResponse;
    policyChunks?: Record<string, string>;
  }) => void;
  applySealedReview: (claimId: string, review: ReviewResponse) => void;
  getClaimById: (claimId: string) => StoredClaimRecord | undefined;
  lastIntake: IntakeExtractResponse | null;
  setLastIntake: (intake: IntakeExtractResponse | null) => void;
  alertCount: number;
  droppedQuoteAlertCount: number;
  redLaneCount: number;
}

const MediClaimContext = createContext<MediClaimContextValue | null>(null);

export function MediClaimProvider({
  children,
}: {
  children: React.ReactNode;
}) {
  const [portalMode, setPortalMode] = useState<PortalMode>("hospital");
  const [health, setHealth] = useState<HealthResponse | null>(null);
  const [healthLoading, setHealthLoading] = useState(true);
  const [healthError, setHealthError] = useState<string | null>(null);
  const [claims, setClaims] = useState<StoredClaimRecord[]>([]);
  const [hydrated, setHydrated] = useState(false);
  const [lastIntake, setLastIntake] = useState<IntakeExtractResponse | null>(
    null
  );

  const refreshHealth = useCallback(async () => {
    setHealthLoading(true);
    setHealthError(null);
    try {
      const data = await fetchHealth();
      setHealth(data);
    } catch (err) {
      setHealth(null);
      if (err instanceof ApiError) {
        setHealthError(err.detail);
      } else {
        setHealthError(
          err instanceof Error ? err.message : "Failed to reach backend /health"
        );
      }
    } finally {
      setHealthLoading(false);
    }
  }, []);

  useEffect(() => {
    setClaims(loadStoredClaims());
    setHydrated(true);
    void refreshHealth();
  }, [refreshHealth]);

  useEffect(() => {
    if (hydrated) {
      saveStoredClaims(claims);
    }
  }, [claims, hydrated]);

  const upsertClaim = useCallback(
    ({
      claimInput,
      response,
      policyChunks,
    }: {
      claimInput: ClaimInput;
      response: AdjudicationResponse;
      policyChunks?: Record<string, string>;
    }) => {
      const now = new Date().toISOString();
      setClaims((prev) => {
        const idx = prev.findIndex((c) => c.claim_id === response.claim_id);
        const nextRecord: StoredClaimRecord = {
          claim_id: response.claim_id,
          claim_input: claimInput,
          policy_chunks: policyChunks,
          response,
          sealed_review: undefined,
          created_at: idx >= 0 ? prev[idx].created_at : now,
          updated_at: now,
        };
        if (idx >= 0) {
          const copy = [...prev];
          copy[idx] = nextRecord;
          return copy;
        }
        return [nextRecord, ...prev];
      });
    },
    []
  );

  const applySealedReview = useCallback(
    (claimId: string, review: ReviewResponse) => {
      const now = new Date().toISOString();
      setClaims((prev) =>
        prev.map((item) => {
          if (item.claim_id !== claimId) return item;
          return {
            ...item,
            sealed_review: review,
            updated_at: now,
            response: {
              ...item.response,
              audit_ledger: review.audit_ledger,
              chain_valid: review.chain_valid,
            },
          };
        })
      );
    },
    []
  );

  const getClaimById = useCallback(
    (claimId: string) => claims.find((c) => c.claim_id === claimId),
    [claims]
  );

  const droppedQuoteAlertCount = useMemo(
    () =>
      claims.filter((c) => (c.response.dropped_unverified_quotes || 0) > 0)
        .length,
    [claims]
  );

  const redLaneCount = useMemo(
    () =>
      claims.filter(
        (c) =>
          c.response.hitl_lane === "RED_CLINICIAN_REVIEW" && !c.sealed_review
      ).length,
    [claims]
  );

  const alertCount = droppedQuoteAlertCount + redLaneCount;

  const value = useMemo<MediClaimContextValue>(
    () => ({
      portalMode,
      setPortalMode,
      health,
      healthLoading,
      healthError,
      refreshHealth,
      claims,
      upsertClaim,
      applySealedReview,
      getClaimById,
      lastIntake,
      setLastIntake,
      alertCount,
      droppedQuoteAlertCount,
      redLaneCount,
    }),
    [
      portalMode,
      health,
      healthLoading,
      healthError,
      refreshHealth,
      claims,
      upsertClaim,
      applySealedReview,
      getClaimById,
      lastIntake,
      alertCount,
      droppedQuoteAlertCount,
      redLaneCount,
    ]
  );

  return (
    <MediClaimContext.Provider value={value}>
      {children}
    </MediClaimContext.Provider>
  );
}

export function useMediClaim() {
  const ctx = useContext(MediClaimContext);
  if (!ctx) {
    throw new Error("useMediClaim must be used inside MediClaimProvider");
  }
  return ctx;
}
