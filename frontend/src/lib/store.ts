import type { StoredClaimRecord } from "./types";

const STORAGE_KEY = "mediclaim_session_claims_v1";

export function loadStoredClaims(): StoredClaimRecord[] {
  if (typeof window === "undefined") return [];
  try {
    const raw = window.localStorage.getItem(STORAGE_KEY);
    if (!raw) return [];
    const parsed = JSON.parse(raw);
    if (!Array.isArray(parsed)) return [];
    return parsed as StoredClaimRecord[];
  } catch {
    return [];
  }
}

export function saveStoredClaims(records: StoredClaimRecord[]): void {
  if (typeof window === "undefined") return;
  try {
    window.localStorage.setItem(STORAGE_KEY, JSON.stringify(records));
  } catch {
    // ignore storage quota errors
  }
}

export function formatCurrency(amount: number): string {
  if (!Number.isFinite(amount)) return "₹0";
  if (amount >= 100000) {
    return `₹${(amount / 100000).toFixed(2)}L`;
  }
  if (amount >= 1000) {
    return `₹${(amount / 1000).toFixed(1)}k`;
  }
  return `₹${amount.toFixed(0)}`;
}

export function formatRiskPercent(risk: number): string {
  if (!Number.isFinite(risk)) return "0.0%";
  return `${(risk * 100).toFixed(1)}%`;
}

export function truncateHash(hash: string, lead = 8, tail = 6): string {
  if (!hash) return "—";
  if (hash.length <= lead + tail + 3) return hash;
  return `${hash.slice(0, lead)}…${hash.slice(-tail)}`;
}
