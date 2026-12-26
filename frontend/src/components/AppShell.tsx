"use client";

import React, { useMemo, useState } from "react";
import Link from "next/link";
import { usePathname, useRouter } from "next/navigation";
import {
  Bell,
  FileUp,
  Home,
  MessageSquareText,
  Scale,
  Search,
  ShieldCheck,
  X,
} from "lucide-react";
import { useMediClaim } from "./MediClaimProvider";
import { formatRiskPercent } from "@/lib/store";
import { DarkMetaPill } from "./StatusBadges";

const NAV_ITEMS = [
  { href: "/", label: "Home", icon: Home },
  { href: "/intake", label: "Intake", icon: FileUp },
  { href: "/claims/new", label: "Adjudicate", icon: Scale },
  { href: "/ledger", label: "Ledger", icon: ShieldCheck },
  { href: "/chat", label: "Chat", icon: MessageSquareText },
];

export function AppShell({ children }: { children: React.ReactNode }) {
  const pathname = usePathname();
  const router = useRouter();
  const {
    health,
    healthLoading,
    claims,
    alertCount,
    droppedQuoteAlertCount,
    redLaneCount,
  } = useMediClaim();

  const [searchOpen, setSearchOpen] = useState(false);
  const [alertsOpen, setAlertsOpen] = useState(false);
  const [query, setQuery] = useState("");

  const filteredClaims = useMemo(() => {
    const q = query.trim().toLowerCase();
    if (!q) return claims.slice(0, 6);
    return claims.filter(
      (c) =>
        c.claim_id.toLowerCase().includes(q) ||
        c.claim_input.icd10_code.toLowerCase().includes(q) ||
        c.claim_input.patient_id.toLowerCase().includes(q) ||
        c.response.hitl_lane.toLowerCase().includes(q)
    );
  }, [claims, query]);

  const isActive = (href: string) => {
    if (href === "/") return pathname === "/";
    if (href === "/claims/new") return pathname.startsWith("/claims");
    return pathname.startsWith(href);
  };

  return (
    <div className="min-h-screen flex flex-col bg-canvas">
      {/* Top Bar: Brand + Floating Dark Pill Dock + Circular Controls */}
      <header className="sticky top-0 z-40 px-4 sm:px-6 lg:px-8 pt-4 pb-3 bg-canvas/85 backdrop-blur-md">
        <div className="max-w-[1380px] mx-auto flex items-center justify-between gap-4">
          {/* Brand */}
          <Link href="/" className="flex items-center gap-2.5 shrink-0">
            <div className="w-10 h-10 rounded-full bg-charcoal flex items-center justify-center">
              <ShieldCheck className="w-5 h-5 text-lime-primary" />
            </div>
            <div className="hidden sm:block">
              <div className="text-base font-extrabold tracking-tight leading-none text-charcoal">
                MediClaim
              </div>
              <div className="text-[11px] font-medium text-charcoal-muted leading-tight">
                Prior-Auth Control
              </div>
            </div>
          </Link>

          {/* Centered Floating Dark Pill Navigation Dock (Desktop) */}
          <nav
            aria-label="Primary navigation"
            className="hidden md:flex items-center gap-0.5 lg:gap-1 rounded-full bg-charcoal p-1.5 min-w-0 shrink"
          >
            {NAV_ITEMS.map(({ href, label, icon: Icon }) => {
              const active = isActive(href);
              return (
                <Link
                  key={href}
                  href={href}
                  className={`inline-flex items-center gap-1.5 lg:gap-2 rounded-full py-2 text-xs font-semibold transition-all whitespace-nowrap ${
                    active
                      ? "bg-lime-primary text-charcoal px-3 lg:px-4"
                      : "text-white/80 hover:text-white hover:bg-white/10 px-2.5 lg:px-3.5"
                  }`}
                >
                  <Icon className="w-4 h-4 shrink-0" />
                  <span>{label}</span>
                </Link>
              );
            })}
          </nav>

          {/* Top-Right Circular Icon Controls */}
          <div className="flex items-center gap-2 shrink-0 relative">
            {/* Search Claims */}
            <button
              type="button"
              onClick={() => {
                setSearchOpen(true);
                setAlertsOpen(false);
              }}
              aria-label="Search claims"
              className="w-10 h-10 rounded-full bg-white border border-border-subtle flex items-center justify-center text-charcoal hover:bg-soft transition-colors cursor-pointer"
            >
              <Search className="w-4 h-4" />
            </button>

            {/* Backend Health Indicator */}
            <div
              title={
                healthLoading
                  ? "Checking backend health..."
                  : health
                  ? `API Ready • ${health.model_version} • ${health.coding_profile}`
                  : "Backend offline"
              }
              className="hidden sm:inline-flex items-center gap-2 h-10 rounded-full bg-white border border-border-subtle px-3.5 text-xs font-semibold text-charcoal"
            >
              <span
                className={`w-2 h-2 rounded-full ${
                  healthLoading
                    ? "bg-amber-accent animate-pulse"
                    : health?.ready
                    ? "bg-[#16a34a]"
                    : "bg-red-accent"
                }`}
              />
              <span className="tabular-nums">
                {healthLoading
                  ? "Checking..."
                  : health?.ready
                  ? "Live"
                  : "Offline"}
              </span>
            </div>

            {/* Alert Bell */}
            <button
              type="button"
              onClick={() => {
                setAlertsOpen((prev) => !prev);
                setSearchOpen(false);
              }}
              aria-label="Safety and review alerts"
              className="relative w-10 h-10 rounded-full bg-white border border-border-subtle flex items-center justify-center text-charcoal hover:bg-soft transition-colors cursor-pointer"
            >
              <Bell className="w-4 h-4" />
              {alertCount > 0 && (
                <span className="absolute top-1.5 right-1.5 w-2.5 h-2.5 rounded-full bg-red-accent ring-2 ring-white" />
              )}
            </button>

            {/* Alerts Popover */}
            {alertsOpen && (
              <div className="absolute right-0 top-12 w-80 rounded-[24px] bg-white border border-border-subtle p-4 shadow-lg z-50">
                <div className="flex items-center justify-between mb-3">
                  <span className="text-sm font-bold text-charcoal">
                    Safety Alerts
                  </span>
                  <button
                    type="button"
                    onClick={() => setAlertsOpen(false)}
                    className="p-1 rounded-full hover:bg-soft cursor-pointer"
                  >
                    <X className="w-4 h-4" />
                  </button>
                </div>
                {alertCount === 0 ? (
                  <p className="text-xs text-charcoal-muted py-3">
                    No active hallucination drops or unreviewed RED lane claims
                    in this session.
                  </p>
                ) : (
                  <div className="space-y-2">
                    {droppedQuoteAlertCount > 0 && (
                      <div className="rounded-[16px] bg-red-bg p-3 text-xs text-red-text">
                        <div className="font-bold">
                          {droppedQuoteAlertCount} claim(s) dropped unverified
                          quotes
                        </div>
                        <div className="mt-0.5 opacity-85">
                          Server-side substring verification caught potential
                          hallucinations.
                        </div>
                      </div>
                    )}
                    {redLaneCount > 0 && (
                      <div className="rounded-[16px] bg-amber-bg p-3 text-xs text-amber-text">
                        <div className="font-bold">
                          {redLaneCount} RED_CLINICIAN_REVIEW awaiting human
                        </div>
                        <div className="mt-0.5 opacity-85">
                          Final decisions remain PENDING_HUMAN_APPROVAL until
                          sealed.
                        </div>
                      </div>
                    )}
                  </div>
                )}
              </div>
            )}
          </div>
        </div>
      </header>

      {/* Main content */}
      <main className="flex-1 w-full max-w-[1380px] mx-auto px-4 sm:px-6 lg:px-8 pb-28 md:pb-12">
        {children}
      </main>

      {/* Mobile Floating Dark Pill Navigation Dock */}
      <nav
        aria-label="Mobile navigation"
        className="md:hidden fixed bottom-4 left-1/2 -translate-x-1/2 z-40 flex items-center gap-1 rounded-full bg-charcoal p-1.5 shadow-lg max-w-[94vw]"
      >
        {NAV_ITEMS.map(({ href, label, icon: Icon }) => {
          const active = isActive(href);
          return (
            <Link
              key={href}
              href={href}
              className={`inline-flex items-center gap-1.5 rounded-full py-2 text-xs font-semibold transition-all ${
                active
                  ? "bg-lime-primary text-charcoal px-3.5"
                  : "text-white/80 hover:text-white px-2.5"
              }`}
              title={label}
            >
              <Icon className="w-4 h-4 shrink-0" />
              {active && <span>{label}</span>}
            </Link>
          );
        })}
      </nav>

      {/* Search Claims Modal */}
      {searchOpen && (
        <div
          className="fixed inset-0 z-50 bg-charcoal/40 backdrop-blur-xs flex items-start justify-center pt-20 px-4"
          onClick={() => setSearchOpen(false)}
        >
          <div
            className="w-full max-w-lg rounded-[28px] bg-white border border-border-subtle p-5 shadow-xl"
            onClick={(e) => e.stopPropagation()}
          >
            <div className="flex items-center gap-3 pb-3 border-b border-border-subtle">
              <Search className="w-4 h-4 text-charcoal-muted" />
              <input
                type="text"
                autoFocus
                value={query}
                onChange={(e) => setQuery(e.target.value)}
                placeholder="Search by Claim ID, ICD-10, Patient ID, or Lane..."
                className="flex-1 text-sm text-charcoal placeholder:text-charcoal-muted focus:outline-none"
              />
              <button
                type="button"
                onClick={() => setSearchOpen(false)}
                className="p-1.5 rounded-full hover:bg-soft cursor-pointer"
              >
                <X className="w-4 h-4" />
              </button>
            </div>
            <div className="mt-3 max-h-72 overflow-y-auto space-y-2">
              {filteredClaims.length === 0 ? (
                <div className="py-8 text-center text-xs text-charcoal-muted">
                  No adjudicated claims match yet. Run one on{" "}
                  <Link
                    href="/claims/new"
                    onClick={() => setSearchOpen(false)}
                    className="underline font-semibold text-charcoal"
                  >
                    Adjudicate
                  </Link>
                  .
                </div>
              ) : (
                filteredClaims.map((rec) => (
                  <button
                    key={rec.claim_id}
                    type="button"
                    onClick={() => {
                      setSearchOpen(false);
                      router.push(`/claims/${encodeURIComponent(rec.claim_id)}`);
                    }}
                    className="w-full text-left rounded-[18px] bg-soft hover:bg-lime-soft/60 px-4 py-3 flex items-center justify-between gap-3 transition-colors cursor-pointer"
                  >
                    <div className="min-w-0">
                      <div className="text-sm font-bold text-charcoal truncate tabular-nums">
                        {rec.claim_id}
                      </div>
                      <div className="mt-1 flex items-center gap-1.5 flex-wrap">
                        <DarkMetaPill>
                          ICD-10: {rec.claim_input.icd10_code}
                        </DarkMetaPill>
                        <DarkMetaPill>
                          Risk:{" "}
                          {formatRiskPercent(
                            rec.response.ml_risk.calibrated_denial_risk
                          )}
                        </DarkMetaPill>
                      </div>
                    </div>
                    <span className="text-xs font-semibold text-charcoal-muted shrink-0">
                      Open →
                    </span>
                  </button>
                ))
              )}
            </div>
          </div>
        </div>
      )}
    </div>
  );
}
