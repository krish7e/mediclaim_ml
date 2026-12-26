"use client";

import React, { useState } from "react";
import { MessageSquareText, Send, ShieldAlert } from "lucide-react";
import { ApiError, askClaimChat } from "@/lib/api";
import { useMediClaim } from "@/components/MediClaimProvider";
import { OfflineBanner } from "@/components/OfflineBanner";
import { DarkMetaPill } from "@/components/StatusBadges";
import type { ChatExplainResponse } from "@/lib/types";

interface MessageItem {
  role: "user" | "assistant";
  content: string;
  meta?: ChatExplainResponse;
}

export default function GroundedChatPage() {
  const { claims } = useMediClaim();
  const [selectedClaimId, setSelectedClaimId] = useState<string>(
    claims[0]?.claim_id || ""
  );
  const [question, setQuestion] = useState("");
  const [loading, setLoading] = useState(false);
  const [error, setError] = useState<string | null>(null);
  const [messages, setMessages] = useState<MessageItem[]>([]);

  const activeClaim = claims.find((c) => c.claim_id === selectedClaimId);

  const sendQuestion = async () => {
    const q = question.trim();
    if (!q) return;
    setLoading(true);
    setError(null);
    setMessages((prev) => [...prev, { role: "user", content: q }]);
    setQuestion("");

    try {
      const res = await askClaimChat({
        claim_id: activeClaim?.claim_id,
        question: q,
        policy_chunks: activeClaim?.policy_chunks,
        ml_risk: activeClaim?.response.ml_risk,
      });
      setMessages((prev) => [
        ...prev,
        { role: "assistant", content: res.answer, meta: res },
      ]);
    } catch (err) {
      setError(
        err instanceof ApiError
          ? err.detail
          : err instanceof Error
          ? err.message
          : "Chat request failed."
      );
    } finally {
      setLoading(false);
    }
  };

  return (
    <div className="space-y-6">
      <section className="rounded-[28px] bg-soft border border-border-subtle p-6 sm:p-8 flex flex-col lg:flex-row lg:items-center justify-between gap-4">
        <div className="space-y-2 max-w-2xl">
          <div className="flex items-center gap-2 flex-wrap">
            <DarkMetaPill>Grounded Claim Chat</DarkMetaPill>
            <span className="inline-flex items-center rounded-full bg-white border border-border-subtle px-3 py-1 text-xs font-semibold text-charcoal">
              POST /chat/explain
            </span>
          </div>
          <h1 className="text-3xl font-extrabold tracking-tight text-charcoal">
            Evidence-Only Explanation Assistant
          </h1>
          <p className="text-sm text-charcoal-muted">
            Assistant replies surface ONLY verified literal policy chunks and
            calibrated SHAP risk drivers—unverified clauses are explicitly
            refused.
          </p>
        </div>

        {claims.length > 0 && (
          <div className="flex flex-col gap-1.5 shrink-0">
            <label className="text-[11px] font-bold text-charcoal-muted uppercase">
              Active Claim Context
            </label>
            <select
              value={selectedClaimId}
              onChange={(e) => setSelectedClaimId(e.target.value)}
              className="rounded-full bg-charcoal text-white px-4 py-2.5 text-xs font-semibold focus:outline-none"
            >
              <option value="">No claim context (test refusal)</option>
              {claims.map((c) => (
                <option key={c.claim_id} value={c.claim_id}>
                  {c.claim_id} — {c.claim_input.icd10_code}
                </option>
              ))}
            </select>
          </div>
        )}
      </section>

      {error && (
        <OfflineBanner title="Chat Endpoint Error" error={error} />
      )}

      <section className="rounded-[28px] bg-white border border-border-subtle overflow-hidden flex flex-col min-h-[460px]">
        <div className="flex-1 p-5 sm:p-6 space-y-4 overflow-y-auto bg-soft/40">
          {messages.length === 0 ? (
            <div className="h-full flex flex-col items-center justify-center text-center py-12 space-y-3">
              <div className="w-14 h-14 rounded-full bg-lime-primary flex items-center justify-center">
                <MessageSquareText className="w-6 h-6 text-charcoal" />
              </div>
              <div className="text-base font-bold text-charcoal">
                Ask a Grounded Question
              </div>
              <p className="text-xs text-charcoal-muted max-w-sm">
                Example: &ldquo;Why is this claim flagged and which verified
                policy chunks support waiting-period review?&rdquo;
              </p>
            </div>
          ) : (
            messages.map((msg, idx) => (
              <div
                key={idx}
                className={`max-w-3xl rounded-[22px] p-4 sm:p-5 text-sm leading-relaxed space-y-3 ${
                  msg.role === "user"
                    ? "ml-auto bg-charcoal text-white"
                    : "mr-auto bg-white border border-border-subtle text-charcoal"
                }`}
              >
                <p>{msg.content}</p>
                {msg.meta && (
                  <div className="space-y-2.5 pt-3 border-t border-border-subtle">
                    {msg.meta.refused_unverified_clauses && (
                      <div className="inline-flex items-center gap-2 rounded-full bg-amber-bg px-3 py-1 text-xs font-bold text-amber-text">
                        <ShieldAlert className="w-3.5 h-3.5" />
                        No verified source evidence for unverified clauses
                      </div>
                    )}

                    {msg.meta.verified_citations.length > 0 && (
                      <div className="flex items-center gap-1.5 flex-wrap">
                        {msg.meta.verified_citations.map((c, ci) => (
                          <DarkMetaPill key={ci}>
                            {c.chunk_id} • Page {c.page_no}
                          </DarkMetaPill>
                        ))}
                      </div>
                    )}

                    {msg.meta.top_shap_drivers.length > 0 && (
                      <div className="flex items-center gap-1.5 flex-wrap">
                        {msg.meta.top_shap_drivers.slice(0, 5).map((d, di) => (
                          <span
                            key={di}
                            className={`rounded-full px-2.5 py-1 text-[11px] font-semibold tabular-nums ${
                              d.direction === "increases_denial_risk"
                                ? "bg-red-bg text-red-text"
                                : "bg-lime-soft text-charcoal"
                            }`}
                          >
                            {d.feature} ({d.log_odds_impact >= 0 ? "+" : ""}
                            {d.log_odds_impact.toFixed(3)})
                          </span>
                        ))}
                      </div>
                    )}
                  </div>
                )}
              </div>
            ))
          )}
        </div>

        <div className="p-4 bg-white border-t border-border-subtle flex items-center gap-3">
          <input
            type="text"
            value={question}
            onChange={(e) => setQuestion(e.target.value)}
            onKeyDown={(e) => {
              if (e.key === "Enter") void sendQuestion();
            }}
            placeholder="Ask about verified policy clauses or SHAP risk drivers..."
            className="flex-1 rounded-full bg-soft border border-border-subtle px-5 py-3 text-sm text-charcoal focus:outline-none focus:border-charcoal"
          />
          <button
            type="button"
            onClick={sendQuestion}
            disabled={loading || !question.trim()}
            className="w-12 h-12 rounded-full bg-charcoal text-lime-primary flex items-center justify-center hover:bg-[#313633] disabled:opacity-50 transition cursor-pointer shrink-0"
          >
            <Send className="w-4 h-4" />
          </button>
        </div>
      </section>
    </div>
  );
}
