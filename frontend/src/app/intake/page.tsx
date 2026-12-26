"use client";

import React, { useRef, useState } from "react";
import {
  CheckCircle2,
  Edit3,
  FileText,
  FileUp,
  Layers,
  Loader2,
  Sparkles,
} from "lucide-react";
import { ApiError, extractIntakePdf } from "@/lib/api";
import { useMediClaim } from "@/components/MediClaimProvider";
import { OfflineBanner } from "@/components/OfflineBanner";
import { PillButton } from "@/components/PillButton";
import { DarkMetaPill } from "@/components/StatusBadges";
import type { CodeCandidate, IntakeExtractResponse } from "@/lib/types";

const STEPS = [
  "Upload PDF",
  "OCR Extraction",
  "Code Candidates",
  "Submit for Review",
];

export default function IntakePage() {
  const { lastIntake, setLastIntake } = useMediClaim();
  const fileInputRef = useRef<HTMLInputElement | null>(null);

  const [selectedFile, setSelectedFile] = useState<File | null>(null);
  const [dragging, setDragging] = useState(false);
  const [loading, setLoading] = useState(false);
  const [error, setError] = useState<string | null>(null);
  const [result, setResult] = useState<IntakeExtractResponse | null>(
    lastIntake
  );
  const [editedCodes, setEditedCodes] = useState<Record<number, string>>({});
  const [confirmedIdx, setConfirmedIdx] = useState<Record<number, boolean>>({});
  const [systemFilter, setSystemFilter] = useState<string>("ALL");

  const activeStep = loading ? 1 : result ? 2 : selectedFile ? 0 : 0;

  const handleFile = (file: File | undefined | null) => {
    if (!file) return;
    if (!file.name.toLowerCase().endsWith(".pdf") && !file.type.includes("pdf")) {
      setError("Only PDF files are supported by POST /intake/extract.");
      return;
    }
    setError(null);
    setSelectedFile(file);
  };

  const runExtraction = async () => {
    if (!selectedFile) {
      setError("Please select or drop a PDF document first.");
      return;
    }
    setLoading(true);
    setError(null);
    try {
      const data = await extractIntakePdf(selectedFile);
      setResult(data);
      setLastIntake(data);
      setEditedCodes({});
      setConfirmedIdx({});
    } catch (err) {
      setError(
        err instanceof ApiError
          ? err.detail
          : err instanceof Error
          ? err.message
          : "Extraction failed."
      );
    } finally {
      setLoading(false);
    }
  };

  const candidates: CodeCandidate[] = result?.code_candidates || [];
  const filteredCandidates =
    systemFilter === "ALL"
      ? candidates
      : candidates.filter((c) => c.system === systemFilter);

  const systems = ["ALL", "ICD10", "CPT", "HBP", "RXNORM", "SNOMED_CT"];

  return (
    <div className="space-y-6">
      {/* Header */}
      <section className="rounded-[28px] bg-soft border border-border-subtle p-6 sm:p-8 flex flex-col lg:flex-row lg:items-center justify-between gap-6">
        <div className="space-y-2 max-w-2xl">
          <div className="flex items-center gap-2 flex-wrap">
            <DarkMetaPill>Patient Portal</DarkMetaPill>
            <span className="inline-flex items-center rounded-full bg-white border border-border-subtle px-3 py-1 text-xs font-semibold text-charcoal">
              POST /intake/extract
            </span>
          </div>
          <h1 className="text-3xl font-extrabold tracking-tight text-charcoal">
            Document Upload & Live OCR
          </h1>
          <p className="text-sm text-charcoal-muted">
            Upload a clinical discharge summary or policy PDF to run
            layout-aware extraction, inspect provenance quality metrics, and
            review or override normalized code candidates.
          </p>
        </div>

        <PillButton variant="charcoal" href="/claims/new">
          Proceed to Adjudicate
        </PillButton>
      </section>

      {/* 4-Step Pill Progress Bar */}
      <div className="rounded-[24px] bg-white border border-border-subtle p-3 overflow-x-auto">
        <div className="flex items-center gap-2 min-w-max">
          {STEPS.map((label, idx) => {
            const done = result ? idx < 2 : idx < activeStep;
            const current = idx === activeStep;
            return (
              <React.Fragment key={label}>
                <div
                  className={`inline-flex items-center gap-2 rounded-full px-4 py-2 text-xs font-bold transition-colors ${
                    current
                      ? "bg-lime-primary text-charcoal"
                      : done
                      ? "bg-charcoal text-white"
                      : "bg-soft text-charcoal-muted"
                  }`}
                >
                  <span
                    className={`w-5 h-5 rounded-full flex items-center justify-center text-[11px] tabular-nums ${
                      current
                        ? "bg-charcoal text-white"
                        : done
                        ? "bg-lime-primary text-charcoal"
                        : "bg-white text-charcoal-muted"
                    }`}
                  >
                    {done ? "✓" : idx + 1}
                  </span>
                  <span>{label}</span>
                </div>
                {idx < STEPS.length - 1 && (
                  <div className="h-0.5 w-6 bg-border-subtle rounded-full" />
                )}
              </React.Fragment>
            );
          })}
        </div>
      </div>

      {error && (
        <OfflineBanner
          title="Intake Extraction Error"
          error={error}
          onRetry={selectedFile ? runExtraction : undefined}
          retrying={loading}
        />
      )}

      {/* Upload Dropzone */}
      <div className="grid grid-cols-1 lg:grid-cols-12 gap-6">
        <div className="lg:col-span-5 rounded-[28px] bg-charcoal text-white p-6 flex flex-col justify-between gap-5">
          <div
            onDragOver={(e) => {
              e.preventDefault();
              setDragging(true);
            }}
            onDragLeave={() => setDragging(false)}
            onDrop={(e) => {
              e.preventDefault();
              setDragging(false);
              handleFile(e.dataTransfer.files?.[0]);
            }}
            onClick={() => fileInputRef.current?.click()}
            className={`rounded-[22px] border-2 border-dashed p-8 text-center transition-colors cursor-pointer ${
              dragging
                ? "border-lime-primary bg-lime-primary/10"
                : "border-white/25 bg-white/[0.04] hover:border-lime-primary/60"
            }`}
          >
            <input
              ref={fileInputRef}
              type="file"
              accept="application/pdf,.pdf"
              className="hidden"
              onChange={(e) => handleFile(e.target.files?.[0])}
            />
            <div className="mx-auto w-14 h-14 rounded-full bg-lime-primary flex items-center justify-center mb-4">
              {loading ? (
                <Loader2 className="w-6 h-6 text-charcoal animate-spin" />
              ) : (
                <FileUp className="w-6 h-6 text-charcoal" />
              )}
            </div>
            <div className="text-base font-bold text-white">
              {selectedFile
                ? selectedFile.name
                : "Drop a PDF here or click to browse"}
            </div>
            <p className="mt-1.5 text-xs text-white/60">
              {selectedFile
                ? `${(selectedFile.size / 1024).toFixed(1)} KB • Ready for live OCR`
                : "Supports clinical PDFs up to 25 MB"}
            </p>
          </div>

          <PillButton
            variant="lime"
            size="lg"
            fullWidth
            onClick={runExtraction}
            disabled={!selectedFile || loading}
          >
            {loading ? "Extracting Document..." : "Run Live OCR Extraction"}
          </PillButton>
        </div>

        {/* Quality Metrics */}
        <div className="lg:col-span-7 rounded-[28px] bg-soft border border-border-subtle p-6 space-y-5">
          <div className="flex items-center justify-between gap-3 flex-wrap">
            <div>
              <h2 className="text-lg font-extrabold text-charcoal">
                Extraction Quality Signals
              </h2>
              <p className="text-xs text-charcoal-muted">
                Per-document perception metrics fed directly to tabular risk
                scoring.
              </p>
            </div>
            {result && (
              <div className="flex items-center gap-2 flex-wrap">
                <DarkMetaPill>Engine: {result.engine_used}</DarkMetaPill>
                <span className="inline-flex items-center rounded-full bg-lime-primary px-3 py-1 text-[11px] font-bold text-charcoal">
                  {result.coding_profile}
                </span>
              </div>
            )}
          </div>

          {!result ? (
            <div className="rounded-[20px] bg-white border border-border-subtle p-8 text-center text-sm text-charcoal-muted">
              Upload a PDF and run extraction to view real{" "}
              <span className="font-mono text-charcoal">ExtractionQuality</span>{" "}
              metrics, chunks, and code candidates.
            </div>
          ) : (
            <div className="grid grid-cols-2 sm:grid-cols-3 gap-3">
              <div className="rounded-[20px] bg-white border border-border-subtle p-4">
                <div className="text-[11px] font-semibold text-charcoal-muted">
                  ocr_chars_per_page
                </div>
                <div className="mt-1 text-2xl font-extrabold text-charcoal tabular-nums">
                  {result.quality.ocr_chars_per_page.toFixed(1)}
                </div>
              </div>
              <div className="rounded-[20px] bg-white border border-border-subtle p-4">
                <div className="text-[11px] font-semibold text-charcoal-muted">
                  ocr_missing_prov_ratio
                </div>
                <div
                  className={`mt-1 text-2xl font-extrabold tabular-nums ${
                    result.quality.ocr_missing_prov_ratio > 0.2
                      ? "text-amber-accent"
                      : "text-charcoal"
                  }`}
                >
                  {(result.quality.ocr_missing_prov_ratio * 100).toFixed(1)}%
                </div>
              </div>
              <div className="rounded-[20px] bg-white border border-border-subtle p-4">
                <div className="text-[11px] font-semibold text-charcoal-muted">
                  inferred_null_range_fields
                </div>
                <div
                  className={`mt-1 text-2xl font-extrabold tabular-nums ${
                    result.quality.inferred_null_range_fields > 0
                      ? "text-amber-accent"
                      : "text-charcoal"
                  }`}
                >
                  {result.quality.inferred_null_range_fields}
                </div>
              </div>
              <div className="rounded-[20px] bg-white border border-border-subtle p-4">
                <div className="text-[11px] font-semibold text-charcoal-muted">
                  ocr_chunk_count
                </div>
                <div className="mt-1 text-2xl font-extrabold text-charcoal tabular-nums">
                  {result.quality.ocr_chunk_count}
                </div>
              </div>
              <div className="rounded-[20px] bg-white border border-border-subtle p-4 sm:col-span-2">
                <div className="text-[11px] font-semibold text-charcoal-muted">
                  ocr_total_chars
                </div>
                <div className="mt-1 text-2xl font-extrabold text-charcoal tabular-nums">
                  {result.quality.ocr_total_chars.toLocaleString()}
                </div>
                <div className="text-[11px] text-charcoal-muted mt-0.5">
                  {result.offset_basis}
                </div>
              </div>
            </div>
          )}
        </div>
      </div>

      {/* Results: Code Candidates & DocChunks */}
      {result && (
        <div className="grid grid-cols-1 lg:grid-cols-12 gap-6">
          {/* Code Candidates */}
          <section className="lg:col-span-7 rounded-[28px] bg-white border border-border-subtle p-6 space-y-4">
            <div className="flex flex-col sm:flex-row sm:items-center justify-between gap-3">
              <div>
                <h2 className="text-lg font-extrabold text-charcoal flex items-center gap-2">
                  <Sparkles className="w-4 h-4 text-charcoal" />
                  Code Candidates ({candidates.length})
                </h2>
                <p className="text-xs text-charcoal-muted">
                  Edit any code inline to confirm a human override over the AI
                  suggestion.
                </p>
              </div>
              <div className="flex items-center gap-1.5 flex-wrap">
                {systems.map((sys) => (
                  <button
                    key={sys}
                    type="button"
                    onClick={() => setSystemFilter(sys)}
                    className={`rounded-full px-3 py-1 text-[11px] font-bold transition-colors cursor-pointer ${
                      systemFilter === sys
                        ? "bg-charcoal text-white"
                        : "bg-soft text-charcoal-muted hover:text-charcoal"
                    }`}
                  >
                    {sys}
                  </button>
                ))}
              </div>
            </div>

            {filteredCandidates.length === 0 ? (
              <div className="rounded-[20px] bg-soft p-6 text-center text-xs text-charcoal-muted">
                No code candidates found for filter {systemFilter}.
              </div>
            ) : (
              <div className="space-y-3 max-h-[520px] overflow-y-auto pr-1">
                {filteredCandidates.map((cand, idx) => {
                  const key = candidates.indexOf(cand);
                  const currentVal = editedCodes[key] ?? cand.code;
                  const isOverridden =
                    editedCodes[key] !== undefined &&
                    editedCodes[key] !== cand.code;
                  const isConfirmed = Boolean(confirmedIdx[key]);

                  return (
                    <div
                      key={`${cand.system}-${cand.code}-${idx}`}
                      className={`rounded-[20px] p-4 border transition-colors ${
                        isOverridden
                          ? "bg-lime-soft/55 border-lime-primary"
                          : "bg-soft border-border-subtle"
                      }`}
                    >
                      <div className="flex items-start justify-between gap-3 flex-wrap">
                        <div className="flex items-center gap-1.5 flex-wrap">
                          <DarkMetaPill>{cand.system}</DarkMetaPill>
                          <span className="text-xs font-bold text-charcoal tabular-nums">
                            conf: {(cand.score * 100).toFixed(0)}%
                          </span>
                          {cand.source_chunk_id && (
                            <span className="rounded-full bg-white border border-border-subtle px-2.5 py-0.5 text-[11px] font-mono text-charcoal-muted">
                              {cand.source_chunk_id}
                            </span>
                          )}
                          {cand.char_span && (
                            <span className="rounded-full bg-white border border-border-subtle px-2.5 py-0.5 text-[11px] font-mono text-charcoal-muted tabular-nums">
                              span {cand.char_span[0]}–{cand.char_span[1]}
                            </span>
                          )}
                        </div>
                        {isOverridden && (
                          <span className="inline-flex items-center gap-1 rounded-full bg-charcoal px-2.5 py-0.5 text-[11px] font-bold text-lime-primary">
                            <Edit3 className="w-3 h-3" />
                            Human Override
                          </span>
                        )}
                      </div>

                      <div className="mt-2 text-sm font-semibold text-charcoal">
                        {cand.display}
                      </div>

                      <div className="mt-3 flex flex-col sm:flex-row sm:items-center gap-2">
                        <input
                          type="text"
                          value={currentVal}
                          onChange={(e) => {
                            setEditedCodes((prev) => ({
                              ...prev,
                              [key]: e.target.value,
                            }));
                            setConfirmedIdx((prev) => ({
                              ...prev,
                              [key]: false,
                            }));
                          }}
                          className="flex-1 rounded-full bg-white border border-border-subtle px-3.5 py-1.5 text-xs font-mono font-bold text-charcoal focus:outline-none focus:border-charcoal"
                        />
                        <button
                          type="button"
                          onClick={() =>
                            setConfirmedIdx((prev) => ({
                              ...prev,
                              [key]: true,
                            }))
                          }
                          className={`inline-flex items-center justify-center gap-1.5 rounded-full px-4 py-1.5 text-xs font-bold cursor-pointer transition-colors ${
                            isConfirmed
                              ? "bg-lime-primary text-charcoal"
                              : "bg-charcoal text-white hover:bg-[#313633]"
                          }`}
                        >
                          <CheckCircle2 className="w-3.5 h-3.5" />
                          {isConfirmed ? "Confirmed" : "Confirm"}
                        </button>
                      </div>
                    </div>
                  );
                })}
              </div>
            )}
          </section>

          {/* DocChunks Preview */}
          <section className="lg:col-span-5 rounded-[28px] bg-soft border border-border-subtle p-6 space-y-4">
            <div>
              <h2 className="text-lg font-extrabold text-charcoal flex items-center gap-2">
                <Layers className="w-4 h-4 text-charcoal" />
                Extracted Chunks ({result.chunks.length})
              </h2>
              <p className="text-xs text-charcoal-muted">
                Source provenance used for strict literal citation verification.
              </p>
            </div>

            <div className="space-y-3 max-h-[520px] overflow-y-auto pr-1">
              {result.chunks.map((chunk) => (
                <div
                  key={chunk.chunk_id}
                  className="rounded-[20px] bg-white border border-border-subtle p-4 space-y-2"
                >
                  <div className="flex items-center gap-1.5 flex-wrap">
                    <DarkMetaPill>Page {chunk.page_no}</DarkMetaPill>
                    <DarkMetaPill>Chunk: {chunk.chunk_id}</DarkMetaPill>
                  </div>
                  <p className="text-xs text-charcoal leading-relaxed whitespace-pre-wrap">
                    {chunk.text}
                  </p>
                  <div className="flex items-center justify-between text-[11px] font-mono text-charcoal-muted pt-1 border-t border-border-subtle/70 tabular-nums">
                    <span>
                      chars {chunk.char_start}–{chunk.char_end}
                    </span>
                    <span className="flex items-center gap-1">
                      <FileText className="w-3 h-3" />
                      {chunk.sha256.slice(0, 10)}…
                    </span>
                  </div>
                </div>
              ))}
            </div>
          </section>
        </div>
      )}
    </div>
  );
}
