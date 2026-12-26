// Verbatim TypeScript contracts matching mediclaim_ml/schemas.py and app.py

export type CodeSystem = "CPT" | "ICD10" | "RXNORM" | "SNOMED_CT" | "HBP";

export type AiSignal = "APPROVE" | "DENY" | "REQUEST_INFO";

export type HitlLane =
  | "GREEN_FAST_TRACK"
  | "AMBER_CODER_QUEUE"
  | "RED_CLINICIAN_REVIEW";

export type ShapDirection = "increases_denial_risk" | "lowers_denial_risk";

export interface DocChunk {
  chunk_id: string;
  page_no: number;
  text: string;
  char_start: number;
  char_end: number;
  bbox?: Record<string, unknown> | null;
  sha256: string;
}

export interface ExtractionQuality {
  ocr_chunk_count: number;
  ocr_total_chars: number;
  ocr_chars_per_page: number;
  ocr_missing_prov_ratio: number;
  inferred_null_range_fields: number;
}

export interface PolicyHit {
  chunk_id: string;
  page_no: number;
  text: string;
  dense_score: number;
  sparse_score: number;
  rrf_score: number;
}

export interface RetrievalFeatures {
  policy_top_dense_score: number;
  policy_top_sparse_score: number;
  policy_top1_rrf_margin: number;
}

export interface CodeCandidate {
  system: CodeSystem;
  code: string;
  display: string;
  score: number;
  source_chunk_id?: string | null;
  char_span?: [number, number] | null;
}

export interface ClaimInput {
  claim_id: string;
  patient_id: string;
  provider_id: string;
  payer_id: string;
  claim_type: string;
  hospital_tier: string;
  icd10_code: string;
  cpt_code?: string | null;
  medications: string[];
  requested_amount: number;
  sum_insured_remaining: number;
  room_rent_claimed: number;
  room_rent_cap: number;
  days_since_inception?: number | null;
  policy_waiting_period_days: number;
  prior_preauth_count_episode: number;
  drug_severe_flag_count: number;
  inferred_null_range_fields: number;
}

export interface Citation {
  chunk_id: string;
  page_no: number;
  quote: string;
}

export interface ShapDriver {
  feature: string;
  value: string | number | null;
  log_odds_impact: number;
  direction: ShapDirection;
}

export interface MlRiskOutput {
  calibrated_denial_risk: number;
  model_version: string;
  top_shap_drivers: ShapDriver[];
}

export interface LedgerEntry {
  prev_hash: string;
  stage: string;
  ts: string;
  payload: Record<string, unknown>;
  entry_hash: string;
}

export interface DrugFlag {
  severity?: string;
  drug?: string;
  message?: string;
  description?: string;
  source?: string;
  source_url?: string;
  url?: string;
  [key: string]: unknown;
}

export interface AdjudicationResponse {
  claim_id: string;
  claim_status: "PENDING_HUMAN_APPROVAL";
  ai_signal: AiSignal;
  hitl_lane: HitlLane;
  reasons: string[];
  ml_risk: MlRiskOutput;
  verified_citations: Citation[];
  dropped_unverified_quotes: number;
  drug_flags: DrugFlag[];
  audit_ledger: LedgerEntry[];
  chain_valid: boolean;
  fhir_claim_response_draft: Record<string, unknown>;
}

export interface HealthResponse {
  status: string;
  ready: boolean;
  readiness: boolean;
  model_version: string;
  coding_profile: string;
  loaded_components: Record<string, boolean>;
  loaded_component_names: string[];
  artifact_readiness: Record<
    string,
    { ready: boolean; path: string | null; filename: string | null }
  >;
  prototype_demo_store: boolean;
  claim_status_invariant: "PENDING_HUMAN_APPROVAL";
}

export interface IntakeExtractResponse {
  chunks: DocChunk[];
  quality: ExtractionQuality;
  quality_features: ExtractionQuality;
  extraction_quality: ExtractionQuality;
  engine_used: string;
  coding_profile: string;
  code_candidates: CodeCandidate[];
  candidates: CodeCandidate[];
  cpt_candidates: CodeCandidate[];
  icd10_candidates: CodeCandidate[];
  rxnorm_candidates: CodeCandidate[];
  hbp_candidates: CodeCandidate[];
  snomed_candidates: CodeCandidate[];
  offset_basis: string;
  claim_status_invariant: "PENDING_HUMAN_APPROVAL";
}

export interface AdjudicateRequestPayload {
  claim: ClaimInput;
  extraction_quality?: ExtractionQuality;
  retrieval_features?: RetrievalFeatures;
  policy_chunks?: Record<string, string>;
  proposed_quotes?: Citation[];
}

export interface ReviewRequestPayload {
  reviewer_id: string;
  final_decision: AiSignal;
  override_reason?: string;
  overridden_codes?: string[];
}

export interface ReviewResponse {
  claim_id: string;
  reviewer_id: string;
  final_decision: AiSignal;
  decision: AiSignal;
  overridden_codes: unknown[];
  override_reason: string | null;
  override_record_id: number;
  ledger_entry: LedgerEntry;
  audit_ledger: LedgerEntry[];
  chain_valid: boolean;
  final_decision_sealed: boolean;
  prototype_demo_store: boolean;
  prototype_store_notice: string;
}

export interface LedgerVerifyResponse {
  chain_valid: boolean;
}

export interface ChatExplainRequestPayload {
  claim_id?: string;
  question: string;
  proposed_quotes?: Citation[];
  policy_chunks?: Record<string, string>;
  ml_risk?: MlRiskOutput;
  claim?: ClaimInput;
  extraction_quality?: ExtractionQuality;
  retrieval_features?: RetrievalFeatures;
}

export interface ChatExplainResponse {
  claim_id: string | null;
  question_received: boolean;
  answer: string;
  verified_citations: Citation[];
  citations: Citation[];
  top_shap_drivers: ShapDriver[];
  shap_drivers: ShapDriver[];
  model_version: string | null;
  calibrated_denial_risk: number | null;
  ml_risk_context: string | null;
  dropped_unverified_quotes: number;
  unverified_quotes_dropped: number;
  refused_unverified_clauses: boolean;
  grounding_note: string;
  claim_status: "PENDING_HUMAN_APPROVAL";
}

/** Local record stored in browser storage strictly from real backend responses */
export interface StoredClaimRecord {
  claim_id: string;
  claim_input: ClaimInput;
  policy_chunks?: Record<string, string>;
  response: AdjudicationResponse;
  sealed_review?: ReviewResponse;
  created_at: string;
  updated_at: string;
}

export const GREEN_MAX_RISK = 0.15;
export const RED_MIN_RISK = 0.65;
