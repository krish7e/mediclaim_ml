"""Shared Pydantic v2 contracts used across all MediClaim ML stages."""

from __future__ import annotations

from datetime import datetime, timezone
from typing import Any, Literal

from pydantic import BaseModel, ConfigDict, Field, field_validator


class ContractModel(BaseModel):
    """Base contract: reject unknown fields, non-finite floats, and bad updates."""

    model_config = ConfigDict(
        extra="forbid",
        validate_assignment=True,
        allow_inf_nan=False,
    )


class DocChunk(ContractModel):
    """A provenance-preserving chunk produced by layout-aware perception."""

    chunk_id: str
    page_no: int
    text: str
    char_start: int
    char_end: int
    bbox: dict[str, Any] | None = None
    sha256: str


class ExtractionQuality(ContractModel):
    """Per-document perception quality signals used by downstream stages."""

    ocr_chunk_count: int = Field(ge=0)
    ocr_total_chars: int = Field(ge=0)
    ocr_chars_per_page: float = Field(ge=0)
    ocr_missing_prov_ratio: float = Field(ge=0, le=1)
    inferred_null_range_fields: int = Field(ge=0)


class PolicyHit(ContractModel):
    """A policy chunk retrieved for a claim, with dense/sparse/RRF scores."""

    chunk_id: str
    page_no: int
    text: str
    dense_score: float
    sparse_score: float
    rrf_score: float


class RetrievalFeatures(ContractModel):
    """Aggregate retrieval signals exposed to tabular risk scoring."""

    policy_top_dense_score: float
    policy_top_sparse_score: float
    policy_top1_rrf_margin: float


class CodeCandidate(ContractModel):
    """A normalized clinical/billing code candidate and its source provenance."""

    system: Literal["CPT", "ICD10", "RXNORM", "SNOMED_CT", "HBP"]
    code: str
    display: str
    score: float
    source_chunk_id: str | None = None
    char_span: tuple[int, int] | None = None


class ClaimInput(ContractModel):
    """Claim-level input contract for adjudication."""

    claim_id: str
    patient_id: str
    provider_id: str
    payer_id: str
    claim_type: str
    hospital_tier: str
    icd10_code: str
    cpt_code: str | None = None
    medications: list[str] = Field(default_factory=list)
    requested_amount: float = Field(gt=0)
    sum_insured_remaining: float = Field(ge=0)
    room_rent_claimed: float = Field(ge=0)
    room_rent_cap: float = Field(gt=0)
    days_since_inception: int | None = None
    policy_waiting_period_days: int = Field(default=30, ge=0)
    prior_preauth_count_episode: int = Field(default=0, ge=0)
    drug_severe_flag_count: int = Field(default=0, ge=0)
    inferred_null_range_fields: int = Field(default=0, ge=0)


class Citation(ContractModel):
    """A literal source quote that has been verified against a document chunk."""

    chunk_id: str
    page_no: int
    quote: str


class ShapDriver(ContractModel):
    """One SHAP contribution for a tabular risk prediction."""

    feature: str
    value: str | float | None
    log_odds_impact: float
    direction: Literal["increases_denial_risk", "lowers_denial_risk"]


class MlRiskOutput(ContractModel):
    """Calibrated tabular denial-risk prediction with explainability."""

    calibrated_denial_risk: float = Field(ge=0, le=1)
    model_version: str
    top_shap_drivers: list[ShapDriver]


class LedgerEntry(ContractModel):
    """One tamper-evident entry in the SHA-256 hash-chained audit ledger."""

    prev_hash: str
    stage: str
    ts: str
    payload: dict[str, Any]
    entry_hash: str

    @field_validator("ts", mode="before")
    @classmethod
    def _validate_and_normalize_utc_timestamp(cls, value: Any) -> str:
        if isinstance(value, datetime):
            parsed = value
        elif isinstance(value, str):
            raw = value.strip()
            if raw.endswith(("Z", "z")):
                raw = f"{raw[:-1]}+00:00"
            try:
                parsed = datetime.fromisoformat(raw)
            except ValueError as exc:
                raise ValueError("ts must be a valid ISO-8601 timestamp") from exc
        else:
            raise ValueError("ts must be an ISO-8601 string or datetime")

        if parsed.tzinfo is None or parsed.utcoffset() is None:
            raise ValueError("ts must be timezone-aware so it can be normalized to UTC")

        return parsed.astimezone(timezone.utc).isoformat().replace("+00:00", "Z")


class AdjudicationResponse(ContractModel):
    """Final API contract. Decisions remain pending explicit human approval."""

    claim_id: str
    claim_status: Literal["PENDING_HUMAN_APPROVAL"] = "PENDING_HUMAN_APPROVAL"
    ai_signal: Literal["APPROVE", "DENY", "REQUEST_INFO"]
    hitl_lane: Literal[
        "GREEN_FAST_TRACK",
        "AMBER_CODER_QUEUE",
        "RED_CLINICIAN_REVIEW",
    ]
    reasons: list[str]
    ml_risk: MlRiskOutput
    verified_citations: list[Citation]
    dropped_unverified_quotes: int = Field(ge=0)
    drug_flags: list[dict[str, Any]]
    audit_ledger: list[LedgerEntry]
    chain_valid: bool
    fhir_claim_response_draft: dict[str, Any]
