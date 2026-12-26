"""Stage 0 verification tests for configuration and shared contracts."""

from __future__ import annotations

import importlib
from datetime import datetime, timezone
from pathlib import Path

import pytest
from pydantic import ValidationError

import mediclaim_ml.config as config
from mediclaim_ml.schemas import (
    AdjudicationResponse,
    Citation,
    ClaimInput,
    CodeCandidate,
    DocChunk,
    ExtractionQuality,
    LedgerEntry,
    MlRiskOutput,
    PolicyHit,
    RetrievalFeatures,
    ShapDriver,
)


def _valid_claim_kwargs(**overrides):
    data = {
        "claim_id": "CLM-0001",
        "patient_id": "PAT-001",
        "provider_id": "PRV-001",
        "payer_id": "PAY-001",
        "claim_type": "INPATIENT",
        "hospital_tier": "TIER_2",
        "icd10_code": "E11.9",
        "cpt_code": "99213",
        "medications": ["Metformin"],
        "requested_amount": 12500.0,
        "sum_insured_remaining": 500000.0,
        "room_rent_claimed": 3000.0,
        "room_rent_cap": 5000.0,
        "days_since_inception": 120,
    }
    data.update(overrides)
    return data


def _valid_ledger_entry(**overrides):
    data = {
        "prev_hash": "0" * 64,
        "stage": "INGEST",
        "ts": "2026-12-23T12:00:00Z",
        "payload": {"claim_id": "CLM-0001"},
        "entry_hash": "a" * 64,
    }
    data.update(overrides)
    return LedgerEntry(**data)


def _valid_adjudication_kwargs(**overrides):
    data = {
        "claim_id": "CLM-0001",
        "claim_status": "PENDING_HUMAN_APPROVAL",
        "ai_signal": "APPROVE",
        "hitl_lane": "GREEN_FAST_TRACK",
        "reasons": ["Policy criteria satisfied", "All citations verified"],
        "ml_risk": MlRiskOutput(
            calibrated_denial_risk=0.08,
            model_version=config.MODEL_VERSION,
            top_shap_drivers=[
                ShapDriver(
                    feature="room_rent_ratio",
                    value=0.6,
                    log_odds_impact=-0.42,
                    direction="lowers_denial_risk",
                )
            ],
        ),
        "verified_citations": [
            Citation(chunk_id="CH-001", page_no=2, quote="Room rent is capped at 1% of sum insured.")
        ],
        "dropped_unverified_quotes": 1,
        "drug_flags": [],
        "audit_ledger": [_valid_ledger_entry()],
        "chain_valid": True,
        "fhir_claim_response_draft": {"resourceType": "ClaimResponse", "status": "draft"},
    }
    data.update(overrides)
    return data


def test_doc_chunk_and_extraction_quality_instantiation():
    chunk = DocChunk(
        chunk_id="CH-001",
        page_no=2,
        text="Room rent is capped at 1% of sum insured.",
        char_start=120,
        char_end=166,
        bbox={"x0": 10.0, "y0": 20.0, "x1": 300.0, "y1": 40.0},
        sha256="b" * 64,
    )
    assert chunk.bbox is not None
    assert chunk.char_end > chunk.char_start

    no_bbox = DocChunk(
        chunk_id="CH-002",
        page_no=1,
        text="Policy schedule",
        char_start=0,
        char_end=15,
        bbox=None,
        sha256="c" * 64,
    )
    assert no_bbox.bbox is None

    quality = ExtractionQuality(
        ocr_chunk_count=42,
        ocr_total_chars=8100,
        ocr_chars_per_page=1620.0,
        ocr_missing_prov_ratio=0.05,
        inferred_null_range_fields=2,
    )
    assert quality.ocr_chunk_count == 42
    assert 0.0 <= quality.ocr_missing_prov_ratio <= 1.0


def test_retrieval_and_code_candidate_instantiation():
    hit = PolicyHit(
        chunk_id="CH-001",
        page_no=2,
        text="Room rent is capped at 1% of sum insured.",
        dense_score=0.82,
        sparse_score=6.4,
        rrf_score=0.031,
    )
    features = RetrievalFeatures(
        policy_top_dense_score=hit.dense_score,
        policy_top_sparse_score=hit.sparse_score,
        policy_top1_rrf_margin=0.012,
    )
    assert features.policy_top_dense_score == pytest.approx(0.82)

    candidate = CodeCandidate(
        system="CPT",
        code="99213",
        display="Office or other outpatient visit, established patient",
        score=0.97,
        source_chunk_id="CH-009",
        char_span=(12, 17),
    )
    assert candidate.system == "CPT"
    assert candidate.char_span == (12, 17)

    no_source = CodeCandidate(
        system="HBP",
        code="HBP-001",
        display="Placeholder package code",
        score=0.5,
        source_chunk_id=None,
        char_span=None,
    )
    assert no_source.source_chunk_id is None

    with pytest.raises(ValidationError):
        CodeCandidate(system="UNKNOWN", code="X", display="Invalid", score=0.1)


def test_claim_input_defaults_and_instantiation():
    claim = ClaimInput(**_valid_claim_kwargs())
    assert claim.requested_amount == pytest.approx(12500.0)
    assert claim.policy_waiting_period_days == 30
    assert claim.prior_preauth_count_episode == 0
    assert claim.drug_severe_flag_count == 0
    assert claim.inferred_null_range_fields == 0

    minimal = ClaimInput(
        claim_id="CLM-0002",
        patient_id="PAT-002",
        provider_id="PRV-002",
        payer_id="PAY-002",
        claim_type="OUTPATIENT",
        hospital_tier="TIER_1",
        icd10_code="J06.9",
        requested_amount=1500.0,
        sum_insured_remaining=0.0,
        room_rent_claimed=0.0,
        room_rent_cap=1000.0,
    )
    assert minimal.cpt_code is None
    assert minimal.medications == []
    assert minimal.days_since_inception is None


@pytest.mark.parametrize("bad_amount", [-1.0, -0.01, 0.0])
def test_invalid_requested_amount_is_rejected(bad_amount):
    with pytest.raises(ValidationError) as exc_info:
        ClaimInput(**_valid_claim_kwargs(requested_amount=bad_amount))
    assert "requested_amount" in str(exc_info.value)


def test_other_claim_numeric_constraints_are_enforced():
    with pytest.raises(ValidationError):
        ClaimInput(**_valid_claim_kwargs(sum_insured_remaining=-1.0))
    with pytest.raises(ValidationError):
        ClaimInput(**_valid_claim_kwargs(room_rent_claimed=-1.0))
    with pytest.raises(ValidationError):
        ClaimInput(**_valid_claim_kwargs(room_rent_cap=0.0))


def test_ledger_entry_utc_timestamp_and_shap_contracts():
    entry = _valid_ledger_entry()
    assert entry.ts == "2026-12-23T12:00:00Z"

    with_offset = _valid_ledger_entry(ts="2026-12-23T17:30:00+05:30")
    assert with_offset.ts == "2026-12-23T12:00:00Z"

    as_datetime = _valid_ledger_entry(ts=datetime(2026, 12, 23, 12, 0, tzinfo=timezone.utc))
    assert as_datetime.ts == "2026-12-23T12:00:00Z"

    with pytest.raises(ValidationError):
        _valid_ledger_entry(ts="2026-12-23T12:00:00")
    with pytest.raises(ValidationError):
        _valid_ledger_entry(ts=datetime(2026, 12, 23, 12, 0))
    negative_offset = _valid_ledger_entry(ts="2026-12-23T07:00:00-05:00")
    assert negative_offset.ts == "2026-12-23T12:00:00Z"
    with pytest.raises(ValidationError):
        _valid_ledger_entry(ts="not-a-timestamp")

    driver = ShapDriver(
        feature="waiting_period_gap",
        value=None,
        log_odds_impact=0.73,
        direction="increases_denial_risk",
    )
    risk = MlRiskOutput(
        calibrated_denial_risk=0.72,
        model_version=config.MODEL_VERSION,
        top_shap_drivers=[driver],
    )
    assert risk.top_shap_drivers[0].value is None
    with pytest.raises(ValidationError):
        MlRiskOutput(calibrated_denial_risk=1.2, model_version="x", top_shap_drivers=[])
    with pytest.raises(ValidationError):
        ShapDriver(
            feature="x",
            value=1.0,
            log_odds_impact=0.1,
            direction="sideways",
        )


def test_adjudication_response_instantiation_and_pending_invariant():
    response = AdjudicationResponse(**_valid_adjudication_kwargs())
    assert response.claim_status == "PENDING_HUMAN_APPROVAL"
    assert response.chain_valid is True
    assert response.audit_ledger[0].stage == "INGEST"

    with pytest.raises(ValidationError):
        AdjudicationResponse(**_valid_adjudication_kwargs(claim_status=None))


def test_adjudication_response_rejects_non_pending_status():
    kwargs = _valid_adjudication_kwargs()
    kwargs.pop("claim_status")
    response = AdjudicationResponse(**kwargs)
    assert response.claim_status == "PENDING_HUMAN_APPROVAL"

    with pytest.raises(ValidationError):
        AdjudicationResponse(**_valid_adjudication_kwargs(claim_status="APPROVED"))

    with pytest.raises(ValidationError):
        AdjudicationResponse(**_valid_adjudication_kwargs(hitl_lane="GREEN"))
    with pytest.raises(ValidationError):
        AdjudicationResponse(**_valid_adjudication_kwargs(ai_signal="MAYBE"))


def test_config_loading_defaults(monkeypatch):
    try:
        monkeypatch.delenv("CODING_PROFILE", raising=False)
        importlib.reload(config)

        assert config.GREEN_MAX_RISK == pytest.approx(0.15)
        assert config.RED_MIN_RISK == pytest.approx(0.65)
        assert config.GREEN_MAX_RISK < config.RED_MIN_RISK
        assert config.MODEL_VERSION == "lgbm-v0.1.0"
        assert config.ARTIFACT_DIR == config.PACKAGE_DIR / "artifacts"
        assert config.CODING_PROFILE == "US_BENCHMARK"
        assert config.CODING_SYSTEM_MAP is config.CODING_PROFILES["US_BENCHMARK"]
        assert config.CODING_SYSTEM_MAP["procedure"] == "CPT"

        assert isinstance(config.USE_FP16, bool)
        assert config.DEVICE in {"cpu", "cuda"}
        assert config.CUDA_AVAILABLE is config.USE_FP16
        if config.DEVICE == "cuda":
            assert config.USE_FP16 is True
        else:
            assert config.USE_FP16 is False
    finally:
        monkeypatch.undo()
        importlib.reload(config)


def test_config_coding_profile_switch(monkeypatch):
    try:
        monkeypatch.setenv("CODING_PROFILE", "INDIA_NHCX")
        importlib.reload(config)
        assert config.CODING_PROFILE == "INDIA_NHCX"
        assert config.CODING_SYSTEM_MAP["procedure"] == "HBP"
        assert config.CODING_SYSTEM_MAP["diagnosis"] == "ICD10"
        assert config.CODING_SYSTEM_MAP["medication"] == "RXNORM"
        assert config.CODING_SYSTEM_MAP["clinical"] == "SNOMED_CT"

        monkeypatch.setenv("CODING_PROFILE", "not-a-profile")
        importlib.reload(config)
        assert config.CODING_PROFILE == "US_BENCHMARK"
    finally:
        monkeypatch.undo()
        importlib.reload(config)


def test_config_fp16_false_without_torch(monkeypatch):
    import builtins

    real_import = builtins.__import__

    def fake_import(name, globals=None, locals=None, fromlist=(), level=0):
        if name == "torch" or name.startswith("torch."):
            raise ModuleNotFoundError("No module named 'torch'")
        return real_import(name, globals, locals, fromlist, level)

    try:
        monkeypatch.setattr(builtins, "__import__", fake_import)
        importlib.reload(config)
        assert config.DEVICE == "cpu"
        assert config.USE_FP16 is False
        assert config.CUDA_AVAILABLE is False
    finally:
        monkeypatch.undo()
        importlib.reload(config)
