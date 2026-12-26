"""Tests for Next-Stage Upgrades #4-#5 (feat/prod-hardening)."""

from __future__ import annotations

import json
import os
from datetime import datetime, timedelta, timezone
from pathlib import Path
from unittest.mock import patch

import numpy as np
import pytest
from fastapi.testclient import TestClient

import mediclaim_ml.app as api_module
import mediclaim_ml.ingest as ingest
from mediclaim_ml.calibrate_explain import SplitConformalAbstainer
from mediclaim_ml.catalog_loader import CodingCatalog
from mediclaim_ml.embeddings import rerank_policy_hits
from mediclaim_ml.persistence import (
    PostgresClaimRepositoryScaffold,
    SQLiteConsentAndReadRepository,
    build_repository,
    redact_phi_text,
)
from mediclaim_ml.rules_and_ledger import (
    Ed25519LedgerSigner,
    append_ledger_entry,
    build_fhir_claim_response_draft,
    validate_fhir_claim_response,
    verify_chain,
)
from mediclaim_ml.schemas import ClaimInput, PolicyHit
from mediclaim_ml.shadow_mode import ShadowRecord, evaluate_shadow_mode


def test_enable_docling_fails_loudly_when_unavailable(tmp_path: Path):
    fake_pdf = tmp_path / "sample.pdf"
    fake_pdf.write_bytes(b"%PDF-1.4\n1 0 obj<<>>endobj\ntrailer<<>>\n%%EOF")
    with patch.dict(os.environ, {"MEDICLAIM_ENABLE_DOCLING": "true"}):
        with patch.object(ingest, "DocumentConverter", None):
            with pytest.raises(ingest.DocumentExtractionError):
                ingest.ingest_document(fake_pdf)


def test_enable_neural_retrieval_fails_loudly_without_flagembedding():
    with patch.dict(os.environ, {"MEDICLAIM_ENABLE_NEURAL_RETRIEVAL": "true"}):
        with patch("importlib.util.find_spec", return_value=None):
            with pytest.raises(RuntimeError, match="FlagEmbedding"):
                api_module._get_policy_retriever()


def test_rerank_policy_hits_boosts_exclusion_clauses():
    hits = [
        PolicyHit(
            chunk_id="C1",
            page_no=1,
            text="General wellness benefit overview.",
            dense_score=0.8,
            sparse_score=0.8,
            rrf_score=0.030,
        ),
        PolicyHit(
            chunk_id="C2",
            page_no=2,
            text="Exclusion: pre-existing disease has a waiting period and sub-limit.",
            dense_score=0.75,
            sparse_score=0.75,
            rrf_score=0.025,
        ),
    ]
    reranked = rerank_policy_hits("waiting period", hits, top_n=2, use_neural=False)
    assert reranked[0].chunk_id == "C2"


def test_split_conformal_abstainer():
    y_cal = np.array([0, 0, 0, 0, 1, 1, 1, 1])
    p_cal = np.array([0.1, 0.2, 0.3, 0.4, 0.6, 0.7, 0.8, 0.9])
    ab = SplitConformalAbstainer(alpha=0.25).fit(y_cal, p_cal)
    assert ab.predict_set(0.05) == {0}
    assert ab.predict_set(0.95) == {1}
    assert ab.should_abstain_to_amber(0.50) is True


def test_ed25519_ledger_signing_and_tamper_detection():
    signer = Ed25519LedgerSigner()
    chain = []
    append_ledger_entry(
        chain, "CLAIM_RECEIVED", {"claim_id": "CLM-SIGN-1"}, signer_fn=signer.sign
    )
    append_ledger_entry(
        chain, "ML_RISK", {"risk": 0.25}, signer_fn=signer.sign
    )
    assert verify_chain(chain, public_key=signer.public_key, require_signatures=True) is True

    # Tamper signature -> rejected
    bad_sig = [e.model_dump(mode="json") | {"signature": "00" * 64} for e in chain]
    assert verify_chain(bad_sig, public_key=signer.public_key, require_signatures=True) is False


def test_catalog_loader_csv_and_json_and_fhir_validation(tmp_path: Path):
    json_cat = tmp_path / "nhcx.json"
    json_cat.write_text(
        json.dumps(
            [{"system": "HBP", "code": "SB001A", "display": "Sample HBP 2.2", "profile": "INDIA_NHCX"}]
        ),
        encoding="utf-8",
    )
    loaded = CodingCatalog.load(json_cat, profile="INDIA_NHCX")
    assert loaded.lookup("HBP", "SB001A") is not None

    claim = ClaimInput(
        claim_id="CLM-FHIR-1",
        patient_id="P1",
        provider_id="PR1",
        payer_id="PAY1",
        claim_type="INPATIENT",
        hospital_tier="TIER_1",
        icd10_code="J18.9",
        requested_amount=10000.0,
        sum_insured_remaining=100000.0,
        room_rent_claimed=3000.0,
        room_rent_cap=4000.0,
        days_since_inception=100,
        policy_waiting_period_days=30,
    )
    draft = build_fhir_claim_response_draft(claim, "APPROVE", ["ok"], [])
    ok, errs = validate_fhir_claim_response(draft)
    assert ok is True
    assert errs == []

    bad = dict(draft)
    bad.pop("outcome", None)
    ok_bad, errs_bad = validate_fhir_claim_response(bad)
    assert ok_bad is False
    assert any("outcome" in e for e in errs_bad)


def test_dpdp_consent_phi_redaction_and_postgres_scaffold(tmp_path: Path):
    assert "[REDACTED_EMAIL]" in redact_phi_text("email john@example.com")
    assert "[REDACTED_PHONE]" in redact_phi_text("call 9876543210")

    repo = SQLiteConsentAndReadRepository(tmp_path / "dpdp.sqlite3")
    repo.initialize()
    future = (datetime.now(timezone.utc) + timedelta(days=30)).isoformat().replace("+00:00", "Z")
    repo.record_consent(
        subject_id="PAT-1",
        purpose="claim_chat_explanation",
        artifact_id="ART-1",
        expires_at=future,
    )
    assert repo.has_valid_consent(subject_id="PAT-1", purpose="claim_chat_explanation") is True
    assert repo.withdraw_consent(subject_id="PAT-1", purpose="claim_chat_explanation") is True
    assert repo.has_valid_consent(subject_id="PAT-1", purpose="claim_chat_explanation") is False

    with patch.dict(os.environ, {"DATABASE_URL": "postgresql://user:pass@localhost/db"}):
        pg = build_repository(tmp_path / "unused.sqlite3")
        assert isinstance(pg, PostgresClaimRepositoryScaffold)


def test_shadow_mode_metrics():
    records = [
        ShadowRecord("C1", "APPROVE", 0.1, "APPROVE", 0, 25.0),
        ShadowRecord("C2", "DENY", 0.9, "DENY", 1, 45.0),
        ShadowRecord("C3", "REQUEST_INFO", 0.5, "APPROVE", 0, 70.0),
        ShadowRecord("C4", "APPROVE", 0.2, "APPROVE", 0, 30.0),
    ]
    res = evaluate_shadow_mode(records)
    assert res["n_claims"] == 4
    assert res["agreement_rate"] == pytest.approx(0.75)
    assert res["override_rate"] == pytest.approx(0.25)
    assert res["tat_compliance_rate"] == pytest.approx(0.75)
    assert res["pr_auc"] == pytest.approx(1.0)


def test_prod_auth_guard_and_claims_read_endpoints(tmp_path: Path):
    db_file = tmp_path / "api_test.sqlite3"
    app = api_module.create_app(db_path=db_file)
    with patch.dict(
        os.environ,
        {
            "ENV": "production",
            "MEDICLAIM_API_TOKEN": "api-secret",
            "MEDICLAIM_REVIEWER_TOKEN": "rev-secret",
        },
    ):
        with TestClient(app) as client:
            # /health stays open
            assert client.get("/health").status_code == 200
            # /claims requires Bearer token in production
            assert client.get("/claims").status_code == 401
            assert (
                client.get("/claims", headers={"Authorization": "Bearer wrong"}).status_code
                == 403
            )
            ok = client.get("/claims", headers={"Authorization": "Bearer api-secret"})
            assert ok.status_code == 200
            assert ok.json()["items"] == []
