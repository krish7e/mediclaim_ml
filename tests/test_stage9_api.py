"""Stage 9 verification tests for the FastAPI serving layer."""

from __future__ import annotations

import io
import json
import sqlite3

import joblib
import lightgbm as lgb
import numpy as np
import pandas as pd
import pytest
from fastapi.testclient import TestClient

import mediclaim_ml.config as config
from mediclaim_ml.app import (
    PROTOTYPE_DB_FILENAME,
    ArtifactNotReadyError,
    PrototypeClaimStore,
    create_app,
)
from mediclaim_ml.calibrate_explain import calibrate_and_save
from mediclaim_ml.features import (
    ALL_FEATURES,
    CATEGORICAL_FEATURES,
    NUMERIC_FEATURES,
)
from mediclaim_ml.train_risk_model import (
    ENCODING_STATE_FILENAME,
    LGBM_MODEL_FILENAME,
    METADATA_FILENAME,
    _prep_dtypes,
)


def _synthetic_feature_frame(n_rows: int = 240) -> pd.DataFrame:
    """Two learnable risk clusters with balanced labels and chronological dates."""

    rng = np.random.default_rng(909)
    rows: list[dict] = []
    for index in range(n_rows):
        low_risk = index % 2 == 0
        if low_risk:
            row = {
                "log_requested_amount": float(np.log1p(rng.normal(8000, 1500))),
                "amount_to_sum_insured_ratio": float(rng.normal(0.04, 0.01)),
                "room_rent_to_cap_ratio": float(rng.normal(0.55, 0.08)),
                "days_since_inception": float(rng.normal(220, 25)),
                "waiting_period_slack_days": float(rng.normal(190, 25)),
                "missing_policy_inception_flag": 0.0,
                "ocr_chars_per_page": float(rng.normal(920, 60)),
                "ocr_missing_prov_ratio": float(rng.uniform(0.0, 0.05)),
                "policy_top_dense_score": float(rng.normal(0.86, 0.03)),
                "policy_top_sparse_score": float(rng.normal(3.6, 0.25)),
                "policy_top1_rrf_margin": float(rng.uniform(0.02, 0.04)),
                "drug_severe_flag_count": 0.0,
                "prior_preauth_count_episode": 0.0,
                "provider_oof_denial_rate": 0.05,
                "icd10_oof_amount_ratio": float(rng.normal(0.25, 0.05)),
                "payer_id": "PAY-001",
                "claim_type": "OUTPATIENT",
                "icd10_chapter": "J06",
                "hospital_tier": "TIER_1",
                "submitted_at": pd.Timestamp("2024-01-01") + pd.Timedelta(days=index),
                "is_denied_or_queried": 0,
            }
            if rng.random() < 0.03:
                row["is_denied_or_queried"] = 1
        else:
            row = {
                "log_requested_amount": float(rng.normal(11.4, 0.3)),
                "amount_to_sum_insured_ratio": float(rng.normal(0.85, 0.12)),
                "room_rent_to_cap_ratio": float(rng.normal(1.45, 0.15)),
                "days_since_inception": float(rng.normal(18, 6)),
                "waiting_period_slack_days": float(rng.normal(-12, 6)),
                "missing_policy_inception_flag": 0.0,
                "ocr_chars_per_page": float(rng.normal(480, 70)),
                "ocr_missing_prov_ratio": float(rng.uniform(0.25, 0.45)),
                "policy_top_dense_score": float(rng.normal(0.62, 0.04)),
                "policy_top_sparse_score": float(rng.normal(1.9, 0.25)),
                "policy_top1_rrf_margin": float(rng.uniform(0.001, 0.01)),
                "drug_severe_flag_count": float(rng.integers(1, 4)),
                "prior_preauth_count_episode": float(rng.integers(1, 4)),
                "provider_oof_denial_rate": 0.78,
                "icd10_oof_amount_ratio": float(rng.normal(1.55, 0.2)),
                "payer_id": "PAY-002",
                "claim_type": "INPATIENT",
                "icd10_chapter": "E11",
                "hospital_tier": "TIER_3",
                "submitted_at": pd.Timestamp("2024-01-01") + pd.Timedelta(days=index),
                "is_denied_or_queried": 1,
            }
            if rng.random() < 0.03:
                row["is_denied_or_queried"] = 0
        rows.append(row)
    frame = pd.DataFrame(rows)
    for column in NUMERIC_FEATURES:
        frame[column] = frame[column].astype("float32")
    # Include the explicit missing-category vocabulary marker in training.
    frame.loc[1, "payer_id"] = None
    frame.loc[3, "hospital_tier"] = None
    return frame


@pytest.fixture(scope="module")
def trained_artifact_dir(tmp_path_factory):
    artifact_dir = tmp_path_factory.mktemp("stage9_artifacts")
    frame = _synthetic_feature_frame(240)
    train_df = frame.iloc[:160].reset_index(drop=True)
    calib_df = frame.iloc[160:].reset_index(drop=True)

    train_X = _prep_dtypes(train_df.loc[:, ALL_FEATURES])
    model = lgb.LGBMClassifier(
        n_estimators=45,
        num_leaves=7,
        learning_rate=0.08,
        min_child_samples=6,
        random_state=909,
        n_jobs=1,
        verbosity=-1,
    )
    model.fit(train_X, train_df["is_denied_or_queried"].astype(int))

    encoding_state = {
        "version": 1,
        "target_col": "is_denied_or_queried",
        "smoothing": 20.0,
        "global_rate": 0.5,
        "global_med": 50_000.0,
        "provider_stats": {
            "PRV-CLEAN": {"count": 80, "mean": 0.05, "smoothed_rate": 0.05},
            "PRV-HIGH": {"count": 80, "mean": 0.78, "smoothed_rate": 0.78},
        },
        "chapter_amount_medians": {
            "J06": 50_000.0,
            "E11": 100_000.0,
        },
        "use_inner_oof": False,
    }
    metadata = {
        "model_version": config.MODEL_VERSION,
        "feature_list": list(ALL_FEATURES),
        "synthetic_test_artifact": True,
    }
    joblib.dump(model, artifact_dir / LGBM_MODEL_FILENAME)
    joblib.dump(encoding_state, artifact_dir / ENCODING_STATE_FILENAME)
    (artifact_dir / METADATA_FILENAME).write_text(
        json.dumps(metadata), encoding="utf-8"
    )
    calibrate_and_save(
        model,
        calib_df,
        target_col="is_denied_or_queried",
        method="sigmoid",
        artifact_dir=artifact_dir,
        encoding_state=encoding_state,
        verbose=False,
    )
    return artifact_dir


@pytest.fixture()
def client(trained_artifact_dir, tmp_path):
    db_path = tmp_path / PROTOTYPE_DB_FILENAME
    app = create_app(
        artifact_dir=trained_artifact_dir,
        db_path=db_path,
    )
    with TestClient(app) as test_client:
        test_client.db_path = db_path  # type: ignore[attr-defined]
        yield test_client


def _clean_claim(**overrides) -> dict:
    claim = {
        "claim_id": "CLM-GREEN-001",
        "patient_id": "PAT-PHI-DO-NOT-LOG",
        "provider_id": "PRV-CLEAN",
        "payer_id": "PAY-001",
        "claim_type": "OUTPATIENT",
        "hospital_tier": "TIER_1",
        "icd10_code": "J06.9",
        "cpt_code": "99213",
        "medications": [],
        "requested_amount": 10_000.0,
        "sum_insured_remaining": 500_000.0,
        "room_rent_claimed": 4_000.0,
        "room_rent_cap": 5_000.0,
        "days_since_inception": 120,
        "policy_waiting_period_days": 30,
        "prior_preauth_count_episode": 0,
        "drug_severe_flag_count": 0,
        "inferred_null_range_fields": 0,
    }
    claim.update(overrides)
    return claim


def test_health_reports_ready_artifacts_and_cors_defaults(client):
    response = client.get("/health")
    assert response.status_code == 200
    body = response.json()
    assert body["status"] == "ok"
    assert body["ready"] is True
    assert body["readiness"] is True
    assert body["model_version"] == config.MODEL_VERSION
    assert body["coding_profile"] == config.CODING_PROFILE
    assert set(body["loaded_components"]) == {
        "lgbm_risk_model",
        "calibrator",
        "encoding_state",
        "metadata",
        "risk_explainer",
    }
    assert all(body["loaded_components"].values())
    assert body["artifact_readiness"]["calibrator"]["ready"] is True
    assert body["claim_status_invariant"] == "PENDING_HUMAN_APPROVAL"

    preflight = client.options(
        "/health",
        headers={
            "Origin": "http://localhost:3000",
            "Access-Control-Request-Method": "GET",
        },
    )
    assert preflight.status_code == 200
    assert preflight.headers.get("access-control-allow-origin") == "http://localhost:3000"


def test_startup_fails_cleanly_when_artifacts_missing(tmp_path):
    app = create_app(artifact_dir=tmp_path, db_path=tmp_path / "demo.sqlite3")
    with pytest.raises(ArtifactNotReadyError, match="not been trained yet"):
        with TestClient(app):
            pass


def test_adjudicate_clean_claim_green_fast_track_and_schema(client):
    payload = {
        **_clean_claim(),
        "extraction_quality": {
            "ocr_chunk_count": 0,
            "ocr_total_chars": 0,
            "ocr_chars_per_page": 920.0,
            "ocr_missing_prov_ratio": 0.02,
            "inferred_null_range_fields": 0,
        },
        "retrieval_features": {
            "policy_top_dense_score": 0.86,
            "policy_top_sparse_score": 3.6,
            "policy_top1_rrf_margin": 0.03,
        },
    }
    response = client.post("/adjudicate", json=payload)
    assert response.status_code == 200, response.text
    body = response.json()

    assert body["claim_id"] == "CLM-GREEN-001"
    assert body["claim_status"] == "PENDING_HUMAN_APPROVAL"
    assert body["ai_signal"] == "APPROVE"
    assert body["hitl_lane"] == "GREEN_FAST_TRACK"
    assert body["ml_risk"]["calibrated_denial_risk"] < config.GREEN_MAX_RISK
    assert body["ml_risk"]["model_version"] == config.MODEL_VERSION
    assert len(body["ml_risk"]["top_shap_drivers"]) == 3
    assert body["dropped_unverified_quotes"] == 0
    assert body["verified_citations"] == []
    assert body["drug_flags"] == []
    assert body["chain_valid"] is True
    assert len(body["audit_ledger"]) >= 5
    assert all(
        entry["entry_hash"] and entry["prev_hash"] for entry in body["audit_ledger"]
    )
    draft = body["fhir_claim_response_draft"]
    assert draft["resourceType"] == "ClaimResponse"
    assert draft["status"] == "active"
    assert draft["outcome"] == "complete"
    assert "draft" in draft["disposition"].lower()
    assert "nhcx" in draft["disposition"].lower()
    assert "nrces" in draft["disposition"].lower()

    verified = client.post("/ledger/verify", json={"ledger": body["audit_ledger"]})
    assert verified.status_code == 200
    assert verified.json() == {"chain_valid": True}

    # Tampering one payload byte must fail ledger verification.
    tampered = json.loads(json.dumps(body["audit_ledger"]))
    tampered[2]["payload"]["model_version"] = "tampered-version"
    failed = client.post("/ledger/verify", json={"ledger": tampered})
    assert failed.status_code == 200
    assert failed.json() == {"chain_valid": False}

    # Deleting a middle entry must also fail ledger verification.
    deleted = json.loads(json.dumps(body["audit_ledger"]))
    del deleted[2]
    assert client.post("/ledger/verify", json={"ledger": deleted}).json() == {
        "chain_valid": False
    }


def test_adjudicate_hallucinated_quote_dropped_forces_red(client):
    policy_text = "Clause 4.2 Room rent is capped at 1% of sum insured per day."
    payload = {
        "claim": _clean_claim(claim_id="CLM-RED-001"),
        "extraction_quality": {
            "ocr_chunk_count": 0,
            "ocr_total_chars": 0,
            "ocr_chars_per_page": 920.0,
            "ocr_missing_prov_ratio": 0.02,
            "inferred_null_range_fields": 0,
        },
        "retrieval_features": {
            "policy_top_dense_score": 0.86,
            "policy_top_sparse_score": 3.6,
            "policy_top1_rrf_margin": 0.03,
        },
        "policy_chunks": [
            {
                "chunk_id": "POL-P1-0001",
                "page_no": 1,
                "text": policy_text,
            }
        ],
        "proposed_quotes": [
            {
                "chunk_id": "POL-P1-0001",
                "page_no": 1,
                "quote": "Room rent is capped at 1% of sum insured per day.",
            },
            {
                "chunk_id": "POL-P1-0001",
                "page_no": 1,
                "quote": "Room rent is covered at 500% of sum insured.",
            },
        ],
    }
    response = client.post("/adjudicate", json=payload)
    assert response.status_code == 200, response.text
    body = response.json()
    assert body["claim_status"] == "PENDING_HUMAN_APPROVAL"
    assert body["ai_signal"] == "APPROVE"
    assert body["ml_risk"]["calibrated_denial_risk"] < config.GREEN_MAX_RISK
    assert body["dropped_unverified_quotes"] == 1
    assert len(body["verified_citations"]) == 1
    assert body["verified_citations"][0]["quote"] == (
        "Room rent is capped at 1% of sum insured per day."
    )
    assert body["hitl_lane"] == "RED_CLINICIAN_REVIEW"
    assert body["chain_valid"] is True

    # Grounded Claim Chat returns only the verified quote and SHAP drivers.
    chat = client.post(
        "/chat/explain",
        json={
            "claim_id": "CLM-RED-001",
            "question": "Does the policy cover room rent at 500%?",
        },
    )
    assert chat.status_code == 200, chat.text
    chat_body = chat.json()
    assert len(chat_body["verified_citations"]) == 1
    assert chat_body["verified_citations"][0]["chunk_id"] == "POL-P1-0001"
    assert len(chat_body["top_shap_drivers"]) == 3
    assert chat_body["dropped_unverified_quotes"] == 1
    assert chat_body["refused_unverified_clauses"] is True
    assert chat_body["claim_status"] == "PENDING_HUMAN_APPROVAL"
    serialized_chat = json.dumps(chat_body)
    assert "500% of sum insured" not in serialized_chat
    assert "Room rent is capped at 1% of sum insured per day." in chat_body["answer"]


def test_review_seals_ledger_and_persists_sqlite_override_row(client):
    claim_id = "CLM-REVIEW-001"
    adjudicate = client.post(
        "/adjudicate", json=_clean_claim(claim_id=claim_id)
    )
    assert adjudicate.status_code == 200, adjudicate.text
    original_chain = adjudicate.json()["audit_ledger"]

    review_payload = {
        "reviewer_id": "REV-42",
        "final_decision": "DENY",
        "overridden_codes": [
            {"system": "ICD10", "code": "E11.65"},
            {"system": "CPT", "code": "99214"},
        ],
        "override_reason": "Clinical documentation supports alternate diagnosis.",
    }
    response = client.post(f"/claims/{claim_id}/review", json=review_payload)
    assert response.status_code == 200, response.text
    body = response.json()

    assert body["claim_id"] == claim_id
    assert body["reviewer_id"] == "REV-42"
    assert body["final_decision"] == "DENY"
    assert body["decision"] == "DENY"
    assert body["chain_valid"] is True
    assert body["final_decision_sealed"] is True
    assert body["ledger_entry"]["stage"] == "FINAL_DECISION_SEALED"
    assert len(body["audit_ledger"]) == len(original_chain) + 1
    assert body["audit_ledger"][-1]["prev_hash"] == original_chain[-1]["entry_hash"]
    assert (
        client.post("/ledger/verify", json=body["audit_ledger"]).json()
        == {"chain_valid": True}
    )

    # The prototype SQLite store persisted the override telemetry row.
    db_path = client.db_path  # type: ignore[attr-defined]
    connection = sqlite3.connect(db_path)
    connection.row_factory = sqlite3.Row
    try:
        rows = connection.execute(
            "SELECT * FROM reviewer_overrides WHERE claim_id = ?", (claim_id,)
        ).fetchall()
        assert len(rows) == 1
        row = rows[0]
        assert row["reviewer_id"] == "REV-42"
        assert row["final_decision"] == "DENY"
        assert row["decision"] == "DENY"
        assert json.loads(row["overridden_codes"]) == review_payload[
            "overridden_codes"
        ]
        assert row["override_reason"] == review_payload["override_reason"]
        assert row["created_at"]

        claim_row = connection.execute(
            "SELECT final_decision, reviewer_id FROM claims WHERE claim_id = ?",
            (claim_id,),
        ).fetchone()
        assert claim_row["final_decision"] == "DENY"
        assert claim_row["reviewer_id"] == "REV-42"
    finally:
        connection.close()


def test_intake_extract_runs_ingestion_and_offset_cited_code_linking(client):
    from reportlab.pdfgen import canvas

    buffer = io.BytesIO()
    pdf = canvas.Canvas(buffer, pagesize=(612, 792))
    pdf.setFont("Helvetica", 12)
    pdf.drawString(
        72,
        720,
        "Diagnosis: E11.9 type 2 diabetes. Procedure: CPT 99213 office visit.",
    )
    pdf.drawString(72, 700, "Medication: warfarin. Room rent is capped.")
    pdf.showPage()
    pdf.save()
    pdf_bytes = buffer.getvalue()

    response = client.post(
        "/intake/extract",
        files={"file": ("synthetic_policy.pdf", pdf_bytes, "application/pdf")},
    )
    assert response.status_code == 200, response.text
    body = response.json()
    assert body["chunks"]
    assert body["quality"]["ocr_chunk_count"] == 0
    assert body["quality_features"] == body["quality"]
    assert body["engine_used"]
    assert body["coding_profile"] == config.CODING_PROFILE
    assert body["code_candidates"]

    chunk_texts = {chunk["chunk_id"]: chunk["text"] for chunk in body["chunks"]}
    for candidate in body["code_candidates"]:
        assert candidate["source_chunk_id"] in chunk_texts
        start, end = candidate["char_span"]
        text = chunk_texts[candidate["source_chunk_id"]]
        assert 0 <= start < end <= len(text)
        assert text[start:end]

    assert any(
        candidate["system"] == "ICD10" and candidate["code"] == "E11.9"
        for candidate in body["icd10_candidates"]
    )
    assert any(
        candidate["system"] == "CPT" and candidate["code"] == "99213"
        for candidate in body["cpt_candidates"]
    )
    assert any(
        candidate["system"] == "RXNORM" and candidate["code"] == "11289"
        for candidate in body["rxnorm_candidates"]
    )
