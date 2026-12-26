"""Targeted unit tests for the 5 minimal audit patches."""

from __future__ import annotations

import json
import os
from pathlib import Path
from unittest.mock import patch

import pandas as pd
import pytest
from fastapi.testclient import TestClient

import mediclaim_ml.app as api_module
import mediclaim_ml.config as config
from mediclaim_ml.rules_and_ledger import (
    _canonical_entry_json,
    append_ledger_entry,
    verify_chain,
    verify_citations,
)
from mediclaim_ml.schemas import Citation, ClaimInput
from mediclaim_ml.train_risk_model import _align_category_dtypes, _prep_dtypes


def test_verify_citations_drops_empty_short_few_tokens_and_wrong_page():
    chunk_map = {
        "POL-P2-0001": "Inpatient hospitalization is covered after the 30-day initial waiting period.",
    }
    chunk_page_map = {"POL-P2-0001": 2}

    cases = [
        # Empty quote
        Citation(chunk_id="POL-P2-0001", page_no=2, quote=""),
        # Single char / < 12 chars
        Citation(chunk_id="POL-P2-0001", page_no=2, quote="a"),
        Citation(chunk_id="POL-P2-0001", page_no=2, quote="covered now"),
        # >= 12 chars but only 2 tokens
        Citation(chunk_id="POL-P2-0001", page_no=2, quote="hospitalization covered"),
        # Valid text but wrong page_no
        Citation(
            chunk_id="POL-P2-0001",
            page_no=9,
            quote="covered after the 30-day initial waiting period",
        ),
    ]
    valid, dropped = verify_citations(
        cases, chunk_map, chunk_page_map=chunk_page_map
    )
    assert valid == []
    assert dropped == len(cases)

    # Matching quote and matching page passes
    good = Citation(
        chunk_id="POL-P2-0001",
        page_no=2,
        quote="  Covered   after the 30-day   initial waiting period ",
    )
    valid_ok, dropped_ok = verify_citations(
        [good], chunk_map, chunk_page_map=chunk_page_map
    )
    assert len(valid_ok) == 1
    assert dropped_ok == 0

    # Backward compatibility when chunk_page_map is omitted
    valid_compat, dropped_compat = verify_citations([good], chunk_map)
    assert len(valid_compat) == 1
    assert dropped_compat == 0


def test_canonical_ledger_json_js_float_roundtrip_bools_and_nan():
    chain = []
    append_ledger_entry(
        chain,
        "EXTRACTION_QUALITY",
        {
            "ocr_missing_prov_ratio": 0.0,
            "neg_zero": -0.0,
            "ocr_chars_per_page": 1200.0,
            "frac": 0.25,
            "flag_true": True,
            "flag_false": False,
        },
    )
    assert verify_chain(chain) is True

    # Simulate JS JSON.parse/stringify turning 0.0 / -0.0 / 1200.0 into ints
    roundtripped = [entry.model_dump(mode="json") for entry in chain]
    roundtripped[0]["payload"]["ocr_missing_prov_ratio"] = 0
    roundtripped[0]["payload"]["neg_zero"] = 0
    roundtripped[0]["payload"]["ocr_chars_per_page"] = 1200
    assert verify_chain(roundtripped) is True

    # Booleans stay true/false (distinct from 1/0)
    canonical = _canonical_entry_json(
        "0" * 64, "STAGE", "2026-01-01T00:00:00Z", {"b": True, "f": False, "n": 0.0, "neg": -0.0}
    )
    assert '"b":true' in canonical
    assert '"f":false' in canonical
    assert '"n":0' in canonical
    assert '"neg":0' in canonical

    # 1-byte tamper breaks verification
    tampered = json.loads(json.dumps(roundtripped))
    tampered[0]["payload"]["flag_true"] = False
    assert verify_chain(tampered) is False

    # NaN / Infinity rejected
    with pytest.raises(ValueError):
        _canonical_entry_json("0" * 64, "STAGE", "2026-01-01T00:00:00Z", {"x": float("nan")})
    with pytest.raises(ValueError):
        _canonical_entry_json("0" * 64, "STAGE", "2026-01-01T00:00:00Z", {"x": float("inf")})


def test_config_artifact_dir_anchored_across_cwd(tmp_path: Path):
    expected = (Path(config.__file__).resolve().parent / "artifacts").resolve()
    old_cwd = os.getcwd()
    try:
        os.chdir(tmp_path)
        assert config.ARTIFACT_DIR.is_absolute()
        assert config.ARTIFACT_DIR.resolve() == expected
    finally:
        os.chdir(old_cwd)


def test_align_category_dtypes_excludes_val_only_categories():
    train_df = pd.DataFrame(
        {
            "payer_id": ["PAY-1", "PAY-2"],
            "claim_type": ["INPATIENT", "OUTPATIENT"],
            "icd10_chapter": ["J18", "E11"],
            "hospital_tier": ["TIER_1", "TIER_2"],
        }
    )
    val_df = pd.DataFrame(
        {
            "payer_id": ["PAY-1", "UNSEEN_PAYER"],
            "claim_type": ["INPATIENT", "UNSEEN_TYPE"],
            "icd10_chapter": ["J18", "Z99"],
            "hospital_tier": ["TIER_1", "TIER_99"],
        }
    )

    train_aligned, val_aligned = _align_category_dtypes(train_df, val_df)
    assert "UNSEEN_PAYER" not in list(train_aligned["payer_id"].cat.categories)
    assert "UNK" not in list(train_aligned["payer_id"].cat.categories)
    assert val_aligned["payer_id"].iloc[0] == "PAY-1"
    assert pd.isna(val_aligned["payer_id"].iloc[1])
    assert pd.isna(val_aligned["claim_type"].iloc[1])

    # CatBoost string path keeps "UNK" for missing values
    cb_df = _prep_dtypes(
        pd.DataFrame(
            {
                "payer_id": [None],
                "claim_type": ["INPATIENT"],
                "icd10_chapter": ["J18"],
                "hospital_tier": ["TIER_1"],
            }
        ),
        catboost=True,
    )
    assert cb_df["payer_id"].iloc[0] == "UNK"


def test_live_retrieval_features_computed_when_omitted():
    claim = ClaimInput(
        claim_id="CLM-RET-1",
        patient_id="P1",
        provider_id="PR1",
        payer_id="PAY-1",
        claim_type="INPATIENT",
        hospital_tier="TIER_1",
        icd10_code="J18.9",
        cpt_code="99223",
        medications=["amoxicillin"],
        requested_amount=25000.0,
        sum_insured_remaining=200000.0,
        room_rent_claimed=3000.0,
        room_rent_cap=4000.0,
        days_since_inception=180,
        policy_waiting_period_days=30,
    )
    with patch.dict(os.environ, {"MEDICLAIM_ENABLE_NEURAL_RETRIEVAL": "false"}):
        feats = api_module._compute_live_retrieval_features(
            claim,
            {"POL-P1-0001": "Inpatient J18.9 pneumonia hospitalization covered."},
            {"POL-P1-0001": 1},
        )
    assert feats is not None
    assert feats.policy_top_dense_score > 0.0
    assert feats.policy_top_sparse_score > 0.0

    # Empty chunk_map returns None safely without crashing
    assert api_module._compute_live_retrieval_features(claim, {}) is None


def test_cors_methods_and_headers_narrowed():
    app = api_module.create_app()
    with TestClient(app) as client:
        resp = client.options(
            "/health",
            headers={
                "Origin": "http://localhost:3000",
                "Access-Control-Request-Method": "POST",
                "Access-Control-Request-Headers": "Content-Type",
            },
        )
    assert resp.status_code == 200
    allowed_methods = {
        m.strip().upper()
        for m in resp.headers.get("access-control-allow-methods", "").split(",")
        if m.strip()
    }
    assert allowed_methods == {"GET", "POST", "OPTIONS"}
    allowed_headers = {
        h.strip().lower()
        for h in resp.headers.get("access-control-allow-headers", "").split(",")
        if h.strip()
    }
    assert {"content-type", "authorization", "accept"}.issubset(allowed_headers)
    assert "*" not in allowed_methods
    assert "*" not in allowed_headers
