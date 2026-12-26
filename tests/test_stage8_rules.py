"""Stage 8 verification tests for deterministic rules, ledger, and FHIR draft."""

from __future__ import annotations

import copy
import hashlib
import json
import math

import pytest

import mediclaim_ml.config as config
from mediclaim_ml.rules_and_ledger import (
    GENESIS_PREV_HASH,
    RULESET_VERSION,
    append_ledger_entry,
    build_fhir_claim_response_draft,
    compute_entry_hash,
    route_hitl_lane,
    run_deterministic_rules,
    verify_chain,
    verify_citations,
)
from mediclaim_ml.schemas import Citation, ClaimInput


def _claim_kwargs(**overrides):
    data = {
        "claim_id": "CLM-STAGE8-001",
        "patient_id": "PAT-001",
        "provider_id": "PRV-001",
        "payer_id": "PAY-001",
        "claim_type": "OUTPATIENT",
        "hospital_tier": "TIER_1",
        "icd10_code": "J06.9",
        "requested_amount": 10_000.0,
        "sum_insured_remaining": 50_000.0,
        "room_rent_claimed": 4_000.0,
        "room_rent_cap": 5_000.0,
        "days_since_inception": 120,
        "policy_waiting_period_days": 30,
        "prior_preauth_count_episode": 0,
        "drug_severe_flag_count": 0,
        "inferred_null_range_fields": 0,
    }
    data.update(overrides)
    return data


def _claim(**overrides) -> ClaimInput:
    return ClaimInput(**_claim_kwargs(**overrides))


def test_deterministic_rules_individual_verdicts_and_versioning():
    verdict, reasons = run_deterministic_rules(
        _claim(days_since_inception=10, policy_waiting_period_days=30)
    )
    assert verdict == "DENY"
    assert any("waiting period" in reason.lower() for reason in reasons)
    assert any("days_since_inception" in reason for reason in reasons)
    assert all(RULESET_VERSION in reason for reason in reasons)

    verdict, reasons = run_deterministic_rules(
        _claim(requested_amount=60_000.0, sum_insured_remaining=50_000.0)
    )
    assert verdict == "DENY"
    assert any("sum insured" in reason.lower() for reason in reasons)
    assert any("requested_amount" in reason for reason in reasons)

    verdict, reasons = run_deterministic_rules(_claim(days_since_inception=None))
    assert verdict == "REQUEST_INFO"
    assert any("missing days_since_inception" in reason.lower() for reason in reasons)

    verdict, reasons = run_deterministic_rules(
        _claim(room_rent_claimed=7_000.0, room_rent_cap=5_000.0)
    )
    assert verdict == "REQUEST_INFO"
    assert any("room rent" in reason.lower() for reason in reasons)
    assert any("proportionate deduction" in reason.lower() for reason in reasons)

    verdict, reasons = run_deterministic_rules(
        _claim(drug_severe_flag_count=2)
    )
    assert verdict == "REQUEST_INFO"
    assert any("clinician sign-off" in reason.lower() for reason in reasons)
    assert any("drug_severe_flag_count=2" in reason for reason in reasons)

    # Boundary equality does not trigger greater-than / less-than checks.
    verdict, reasons = run_deterministic_rules(
        _claim(
            days_since_inception=30,
            policy_waiting_period_days=30,
            requested_amount=50_000.0,
            sum_insured_remaining=50_000.0,
            room_rent_claimed=5_000.0,
            room_rent_cap=5_000.0,
        )
    )
    assert verdict == "APPROVE"
    assert len(reasons) == 1
    assert "all deterministic" in reasons[0].lower()


def test_deterministic_rules_returns_all_triggered_findings_and_deny_precedence():
    verdict, reasons = run_deterministic_rules(
        _claim(
            days_since_inception=None,
            requested_amount=75_000.0,
            sum_insured_remaining=50_000.0,
            room_rent_claimed=8_000.0,
            room_rent_cap=5_000.0,
            drug_severe_flag_count=1,
        )
    )
    assert verdict == "DENY"
    assert len(reasons) == 4
    joined = " | ".join(reasons).lower()
    assert "missing days_since_inception" in joined
    assert "sum insured" in joined
    assert "room rent" in joined
    assert "clinician sign-off" in joined


def test_verify_citations_normalizes_and_drops_hallucinations():
    chunk_map = {
        "CH-1": "Room rent is capped at 1% of sum insured.\nPrior authorization is required for MRI.",
        "CH-2": "Policy waiting period is 30 days from inception.",
    }
    proposed = [
        Citation(
            chunk_id="CH-1",
            page_no=1,
            quote="  ROOM   RENT is capped\nat 1% of sum insured. ",
        ),
        Citation(
            chunk_id="CH-1",
            page_no=1,
            quote="Room rent is capped at 5% of sum insured.",
        ),
        Citation(
            chunk_id="CH-404",
            page_no=2,
            quote="Prior authorization is required for MRI.",
        ),
        Citation(
            chunk_id="CH-1",
            page_no=1,
            quote="prior   authorization is REQUIRED for MRI.",
        ),
        Citation(chunk_id="CH-2", page_no=3, quote="   "),
    ]
    valid, dropped = verify_citations(proposed, chunk_map)
    assert dropped == 3
    assert [citation.quote for citation in valid] == [
        proposed[0].quote,
        proposed[3].quote,
    ]
    assert all(isinstance(citation, Citation) for citation in valid)

    # A dropped hallucinated quote forces RED even for an otherwise clean claim.
    verdict, reasons = run_deterministic_rules(_claim())
    assert verdict == "APPROVE"
    lane = route_hitl_lane(
        verdict=verdict,
        calibrated_risk=0.01,
        dropped_quotes=dropped,
        drug_flags=0,
        inferred_nulls=0,
    )
    assert lane == "RED_CLINICIAN_REVIEW"
    assert reasons


def test_route_hitl_lane_red_amber_green_precedence_and_thresholds():
    assert (
        route_hitl_lane("DENY", 0.0, 0, 0, 0)
        == "RED_CLINICIAN_REVIEW"
    )
    assert (
        route_hitl_lane("APPROVE", 0.0, 0, 1, 0)
        == "RED_CLINICIAN_REVIEW"
    )
    assert (
        route_hitl_lane("APPROVE", 0.0, 1, 0, 0)
        == "RED_CLINICIAN_REVIEW"
    )
    assert (
        route_hitl_lane("APPROVE", config.RED_MIN_RISK, 0, 0, 0)
        == "RED_CLINICIAN_REVIEW"
    )

    assert (
        route_hitl_lane("REQUEST_INFO", 0.0, 0, 0, 0)
        == "AMBER_CODER_QUEUE"
    )
    assert (
        route_hitl_lane("APPROVE", 0.0, 0, 0, 2)
        == "AMBER_CODER_QUEUE"
    )
    assert (
        route_hitl_lane("APPROVE", config.GREEN_MAX_RISK, 0, 0, 0)
        == "AMBER_CODER_QUEUE"
    )
    assert (
        route_hitl_lane("APPROVE", 0.0, 0, 0, 0)
        == "GREEN_FAST_TRACK"
    )
    # RED takes precedence over AMBER when both apply.
    assert (
        route_hitl_lane("REQUEST_INFO", config.RED_MIN_RISK, 0, 0, 3)
        == "RED_CLINICIAN_REVIEW"
    )
    with pytest.raises(ValueError):
        route_hitl_lane("UNKNOWN", 0.0, 0, 0, 0)


def test_ledger_hash_chain_tamper_signature_and_deletion_detection():
    chain = []
    first = append_ledger_entry(
        chain,
        "INGEST",
        {"claim_id": "CLM-1", "note": "alpha"},
        ts="2026-12-23T17:30:00+05:30",
    )
    second = append_ledger_entry(
        chain, "RULES", {"verdict": "APPROVE", "reason": "clean"}
    )
    third = append_ledger_entry(
        chain, "FHIR_DRAFT", {"outcome": "complete"}
    )

    assert first.prev_hash == GENESIS_PREV_HASH == "0" * 64
    assert first.ts == "2026-12-23T12:00:00Z"
    assert second.prev_hash == first.entry_hash
    assert third.prev_hash == second.entry_hash
    assert len(first.entry_hash) == 64
    assert all(character in "0123456789abcdef" for character in first.entry_hash)

    canonical = json.dumps(
        {
            "prev_hash": first.prev_hash,
            "stage": first.stage,
            "ts": first.ts,
            "payload": first.payload,
        },
        sort_keys=True,
        separators=(",", ":"),
    )
    assert first.entry_hash == hashlib.sha256(canonical.encode("utf-8")).hexdigest()
    assert first.entry_hash == compute_entry_hash(
        first.prev_hash, first.stage, first.ts, first.payload
    )
    assert verify_chain(chain) is True
    assert verify_chain([]) is True

    # Modifying one byte of a payload string invalidates the chain.
    tampered = copy.deepcopy(chain)
    tampered[1].payload["verdict"] = "APPROVD"
    assert verify_chain(tampered) is False

    # Changing one numeric payload byte also invalidates the chain.
    numeric_tampered = copy.deepcopy(chain)
    numeric_tampered[2].payload["outcome"] = "partial"
    assert verify_chain(numeric_tampered) is False

    # Deleting a middle entry breaks prev_hash linkage.
    deleted_middle = copy.deepcopy(chain)
    del deleted_middle[1]
    assert verify_chain(deleted_middle) is False

    # Modifying the genesis prev_hash breaks genesis verification.
    wrong_genesis = copy.deepcopy(chain)
    wrong_genesis[0].prev_hash = "f" * 64
    assert verify_chain(wrong_genesis) is False

    # Optional signer hook receives the digest and can attach a signature.
    signed_chain = []
    signed_calls = []

    def signer(digest: str) -> str:
        signed_calls.append(digest)
        return f"ed25519-placeholder:{digest[:8]}"

    signed_entry = append_ledger_entry(
        signed_chain,
        "SIGNED_STAGE",
        {"ok": True},
        signer_fn=signer,
    )
    assert signed_calls == [signed_entry.entry_hash]
    assert getattr(signed_entry, "signature", None) == (
        f"ed25519-placeholder:{signed_entry.entry_hash[:8]}"
    )
    assert verify_chain(signed_chain) is True


def test_build_fhir_claim_response_draft_skeleton_and_extensions():
    claim = _claim()
    citations = [
        Citation(chunk_id="CH-1", page_no=1, quote="Room rent is capped."),
        Citation(chunk_id="CH-2", page_no=2, quote="Wait period is 30 days."),
    ]
    draft = build_fhir_claim_response_draft(
        claim,
        "APPROVE",
        ["All deterministic checks passed."],
        citations,
    )
    assert draft["resourceType"] == "ClaimResponse"
    assert draft["status"] == "active"
    assert draft["outcome"] == "complete"
    assert draft["request"]["reference"] == f"Claim/{claim.claim_id}"
    assert "all deterministic checks passed" in draft["disposition"].lower()
    assert "NHCX" in draft["disposition"]
    assert "NRCeS" in draft["disposition"]
    assert "draft" in draft["disposition"].lower()
    assert "pending nhcx/nrces ig profile validation" in draft["disposition"].lower()

    extensions = draft["extension"]
    assert isinstance(extensions, list) and extensions
    serialized_extensions = json.dumps(extensions)
    assert "CH-1" in serialized_extensions and "CH-2" in serialized_extensions
    citation_ext = next(
        ext for ext in extensions if "verified-citation-chunk-ids" in ext["url"]
    )
    assert citation_ext["valueString"] == "CH-1,CH-2"
    assert [ext["valueString"] for ext in citation_ext["extension"]] == [
        "CH-1",
        "CH-2",
    ]
    draft_ext = next(
        ext for ext in extensions if "draft-validation-status" in ext["url"]
    )
    assert "NHCX_NRCES" in draft_ext["valueString"]

    assert json.loads(json.dumps(draft))["resourceType"] == "ClaimResponse"

    partial = build_fhir_claim_response_draft(
        claim, "REQUEST_INFO", ["Need policy inception date"], citations[:1]
    )
    assert partial["outcome"] == "partial"
    denied = build_fhir_claim_response_draft(
        claim, "DENY", ["Waiting period applies"], []
    )
    assert denied["outcome"] == "error"
    assert denied["extension"][0]["valueString"] == ""
    assert math.isfinite(denied["item"][0]["adjudication"][0]["amount"]["value"])
