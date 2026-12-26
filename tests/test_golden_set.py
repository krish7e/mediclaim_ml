"""Stage 10 structured golden test set (40 cases) for deterministic adjudication.

Each golden case asserts the exact deterministic rule verdict, the exact count
of dropped unverified/hallucinated quotes, and the exact HITL routing lane.
Chain-tamper cases additionally assert hash-chain verification failure.
"""

from __future__ import annotations

import copy
from collections import Counter
from typing import Any

import pytest

import mediclaim_ml.config as config
from mediclaim_ml.rules_and_ledger import (
    append_ledger_entry,
    route_hitl_lane,
    run_deterministic_rules,
    verify_chain,
    verify_citations,
)
from mediclaim_ml.schemas import Citation, ClaimInput


def _base_claim(**overrides: Any) -> dict[str, Any]:
    claim = {
        "claim_id": "CLM-GOLDEN",
        "patient_id": "PAT-GOLDEN-001",
        "provider_id": "PRV-001",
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


CHUNK_MAP: dict[str, str] = {
    "CH-ROOM": (
        "Room rent is capped at 1% of sum insured per day. "
        "Excess room rent is subject to proportionate deduction."
    ),
    "CH-WAIT": "Policy waiting period is 30 days from inception.",
    "CH-MRI": "Prior authorization is required for MRI.",
}

QUOTE_ROOM = Citation(
    chunk_id="CH-ROOM",
    page_no=1,
    quote="Room rent is capped at 1% of sum insured per day.",
)
QUOTE_ROOM_WHITESPACE = Citation(
    chunk_id="CH-ROOM",
    page_no=1,
    quote="  ROOM   RENT is capped\nat 1% of sum insured per day. ",
)
QUOTE_WAIT = Citation(
    chunk_id="CH-WAIT",
    page_no=2,
    quote="Policy waiting period is 30 days from inception.",
)
QUOTE_HALLUCINATED_ROOM = Citation(
    chunk_id="CH-ROOM",
    page_no=1,
    quote="Room rent is covered at 500% of sum insured per day.",
)
QUOTE_HALLUCINATED_WAIT = Citation(
    chunk_id="CH-WAIT",
    page_no=2,
    quote="Policy waiting period is 90 days from inception.",
)


def _case(
    case_id: str,
    category: str,
    *,
    claim_overrides: dict[str, Any] | None = None,
    proposed_quotes: list[Citation] | None = None,
    chunk_map: dict[str, str] | None = None,
    calibrated_risk: float = 0.05,
    expected_verdict: str,
    expected_dropped_quotes: int = 0,
    expected_hitl_lane: str,
    tamper: str | None = None,
) -> dict[str, Any]:
    return {
        "case_id": case_id,
        "category": category,
        "claim_overrides": claim_overrides or {},
        "proposed_quotes": list(proposed_quotes or []),
        "chunk_map": dict(CHUNK_MAP if chunk_map is None else chunk_map),
        "calibrated_risk": float(calibrated_risk),
        "expected_verdict": expected_verdict,
        "expected_dropped_quotes": int(expected_dropped_quotes),
        "expected_hitl_lane": expected_hitl_lane,
        "tamper": tamper,
    }


def _build_golden_cases() -> list[dict[str, Any]]:
    cases: list[dict[str, Any]] = []

    # 1-8: Clean fast-track approvals.
    for index, risk in enumerate(
        (0.01, 0.03, 0.05, 0.08, 0.10, 0.12, 0.14, 0.02), start=1
    ):
        cases.append(
            _case(
                f"GOLD-{index:02d}",
                "clean_fast_track",
                claim_overrides={"claim_type": "OUTPATIENT" if index % 2 else "DAY_CARE"},
                calibrated_risk=risk,
                expected_verdict="APPROVE",
                expected_dropped_quotes=0,
                expected_hitl_lane="GREEN_FAST_TRACK",
            )
        )

    # 9-12: Waiting-period boundary (day 29 denies, day 30 allows).
    cases.extend(
        [
            _case(
                "GOLD-09",
                "waiting_period_boundary",
                claim_overrides={
                    "days_since_inception": 29,
                    "policy_waiting_period_days": 30,
                },
                calibrated_risk=0.04,
                expected_verdict="DENY",
                expected_hitl_lane="RED_CLINICIAN_REVIEW",
            ),
            _case(
                "GOLD-10",
                "waiting_period_boundary",
                claim_overrides={
                    "days_since_inception": 29,
                    "policy_waiting_period_days": 30,
                },
                calibrated_risk=0.72,
                expected_verdict="DENY",
                expected_hitl_lane="RED_CLINICIAN_REVIEW",
            ),
            _case(
                "GOLD-11",
                "waiting_period_boundary",
                claim_overrides={
                    "days_since_inception": 30,
                    "policy_waiting_period_days": 30,
                },
                calibrated_risk=0.05,
                expected_verdict="APPROVE",
                expected_hitl_lane="GREEN_FAST_TRACK",
            ),
            _case(
                "GOLD-12",
                "waiting_period_boundary",
                claim_overrides={
                    "days_since_inception": 30,
                    "policy_waiting_period_days": 30,
                },
                calibrated_risk=0.02,
                expected_verdict="APPROVE",
                expected_hitl_lane="GREEN_FAST_TRACK",
            ),
        ]
    )

    # 13-18: Room-rent cap proportionate flags.
    cases.extend(
        [
            _case(
                "GOLD-13",
                "room_rent_cap",
                claim_overrides={"room_rent_claimed": 5_001.0, "room_rent_cap": 5_000.0},
                calibrated_risk=0.05,
                expected_verdict="REQUEST_INFO",
                expected_hitl_lane="AMBER_CODER_QUEUE",
            ),
            _case(
                "GOLD-14",
                "room_rent_cap",
                claim_overrides={"room_rent_claimed": 7_500.0, "room_rent_cap": 5_000.0},
                calibrated_risk=0.05,
                expected_verdict="REQUEST_INFO",
                expected_hitl_lane="AMBER_CODER_QUEUE",
            ),
            _case(
                "GOLD-15",
                "room_rent_cap",
                claim_overrides={"room_rent_claimed": 5_000.0, "room_rent_cap": 5_000.0},
                calibrated_risk=0.05,
                expected_verdict="APPROVE",
                expected_hitl_lane="GREEN_FAST_TRACK",
            ),
            _case(
                "GOLD-16",
                "room_rent_cap",
                claim_overrides={"room_rent_claimed": 4_999.0, "room_rent_cap": 5_000.0},
                calibrated_risk=0.05,
                expected_verdict="APPROVE",
                expected_hitl_lane="GREEN_FAST_TRACK",
            ),
            _case(
                "GOLD-17",
                "room_rent_cap",
                claim_overrides={"room_rent_claimed": 9_000.0, "room_rent_cap": 5_000.0},
                calibrated_risk=config.RED_MIN_RISK,
                expected_verdict="REQUEST_INFO",
                expected_hitl_lane="RED_CLINICIAN_REVIEW",
            ),
            _case(
                "GOLD-18",
                "room_rent_cap",
                claim_overrides={"room_rent_claimed": 9_000.0, "room_rent_cap": 5_000.0},
                calibrated_risk=config.GREEN_MAX_RISK,
                expected_verdict="REQUEST_INFO",
                expected_hitl_lane="AMBER_CODER_QUEUE",
            ),
        ]
    )

    # 19-23: Sum-insured overrun denials.
    cases.extend(
        [
            _case(
                "GOLD-19",
                "sum_insured_overrun",
                claim_overrides={
                    "requested_amount": 60_000.0,
                    "sum_insured_remaining": 50_000.0,
                },
                calibrated_risk=0.05,
                expected_verdict="DENY",
                expected_hitl_lane="RED_CLINICIAN_REVIEW",
            ),
            _case(
                "GOLD-20",
                "sum_insured_overrun",
                claim_overrides={
                    "requested_amount": 50_000.01,
                    "sum_insured_remaining": 50_000.0,
                },
                calibrated_risk=0.01,
                expected_verdict="DENY",
                expected_hitl_lane="RED_CLINICIAN_REVIEW",
            ),
            _case(
                "GOLD-21",
                "sum_insured_overrun",
                claim_overrides={
                    "requested_amount": 50_000.0,
                    "sum_insured_remaining": 50_000.0,
                },
                calibrated_risk=0.05,
                expected_verdict="APPROVE",
                expected_hitl_lane="GREEN_FAST_TRACK",
            ),
            _case(
                "GOLD-22",
                "sum_insured_overrun",
                claim_overrides={
                    "requested_amount": 75_000.0,
                    "sum_insured_remaining": 50_000.0,
                },
                calibrated_risk=0.01,
                expected_verdict="DENY",
                expected_hitl_lane="RED_CLINICIAN_REVIEW",
            ),
            _case(
                "GOLD-23",
                "sum_insured_overrun",
                claim_overrides={
                    "requested_amount": 90_000.0,
                    "sum_insured_remaining": 50_000.0,
                    "room_rent_claimed": 7_000.0,
                    "room_rent_cap": 5_000.0,
                },
                calibrated_risk=0.05,
                expected_verdict="DENY",
                expected_hitl_lane="RED_CLINICIAN_REVIEW",
            ),
        ]
    )

    # 24-27: Missing policy inception date / inferred null range fields.
    cases.extend(
        [
            _case(
                "GOLD-24",
                "missing_policy_inception",
                claim_overrides={
                    "days_since_inception": None,
                    "inferred_null_range_fields": 1,
                },
                calibrated_risk=0.05,
                expected_verdict="REQUEST_INFO",
                expected_hitl_lane="AMBER_CODER_QUEUE",
            ),
            _case(
                "GOLD-25",
                "missing_policy_inception",
                claim_overrides={
                    "days_since_inception": None,
                    "inferred_null_range_fields": 3,
                },
                calibrated_risk=0.05,
                expected_verdict="REQUEST_INFO",
                expected_hitl_lane="AMBER_CODER_QUEUE",
            ),
            _case(
                "GOLD-26",
                "missing_policy_inception",
                claim_overrides={
                    "days_since_inception": None,
                    "inferred_null_range_fields": 1,
                },
                calibrated_risk=config.RED_MIN_RISK,
                expected_verdict="REQUEST_INFO",
                expected_hitl_lane="RED_CLINICIAN_REVIEW",
            ),
            _case(
                "GOLD-27",
                "missing_policy_inception",
                claim_overrides={
                    "days_since_inception": 120,
                    "inferred_null_range_fields": 2,
                },
                calibrated_risk=0.05,
                expected_verdict="APPROVE",
                expected_hitl_lane="AMBER_CODER_QUEUE",
            ),
        ]
    )

    # 28-31: Severe drug-interaction escalations.
    cases.extend(
        [
            _case(
                "GOLD-28",
                "severe_drug_interaction",
                claim_overrides={"drug_severe_flag_count": 1},
                calibrated_risk=0.05,
                expected_verdict="REQUEST_INFO",
                expected_hitl_lane="RED_CLINICIAN_REVIEW",
            ),
            _case(
                "GOLD-29",
                "severe_drug_interaction",
                claim_overrides={"drug_severe_flag_count": 2},
                calibrated_risk=0.02,
                expected_verdict="REQUEST_INFO",
                expected_hitl_lane="RED_CLINICIAN_REVIEW",
            ),
            _case(
                "GOLD-30",
                "severe_drug_interaction",
                claim_overrides={"drug_severe_flag_count": 3},
                calibrated_risk=0.70,
                expected_verdict="REQUEST_INFO",
                expected_hitl_lane="RED_CLINICIAN_REVIEW",
            ),
            _case(
                "GOLD-31",
                "severe_drug_interaction",
                claim_overrides={
                    "drug_severe_flag_count": 1,
                    "room_rent_claimed": 6_500.0,
                    "room_rent_cap": 5_000.0,
                },
                calibrated_risk=0.05,
                expected_verdict="REQUEST_INFO",
                expected_hitl_lane="RED_CLINICIAN_REVIEW",
            ),
        ]
    )

    # 32-36: Deliberately hallucinated/altered policy quotes.
    cases.extend(
        [
            _case(
                "GOLD-32",
                "hallucinated_quotes",
                proposed_quotes=[QUOTE_ROOM, QUOTE_HALLUCINATED_ROOM],
                calibrated_risk=0.05,
                expected_verdict="APPROVE",
                expected_dropped_quotes=1,
                expected_hitl_lane="RED_CLINICIAN_REVIEW",
            ),
            _case(
                "GOLD-33",
                "hallucinated_quotes",
                proposed_quotes=[
                    Citation(
                        chunk_id="CH-404",
                        page_no=1,
                        quote=QUOTE_ROOM.quote,
                    ),
                    QUOTE_ROOM_WHITESPACE,
                ],
                calibrated_risk=0.05,
                expected_verdict="APPROVE",
                expected_dropped_quotes=1,
                expected_hitl_lane="RED_CLINICIAN_REVIEW",
            ),
            _case(
                "GOLD-34",
                "hallucinated_quotes",
                proposed_quotes=[
                    QUOTE_HALLUCINATED_ROOM,
                    QUOTE_HALLUCINATED_WAIT,
                ],
                calibrated_risk=0.05,
                expected_verdict="APPROVE",
                expected_dropped_quotes=2,
                expected_hitl_lane="RED_CLINICIAN_REVIEW",
            ),
            _case(
                "GOLD-35",
                "hallucinated_quotes",
                proposed_quotes=[
                    QUOTE_ROOM,
                    QUOTE_WAIT,
                    QUOTE_HALLUCINATED_ROOM,
                ],
                calibrated_risk=0.05,
                expected_verdict="APPROVE",
                expected_dropped_quotes=1,
                expected_hitl_lane="RED_CLINICIAN_REVIEW",
            ),
            _case(
                "GOLD-36",
                "hallucinated_quotes",
                claim_overrides={
                    "room_rent_claimed": 9_000.0,
                    "room_rent_cap": 5_000.0,
                },
                proposed_quotes=[QUOTE_ROOM, QUOTE_HALLUCINATED_ROOM],
                calibrated_risk=0.05,
                expected_verdict="REQUEST_INFO",
                expected_dropped_quotes=1,
                expected_hitl_lane="RED_CLINICIAN_REVIEW",
            ),
        ]
    )

    # 37-40: Chain-tamper detection cases.
    cases.extend(
        [
            _case(
                "GOLD-37",
                "chain_tamper",
                calibrated_risk=0.05,
                expected_verdict="APPROVE",
                expected_dropped_quotes=0,
                expected_hitl_lane="GREEN_FAST_TRACK",
                tamper="payload",
            ),
            _case(
                "GOLD-38",
                "chain_tamper",
                calibrated_risk=0.05,
                expected_verdict="APPROVE",
                expected_dropped_quotes=0,
                expected_hitl_lane="GREEN_FAST_TRACK",
                tamper="delete_middle",
            ),
            _case(
                "GOLD-39",
                "chain_tamper",
                proposed_quotes=[QUOTE_ROOM, QUOTE_HALLUCINATED_ROOM],
                calibrated_risk=0.05,
                expected_verdict="APPROVE",
                expected_dropped_quotes=1,
                expected_hitl_lane="RED_CLINICIAN_REVIEW",
                tamper="entry_hash",
            ),
            _case(
                "GOLD-40",
                "chain_tamper",
                claim_overrides={
                    "room_rent_claimed": 6_000.0,
                    "room_rent_cap": 5_000.0,
                },
                calibrated_risk=0.05,
                expected_verdict="REQUEST_INFO",
                expected_dropped_quotes=0,
                expected_hitl_lane="AMBER_CODER_QUEUE",
                tamper="prev_hash",
            ),
        ]
    )

    return cases


GOLDEN_CASES: list[dict[str, Any]] = _build_golden_cases()


def _claim_from_case(case: dict[str, Any]) -> ClaimInput:
    data = _base_claim(**case["claim_overrides"])
    data["claim_id"] = case["case_id"]
    return ClaimInput.model_validate(data)


def _build_golden_chain() -> list:
    chain: list = []
    append_ledger_entry(
        chain,
        "CLAIM_RECEIVED",
        {"claim_id": "CLM-GOLDEN", "requested_amount": 10000.0},
    )
    append_ledger_entry(
        chain,
        "DETERMINISTIC_RULES",
        {"verdict": "APPROVE", "reasons": ["all checks passed"]},
    )
    append_ledger_entry(
        chain,
        "FHIR_DRAFT",
        {"resourceType": "ClaimResponse", "draft": True},
    )
    return chain


def test_golden_set_has_exactly_40_cases_and_expected_coverage():
    assert len(GOLDEN_CASES) == 40
    case_ids = [case["case_id"] for case in GOLDEN_CASES]
    assert len(set(case_ids)) == 40
    assert case_ids == sorted(case_ids)
    category_counts = Counter(case["category"] for case in GOLDEN_CASES)
    assert category_counts == {
        "clean_fast_track": 8,
        "waiting_period_boundary": 4,
        "room_rent_cap": 6,
        "sum_insured_overrun": 5,
        "missing_policy_inception": 4,
        "severe_drug_interaction": 4,
        "hallucinated_quotes": 5,
        "chain_tamper": 4,
    }


@pytest.mark.parametrize(
    "case", GOLDEN_CASES, ids=[case["case_id"] for case in GOLDEN_CASES]
)
def test_golden_case_exact_verdict_dropped_quotes_and_lane(case):
    claim = _claim_from_case(case)
    verdict, reasons = run_deterministic_rules(claim)
    verified_citations, dropped_quotes = verify_citations(
        case["proposed_quotes"], case["chunk_map"]
    )
    lane = route_hitl_lane(
        verdict=verdict,
        calibrated_risk=case["calibrated_risk"],
        dropped_quotes=dropped_quotes,
        drug_flags=claim.drug_severe_flag_count,
        inferred_nulls=claim.inferred_null_range_fields,
    )

    assert verdict == case["expected_verdict"], (
        f"{case['case_id']} verdict {verdict} != {case['expected_verdict']}; "
        f"reasons={reasons}"
    )
    assert dropped_quotes == case["expected_dropped_quotes"]
    assert lane == case["expected_hitl_lane"]
    assert len(verified_citations) + dropped_quotes == len(case["proposed_quotes"])
    assert reasons, "Every deterministic verdict must include at least one reason."
    if case["expected_dropped_quotes"] > 0:
        assert dropped_quotes > 0
        assert lane == "RED_CLINICIAN_REVIEW"
    if case["expected_verdict"] == "DENY":
        assert lane == "RED_CLINICIAN_REVIEW"

    chain = _build_golden_chain()
    tamper = case["tamper"]
    original_chain = copy.deepcopy(chain)
    if tamper == "payload":
        chain[1].payload["verdict"] = "TAMPERED"
    elif tamper == "delete_middle":
        del chain[1]
    elif tamper == "entry_hash":
        chain[1].entry_hash = "f" * 64
    elif tamper == "prev_hash":
        chain[0].prev_hash = "f" * 64
    elif tamper is not None:  # pragma: no cover - defensive guard
        raise AssertionError(f"Unknown tamper mode {tamper!r}")

    assert verify_chain(original_chain) is True
    assert verify_chain(chain) is (tamper is None)
