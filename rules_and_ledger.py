"""Stage 8 deterministic rules, HITL routing, audit ledger, and FHIR draft.

The deterministic layer is deliberately versioned and side-effect free except
for ledger append helpers.  All final decisions remain pending explicit human
approval; the FHIR ClaimResponse produced here is only a draft skeleton.
"""

from __future__ import annotations

import copy
import hashlib
import hmac
import html
import json
import math
from collections.abc import Callable, Mapping, Sequence
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Literal

from mediclaim_ml import config
from mediclaim_ml.schemas import Citation, ClaimInput, LedgerEntry

Verdict = Literal["APPROVE", "DENY", "REQUEST_INFO"]
HitlLane = Literal[
    "GREEN_FAST_TRACK", "AMBER_CODER_QUEUE", "RED_CLINICIAN_REVIEW"
]

RULESET_VERSION = "v1"
DETERMINISTIC_RULES_VERSION = RULESET_VERSION
RULES_VERSION = RULESET_VERSION
_RULE_PREFIX = f"[rules-{RULESET_VERSION}] "

GENESIS_PREV_HASH = "0" * 64
GENESIS_HASH = GENESIS_PREV_HASH

FHIR_DRAFT_NOTE = (
    "DRAFT pending NHCX/NRCeS IG profile validation; "
    "final decisions remain PENDING_HUMAN_APPROVAL."
)
FHIR_VERIFIED_CITATIONS_EXTENSION_URL = (
    "https://mediclaim.local/fhir/StructureDefinition/"
    "verified-citation-chunk-ids"
)
FHIR_DRAFT_STATUS_EXTENSION_URL = (
    "https://mediclaim.local/fhir/StructureDefinition/"
    "draft-validation-status"
)


# ---------------------------------------------------------------------------
# Citation verification
# ---------------------------------------------------------------------------
MIN_QUOTE_CHARS = 12
MIN_QUOTE_TOKENS = 3
_JS_MAX_SAFE_INT = (2**53) - 1


def _normalize_quote_text(text: str) -> str:
    """Case-fold and collapse all whitespace for literal quote matching."""

    return " ".join(str(text).lower().split())


def verify_citations(
    proposed_quotes: Sequence[Citation],
    chunk_map: Mapping[str, str],
    chunk_page_map: Mapping[str, int] | None = None,
) -> tuple[list[Citation], int]:
    """Keep only citations whose normalized quote is literally in its chunk.

    Enforces minimum length (>= 12 chars and >= 3 tokens) and, when
    ``chunk_page_map`` supplies a page number for ``chunk_id``, requires
    ``citation.page_no`` to match that chunk's provenance page.
    """

    valid: list[Citation] = []
    dropped = 0
    for citation in proposed_quotes or []:
        quote_norm = _normalize_quote_text(citation.quote)
        chunk_id = citation.chunk_id
        if (
            not quote_norm
            or len(quote_norm) < MIN_QUOTE_CHARS
            or len(quote_norm.split()) < MIN_QUOTE_TOKENS
            or chunk_id not in chunk_map
        ):
            dropped += 1
            continue
        if chunk_page_map is not None and chunk_id in chunk_page_map:
            expected_page = chunk_page_map[chunk_id]
            if expected_page is not None and citation.page_no != expected_page:
                dropped += 1
                continue
        chunk_text = chunk_map.get(chunk_id)
        if not isinstance(chunk_text, str):
            dropped += 1
            continue
        if quote_norm in _normalize_quote_text(chunk_text):
            valid.append(citation)
        else:
            dropped += 1
    return valid, dropped


# ---------------------------------------------------------------------------
# Deterministic numeric/policy rules
# ---------------------------------------------------------------------------
def run_deterministic_rules(
    claim: ClaimInput,
) -> tuple[Verdict, list[str]]:
    """Evaluate all versioned deterministic checks and return every finding.

    Severity is aggregated as DENY > REQUEST_INFO > APPROVE while the reasons
    list preserves every triggered clause so reviewers see all issues at once.
    """

    deny_findings: list[str] = []
    info_findings: list[str] = []

    if claim.days_since_inception is None:
        info_findings.append(
            f"{_RULE_PREFIX}Missing days_since_inception: policy inception date "
            "is required to evaluate the waiting period."
        )
    elif claim.days_since_inception < claim.policy_waiting_period_days:
        deny_findings.append(
            f"{_RULE_PREFIX}Claim falls within the policy waiting period: "
            f"days_since_inception={claim.days_since_inception} < "
            f"policy_waiting_period_days={claim.policy_waiting_period_days}."
        )

    if claim.requested_amount > claim.sum_insured_remaining:
        deny_findings.append(
            f"{_RULE_PREFIX}Requested amount exceeds remaining sum insured: "
            f"requested_amount={claim.requested_amount:.2f} > "
            f"sum_insured_remaining={claim.sum_insured_remaining:.2f}."
        )

    if claim.room_rent_claimed > claim.room_rent_cap:
        info_findings.append(
            f"{_RULE_PREFIX}Room rent claimed exceeds room rent cap: "
            f"room_rent_claimed={claim.room_rent_claimed:.2f} > "
            f"room_rent_cap={claim.room_rent_cap:.2f}; proportionate deduction "
            "review required."
        )

    if claim.drug_severe_flag_count > 0:
        info_findings.append(
            f"{_RULE_PREFIX}Severe drug flag present: "
            f"drug_severe_flag_count={claim.drug_severe_flag_count} > 0; "
            "clinician sign-off required."
        )

    reasons = deny_findings + info_findings
    if deny_findings:
        return "DENY", reasons
    if info_findings:
        return "REQUEST_INFO", reasons
    return "APPROVE", [
        f"{_RULE_PREFIX}All deterministic numeric and policy checks passed; "
        "eligible for human confirmation."
    ]


# ---------------------------------------------------------------------------
# HITL routing
# ---------------------------------------------------------------------------
def _positive_count(value: Any) -> bool:
    """Interpret a numeric count or collection as a positive presence flag."""

    if value is None:
        return False
    if isinstance(value, bool):
        return value
    if isinstance(value, (int, float)):
        try:
            return math.isfinite(float(value)) and float(value) > 0.0
        except (TypeError, ValueError):
            return False
    if isinstance(value, (Mapping, Sequence, set, frozenset)):
        return len(value) > 0
    try:
        numeric = float(value)
    except (TypeError, ValueError):
        return bool(value)
    return math.isfinite(numeric) and numeric > 0.0


def route_hitl_lane(
    verdict: str,
    calibrated_risk: float,
    dropped_quotes: int | Sequence[Any] | None,
    drug_flags: int | Sequence[Any] | None,
    inferred_nulls: int | Sequence[Any] | None,
) -> HitlLane:
    """Route a claim to RED, AMBER, or GREEN for human review."""

    normalized_verdict = str(verdict).strip().upper()
    if normalized_verdict not in {"APPROVE", "DENY", "REQUEST_INFO"}:
        raise ValueError(f"Unsupported verdict {verdict!r}.")
    try:
        risk = float(calibrated_risk)
    except (TypeError, ValueError) as exc:
        raise ValueError("calibrated_risk must be numeric.") from exc
    if not math.isfinite(risk):
        raise ValueError("calibrated_risk must be finite.")

    if (
        normalized_verdict == "DENY"
        or _positive_count(drug_flags)
        or _positive_count(dropped_quotes)
        or risk >= float(config.RED_MIN_RISK)
    ):
        return "RED_CLINICIAN_REVIEW"

    if (
        normalized_verdict == "REQUEST_INFO"
        or _positive_count(inferred_nulls)
        or risk >= float(config.GREEN_MAX_RISK)
    ):
        return "AMBER_CODER_QUEUE"

    return "GREEN_FAST_TRACK"


# ---------------------------------------------------------------------------
# Hash-chained audit ledger
# ---------------------------------------------------------------------------
def _normalize_utc_timestamp(value: str | datetime | None) -> str:
    if value is None:
        parsed = datetime.now(timezone.utc)
    elif isinstance(value, datetime):
        parsed = value
    elif isinstance(value, str):
        raw = value.strip()
        if raw.endswith(("Z", "z")):
            raw = f"{raw[:-1]}+00:00"
        try:
            parsed = datetime.fromisoformat(raw)
        except ValueError as exc:
            raise ValueError("ts must be a valid ISO-8601 timestamp.") from exc
    else:
        raise ValueError("ts must be an ISO-8601 string or datetime.")
    if parsed.tzinfo is None or parsed.utcoffset() is None:
        raise ValueError("ts must be timezone-aware.")
    return parsed.astimezone(timezone.utc).isoformat().replace("+00:00", "Z")


def _ledger_json_default(value: Any) -> Any:
    if isinstance(value, datetime):
        return _normalize_utc_timestamp(value)
    if isinstance(value, Path):
        return str(value)
    if hasattr(value, "model_dump"):
        try:
            return value.model_dump(mode="json")
        except Exception:
            pass
    if hasattr(value, "item"):
        try:
            return value.item()
        except Exception:
            pass
    return str(value)


def _canonicalize_json_value(value: Any) -> Any:
    """Normalize JSON values so Python and JS round-trips hash identically.

    Checks ``bool`` before ``(int, float)`` so booleans stay ``true``/``false``.
    Converts finite integral floats within JS safe-int bounds (including
    ``-0.0`` -> ``0``) to ``int``. Raises ``ValueError`` on ``NaN``/``Infinity``.
    """

    if isinstance(value, bool):
        return value
    if isinstance(value, float):
        if not math.isfinite(value):
            raise ValueError("Non-finite float is not allowed in canonical ledger JSON.")
        if value.is_integer() and abs(value) <= _JS_MAX_SAFE_INT:
            return int(value)
        return value
    if isinstance(value, int):
        return value
    if isinstance(value, Mapping):
        return {
            str(key): _canonicalize_json_value(item)
            for key, item in value.items()
        }
    if isinstance(value, (list, tuple)):
        return [_canonicalize_json_value(item) for item in value]
    if hasattr(value, "item") and not isinstance(value, (str, bytes)):
        try:
            unwrapped = value.item()
        except Exception:
            unwrapped = value
        if unwrapped is not value:
            return _canonicalize_json_value(unwrapped)
    return value


def _canonical_entry_json(
    prev_hash: str,
    stage: str,
    ts: str,
    payload: Mapping[str, Any],
) -> str:
    canonical_payload = _canonicalize_json_value(payload)
    return json.dumps(
        {
            "prev_hash": prev_hash,
            "stage": stage,
            "ts": ts,
            "payload": canonical_payload,
        },
        sort_keys=True,
        separators=(",", ":"),
        ensure_ascii=False,
        allow_nan=False,
        default=_ledger_json_default,
    )


def compute_entry_hash(
    prev_hash: str,
    stage: str,
    ts: str,
    payload: Mapping[str, Any],
) -> str:
    """SHA-256 hex digest of canonical ledger-entry JSON."""

    canonical = _canonical_entry_json(prev_hash, stage, ts, payload)
    return hashlib.sha256(canonical.encode("utf-8")).hexdigest()


_compute_entry_hash = compute_entry_hash


def append_ledger_entry(
    chain: list[LedgerEntry] | str | None = None,
    stage: str | Mapping[str, Any] | None = None,
    payload: Mapping[str, Any] | list[LedgerEntry] | None = None,
    signer_fn: Callable[[str], str] | None = None,
    *,
    ts: str | datetime | None = None,
    ledger: list[LedgerEntry] | None = None,
) -> LedgerEntry:
    """Append a canonical SHA-256 hash-chained entry to ``chain``.

    ``prev_hash`` is the previous entry's digest, or 64 zero characters for the
    genesis entry.  Plain SHA-256 is tamper-evident within this ledger, but it
    is NOT a digital signature: an attacker with privileged database rewrite
    access could recompute the whole hash chain.  ``signer_fn`` is an optional
    future hook for asymmetric signing (Ed25519/KMS); when supplied it is called
    with the computed 64-character SHA-256 digest and must return a string.  The
    returned signature is attached to the entry as a runtime-only ``signature``
    attribute without altering the canonical hashed fields or the schema.
    """

    actual_chain: Any
    if isinstance(chain, str):
        # Compatibility: append_ledger_entry(stage="STAGE", payload={...})
        stage_name = chain
        if isinstance(stage, Mapping):
            payload_data: Any = stage
        elif isinstance(payload, Mapping):
            payload_data = payload
        else:
            payload_data = {}
        if isinstance(payload, list):
            actual_chain = payload
        elif ledger is not None:
            actual_chain = ledger
        else:
            actual_chain = []
    else:
        actual_chain = chain if chain is not None else ledger
        if actual_chain is None:
            actual_chain = []
        if stage is None or isinstance(stage, Mapping):
            raise ValueError("stage must be a non-empty string.")
        stage_name = str(stage)
        if payload is None:
            payload_data = {}
        elif isinstance(payload, Mapping):
            payload_data = payload
        else:
            raise TypeError("payload must be a mapping.")

    if not isinstance(stage_name, str) or not stage_name.strip():
        raise ValueError("stage must be a non-empty string.")
    if not isinstance(payload_data, Mapping):
        raise TypeError("payload must be a mapping.")
    if not hasattr(actual_chain, "append"):
        raise TypeError("chain must be a mutable list of LedgerEntry objects.")
    if signer_fn is not None and not callable(signer_fn):
        raise TypeError("signer_fn must be callable or None.")

    if len(actual_chain) == 0:
        prev_hash = GENESIS_PREV_HASH
    else:
        last_entry = actual_chain[-1]
        if isinstance(last_entry, Mapping):
            previous_hash = last_entry.get("entry_hash")
        else:
            previous_hash = getattr(last_entry, "entry_hash", None)
        if not isinstance(previous_hash, str) or not previous_hash:
            raise ValueError("Previous ledger entry is missing a valid entry_hash.")
        prev_hash = previous_hash

    timestamp = _normalize_utc_timestamp(ts)
    payload_copy = copy.deepcopy(dict(payload_data))
    entry_hash = compute_entry_hash(prev_hash, stage_name, timestamp, payload_copy)
    signature: str | None = None
    if signer_fn is not None:
        signature = signer_fn(entry_hash)
        if not isinstance(signature, str):
            raise TypeError("signer_fn must return a string signature.")

    entry = LedgerEntry(
        prev_hash=prev_hash,
        stage=stage_name,
        ts=timestamp,
        payload=payload_copy,
        entry_hash=entry_hash,
    )
    if signature is not None:
        # Runtime hook only; canonical fields and model_dump remain unchanged.
        try:
            object.__setattr__(entry, "_signer_signature", signature)
            object.__setattr__(entry, "signature", signature)
        except Exception:
            pass
    actual_chain.append(entry)
    return entry


# ---------------------------------------------------------------------------
# Ed25519 / KMS Cryptographic Ledger Signer
# ---------------------------------------------------------------------------
class LedgerSigner:
    """KMS-compatible signing interface for audit ledger entries."""

    def sign(self, digest_hex: str) -> str:  # pragma: no cover - interface
        raise NotImplementedError

    def verify(self, digest_hex: str, signature_hex: str) -> bool:  # pragma: no cover
        raise NotImplementedError


class Ed25519LedgerSigner(LedgerSigner):
    """Real Ed25519 signer backed by ``cryptography``."""

    def __init__(self, private_key: Any | None = None) -> None:
        from cryptography.hazmat.primitives.asymmetric.ed25519 import (
            Ed25519PrivateKey,
        )

        self._private_key = private_key or Ed25519PrivateKey.generate()
        self.public_key = self._private_key.public_key()

    def sign(self, digest_hex: str) -> str:
        sig = self._private_key.sign(digest_hex.encode("utf-8"))
        return sig.hex()

    def verify(self, digest_hex: str, signature_hex: str) -> bool:
        try:
            self.public_key.verify(
                bytes.fromhex(signature_hex),
                digest_hex.encode("utf-8"),
            )
            return True
        except Exception:
            return False


class KmsLedgerSignerScaffold(LedgerSigner):
    """Scaffold for AWS KMS / GCP Cloud KMS / Vault Transit asymmetric signing."""

    def __init__(self, key_id: str) -> None:
        self.key_id = key_id

    def sign(self, digest_hex: str) -> str:
        raise NotImplementedError(
            f"Configure a real KMS client for key_id={self.key_id!r} to sign digests."
        )

    def verify(self, digest_hex: str, signature_hex: str) -> bool:
        raise NotImplementedError(
            f"Configure a real KMS client for key_id={self.key_id!r} to verify signatures."
        )


def verify_entry_signature(
    digest_hex: str,
    signature_hex: str,
    public_key: Any,
) -> bool:
    """Verify a hex-encoded Ed25519 signature over ``digest_hex``."""
    try:
        public_key.verify(
            bytes.fromhex(signature_hex),
            digest_hex.encode("utf-8"),
        )
        return True
    except Exception:
        return False


def verify_chain(
    chain: Sequence[LedgerEntry | Mapping[str, Any]],
    *,
    public_key: Any | None = None,
    require_signatures: bool = False,
) -> bool:
    """Verify genesis/linkage, SHA-256 digests, and optional Ed25519 signatures."""

    if chain is None:
        return False
    try:
        entries = list(chain)
    except TypeError:
        return False

    expected_prev_hash = GENESIS_PREV_HASH
    for entry in entries:
        try:
            if isinstance(entry, Mapping):
                prev_hash = entry["prev_hash"]
                stage = entry["stage"]
                ts = entry["ts"]
                payload = entry["payload"]
                entry_hash = entry["entry_hash"]
                signature = entry.get("signature")
            else:
                prev_hash = entry.prev_hash
                stage = entry.stage
                ts = entry.ts
                payload = entry.payload
                entry_hash = entry.entry_hash
                signature = getattr(entry, "signature", None)
        except Exception:
            return False

        if not isinstance(prev_hash, str) or prev_hash != expected_prev_hash:
            return False
        if not isinstance(entry_hash, str) or not isinstance(payload, Mapping):
            return False
        try:
            recomputed = compute_entry_hash(prev_hash, stage, ts, payload)
        except Exception:
            return False
        if not hmac.compare_digest(entry_hash, recomputed):
            return False

        if require_signatures or (public_key is not None and signature is not None):
            if public_key is None or not isinstance(signature, str) or not signature:
                return False
            if not verify_entry_signature(entry_hash, signature, public_key):
                return False
        expected_prev_hash = entry_hash
    return True


def validate_fhir_claim_response(resource: Mapping[str, Any]) -> tuple[bool, list[str]]:
    """Structural validation for NHCX FHIR R4 ``ClaimResponse`` required fields."""
    errors: list[str] = []
    if not isinstance(resource, Mapping):
        return False, ["ClaimResponse must be a JSON object/mapping."]
    if resource.get("resourceType") != "ClaimResponse":
        errors.append("resourceType must be 'ClaimResponse'.")
    for field in ("status", "type", "use", "patient", "created", "insurer", "outcome"):
        val = resource.get(field)
        if val is None or val == "" or val == {} or val == []:
            errors.append(f"Missing required FHIR R4 ClaimResponse field: {field}.")
    outcome = resource.get("outcome")
    if outcome is not None and outcome not in {"queued", "complete", "error", "partial"}:
        errors.append(f"Invalid FHIR R4 outcome value: {outcome!r}.")
    patient = resource.get("patient")
    if isinstance(patient, Mapping) and not patient.get("reference"):
        errors.append("patient.reference is required.")
    insurer = resource.get("insurer")
    if isinstance(insurer, Mapping) and not insurer.get("reference"):
        errors.append("insurer.reference is required.")
    return (len(errors) == 0), errors


# ---------------------------------------------------------------------------
# FHIR R4 ClaimResponse draft skeleton
# ---------------------------------------------------------------------------
def build_fhir_claim_response_draft(
    claim: ClaimInput,
    verdict: Verdict,
    reasons: Sequence[str],
    verified_citations: Sequence[Citation],
) -> dict[str, Any]:
    """Build a draft FHIR R4 ClaimResponse skeleton pending profile validation."""

    if isinstance(claim, Mapping):
        claim = ClaimInput.model_validate(dict(claim))
    if not isinstance(claim, ClaimInput):
        raise TypeError("claim must be a ClaimInput instance or compatible mapping.")

    normalized_verdict = str(verdict).strip().upper()
    outcome_by_verdict = {
        "APPROVE": "complete",
        "REQUEST_INFO": "partial",
        "DENY": "error",
    }
    if normalized_verdict not in outcome_by_verdict:
        raise ValueError(f"Unsupported verdict {verdict!r}.")
    outcome = outcome_by_verdict[normalized_verdict]

    reason_list = [str(reason) for reason in (reasons or [])]
    reason_summary = (
        "; ".join(reason_list)
        if reason_list
        else "No deterministic rule findings were supplied."
    )
    disposition = (
        f"{FHIR_DRAFT_NOTE} AI signal: {normalized_verdict}. "
        f"Summary: {reason_summary}"
    )

    chunk_ids: list[str] = []
    for citation in verified_citations or []:
        if isinstance(citation, Citation):
            chunk_id = citation.chunk_id
        elif isinstance(citation, Mapping):
            chunk_id = citation.get("chunk_id")
        elif isinstance(citation, str):
            chunk_id = citation
        else:
            chunk_id = getattr(citation, "chunk_id", None)
        if chunk_id is None:
            continue
        text_id = str(chunk_id)
        if text_id and text_id not in chunk_ids:
            chunk_ids.append(text_id)

    citation_extension = {
        "url": FHIR_VERIFIED_CITATIONS_EXTENSION_URL,
        "valueString": ",".join(chunk_ids),
        "extension": [
            {"url": "chunk-id", "valueString": chunk_id}
            for chunk_id in chunk_ids
        ],
    }
    draft_status_extension = {
        "url": FHIR_DRAFT_STATUS_EXTENSION_URL,
        "valueString": "DRAFT_PENDING_NHCX_NRCES_IG_PROFILE_VALIDATION",
    }

    created = datetime.now(timezone.utc).isoformat().replace("+00:00", "Z")
    return {
        "resourceType": "ClaimResponse",
        "id": f"draft-{claim.claim_id}",
        "meta": {
            "tag": [
                {
                    "system": "https://mediclaim.local/fhir/tag",
                    "code": "DRAFT_PENDING_NHCX_NRCES_IG_PROFILE_VALIDATION",
                    "display": "Draft pending NHCX/NRCeS IG profile validation",
                }
            ]
        },
        "status": "active",
        "type": {
            "coding": [
                {
                    "system": "http://terminology.hl7.org/CodeSystem/claim-type",
                    "code": str(claim.claim_type).lower(),
                    "display": str(claim.claim_type),
                }
            ]
        },
        "use": "claim",
        "patient": {"reference": f"Patient/{claim.patient_id}"},
        "created": created,
        "insurer": {"reference": f"Organization/{claim.payer_id}"},
        "requestor": {"reference": f"Organization/{claim.provider_id}"},
        "request": {"reference": f"Claim/{claim.claim_id}"},
        "outcome": outcome,
        "disposition": disposition,
        "item": [
            {
                "itemSequence": 1,
                "adjudication": [
                    {
                        "category": {
                            "coding": [
                                {
                                    "system": (
                                        "http://terminology.hl7.org/CodeSystem/"
                                        "adjudication"
                                    ),
                                    "code": "submitted",
                                }
                            ]
                        },
                        "amount": {
                            "value": float(claim.requested_amount),
                            "currency": "INR",
                        },
                    }
                ],
            }
        ],
        "extension": [citation_extension, draft_status_extension],
        "text": {
            "status": "generated",
            "div": (
                '<div xmlns="http://www.w3.org/1999/xhtml">'
                f"{html.escape(FHIR_DRAFT_NOTE)} Outcome: {outcome}. "
                f"{html.escape(disposition)}"
                "</div>"
            ),
        },
    }


# Convenience aliases for callers using shorter names.
build_fhir_draft = build_fhir_claim_response_draft
verify_ledger_chain = verify_chain


__all__ = [
    "DETERMINISTIC_RULES_VERSION",
    "Ed25519LedgerSigner",
    "FHIR_DRAFT_NOTE",
    "GENESIS_HASH",
    "GENESIS_PREV_HASH",
    "KmsLedgerSignerScaffold",
    "LedgerSigner",
    "RULESET_VERSION",
    "RULES_VERSION",
    "append_ledger_entry",
    "build_fhir_claim_response_draft",
    "build_fhir_draft",
    "compute_entry_hash",
    "route_hitl_lane",
    "run_deterministic_rules",
    "validate_fhir_claim_response",
    "verify_chain",
    "verify_citations",
    "verify_entry_signature",
    "verify_ledger_chain",
]
