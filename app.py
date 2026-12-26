"""Stage 9 FastAPI serving layer for MediClaim.

The API wires together ingestion/code-linking, calibrated ML risk scoring with
SHAP drivers, deterministic rules, citation verification, HITL routing, the
tamper-evident audit ledger, and a draft FHIR ClaimResponse skeleton.

Prototype/demo caveat
---------------------
The local SQLite claim/override store implemented here is for prototype demo
use only.  It is not a production system of record and must be replaced with a
secured, access-controlled, encrypted persistence layer before deployment.
Payloads are never printed/logged; only coarse operational metadata is logged.
"""

from __future__ import annotations

import copy
import hashlib
import importlib.util
import json
import logging
import os
import re
import sqlite3
import tempfile
from collections.abc import Mapping, Sequence
from contextlib import asynccontextmanager
from dataclasses import dataclass
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Literal

import joblib
import numpy as np
import pandas as pd
from fastapi import Body, FastAPI, File, HTTPException, Request, UploadFile
from fastapi.middleware.cors import CORSMiddleware
from pydantic import ValidationError

from mediclaim_ml import config
from mediclaim_ml.calibrate_explain import (
    CALIBRATOR_FILENAME,
    RiskExplainer,
    format_shap_for_explainer_llm,
)
from mediclaim_ml.code_and_drug_linker import check_drug_safety, link_codes
from mediclaim_ml.embeddings import (
    LocalHybridPolicyRetriever,
    LocalLexicalFallbackRetriever,
    PolicyRetriever,
)
from mediclaim_ml.features import apply_encoding_state
from mediclaim_ml.persistence import ClaimRepository, build_repository, redact_phi_text
from mediclaim_ml.ingest import (
    DocumentExtractionError,
    extract_chunks_with_provenance,
)
from mediclaim_ml.rules_and_ledger import (
    append_ledger_entry,
    build_fhir_claim_response_draft,
    route_hitl_lane,
    run_deterministic_rules,
    verify_chain,
    verify_citations,
)
from mediclaim_ml.schemas import (
    AdjudicationResponse,
    Citation,
    ClaimInput,
    DocChunk,
    ExtractionQuality,
    LedgerEntry,
    MlRiskOutput,
    RetrievalFeatures,
)
from mediclaim_ml.train_risk_model import (
    ENCODING_STATE_FILENAME,
    LGBM_MODEL_FILENAME,
    METADATA_FILENAME,
)

logger = logging.getLogger(__name__)

DEFAULT_ALLOWED_ORIGINS = [
    "http://localhost:3000",
    "https://mediclaim-gules.vercel.app",
]

PROTOTYPE_DB_FILENAME = "mediclaim_prototype_demo.sqlite3"
PROTOTYPE_STORE_NOTICE = (
    "PROTOTYPE DEMO STORE ONLY: local SQLite claim/review persistence is "
    "not production-grade; replace with secured storage before deployment."
)
MAX_UPLOAD_BYTES = 25 * 1024 * 1024

_DECISIONS = {"APPROVE", "DENY", "REQUEST_INFO"}

_ADJUDICATION_CONTEXT_KEYS = {
    "claim",
    "extraction_quality",
    "quality",
    "retrieval_features",
    "retrieval",
    "policy_chunks",
    "chunks",
    "chunk_map",
    "policy_chunk_map",
    "proposed_quotes",
    "proposed_citations",
    "citations",
    "llm_quotes",
}


class ArtifactNotReadyError(RuntimeError):
    """Raised when serving cannot start because ML artifacts are not ready."""


class _DynamicCORSMiddleware(CORSMiddleware):
    """CORSMiddleware that re-reads ALLOWED_ORIGINS when not explicitly pinned."""

    def __init__(
        self,
        app: Any,
        *,
        explicit_origins: Sequence[str] | None = None,
        **kwargs: Any,
    ) -> None:
        self._explicit_origins = (
            [str(origin) for origin in explicit_origins]
            if explicit_origins is not None
            else None
        )
        current = (
            list(self._explicit_origins)
            if self._explicit_origins is not None
            else _load_allowed_origins()
        )
        super().__init__(app, allow_origins=current, **kwargs)

    def _current_origins(self) -> list[str]:
        if self._explicit_origins is not None:
            return list(self._explicit_origins)
        return _load_allowed_origins()

    def is_allowed_origin(self, origin: str) -> bool:
        if self.allow_all_origins:
            return True
        if self.allow_origin_regex is not None and self.allow_origin_regex.fullmatch(origin):
            return True
        return origin in self._current_origins()


@dataclass
class RuntimeArtifacts:
    """All once-per-process artifacts loaded by the FastAPI lifespan."""

    artifact_dir: Path
    model: Any
    calibrator: Any
    encoding_state: Mapping[str, Any]
    metadata: dict[str, Any]
    explainer: RiskExplainer
    model_version: str
    coding_profile: str
    loaded_components: dict[str, bool]
    artifact_readiness: dict[str, dict[str, Any]]

    @property
    def ready(self) -> bool:
        return all(self.loaded_components.values())


# ---------------------------------------------------------------------------
# Configuration helpers
# ---------------------------------------------------------------------------
def _parse_allowed_origins(raw: str | None) -> list[str]:
    if raw is None or not raw.strip():
        return list(DEFAULT_ALLOWED_ORIGINS)
    text = raw.strip()
    if text.startswith("["):
        try:
            parsed = json.loads(text)
        except json.JSONDecodeError:
            parsed = None
        if isinstance(parsed, list):
            origins = [str(item).strip() for item in parsed if str(item).strip()]
            if origins:
                return origins
    origins = [item.strip() for item in text.split(",") if item.strip()]
    return origins or list(DEFAULT_ALLOWED_ORIGINS)


def _load_allowed_origins() -> list[str]:
    return _parse_allowed_origins(os.getenv("ALLOWED_ORIGINS"))


def _drug_offline_mode() -> bool:
    raw = os.getenv("MEDCLAIM_DRUG_OFFLINE_MODE", "1").strip().lower()
    return raw not in {"0", "false", "no", "off"}


def _resolve_artifact_dir(explicit: str | Path | None) -> Path:
    if explicit is not None:
        return Path(explicit)
    env_value = os.getenv("MEDCLAIM_ARTIFACT_DIR")
    if env_value and env_value.strip():
        return Path(env_value.strip())
    return Path(config.ARTIFACT_DIR)


def _resolve_db_path(explicit: str | Path | None, artifact_dir: Path) -> Path:
    if explicit is not None:
        return Path(explicit)
    env_value = os.getenv("MEDCLAIM_DB_PATH")
    if env_value and env_value.strip():
        return Path(env_value.strip())
    return artifact_dir / PROTOTYPE_DB_FILENAME


def _utc_now_iso() -> str:
    return datetime.now(timezone.utc).isoformat().replace("+00:00", "Z")


# ---------------------------------------------------------------------------
# Artifact loading
# ---------------------------------------------------------------------------
def load_runtime_artifacts(artifact_dir: str | Path | None = None) -> RuntimeArtifacts:
    """Load and validate all runtime artifacts once, with clear failure text."""

    directory = _resolve_artifact_dir(artifact_dir)
    file_map = {
        "lgbm_risk_model": directory / LGBM_MODEL_FILENAME,
        "calibrator": directory / CALIBRATOR_FILENAME,
        "encoding_state": directory / ENCODING_STATE_FILENAME,
        "metadata": directory / METADATA_FILENAME,
    }
    missing = [
        filename
        for filename in (
            LGBM_MODEL_FILENAME,
            CALIBRATOR_FILENAME,
            ENCODING_STATE_FILENAME,
            METADATA_FILENAME,
        )
        if not (directory / filename).is_file()
    ]
    if missing:
        raise ArtifactNotReadyError(
            "MediClaim model artifacts have not been trained yet in "
            f"'{directory}'. Missing: {', '.join(missing)}. Run Stage 6 "
            "(mediclaim_ml.train_risk_model) to persist the model, encoding "
            "state, and metadata, then run Stage 7 "
            "(mediclaim_ml.calibrate_explain.calibrate_and_save) to create "
            "calibrator.joblib and update metadata.json before starting the API."
        )

    try:
        model = joblib.load(file_map["lgbm_risk_model"])
        calibrator = joblib.load(file_map["calibrator"])
        encoding_state = joblib.load(file_map["encoding_state"])
        metadata = json.loads(
            file_map["metadata"].read_text(encoding="utf-8")
        )
    except Exception as exc:
        raise ArtifactNotReadyError(
            "Failed to load MediClaim model artifacts from "
            f"'{directory}': {type(exc).__name__}: {exc}. Re-run Stage 6/7 "
            "training and calibration to regenerate compatible artifacts."
        ) from exc

    if not hasattr(model, "predict_proba"):
        raise ArtifactNotReadyError(
            f"Loaded {LGBM_MODEL_FILENAME!r} does not expose predict_proba."
        )
    if not hasattr(calibrator, "predict_proba"):
        raise ArtifactNotReadyError(
            f"Loaded {CALIBRATOR_FILENAME!r} does not expose predict_proba."
        )
    if not isinstance(encoding_state, Mapping):
        raise ArtifactNotReadyError(
            f"Loaded {ENCODING_STATE_FILENAME!r} must be a mapping."
        )
    if not isinstance(metadata, dict):
        raise ArtifactNotReadyError(
            f"Loaded {METADATA_FILENAME!r} must contain a JSON object."
        )

    model_version = str(metadata.get("model_version") or config.MODEL_VERSION)
    coding_profile = str(
        getattr(config, "CODING_PROFILE", config.DEFAULT_CODING_PROFILE)
    )
    try:
        explainer = RiskExplainer(
            model,
            calibrator,
            model_version,
            encoding_state=encoding_state,
        )
    except Exception as exc:
        raise ArtifactNotReadyError(
            "Failed to initialize the calibrated SHAP RiskExplainer: "
            f"{type(exc).__name__}: {exc}."
        ) from exc

    readiness = {
        name: {
            "ready": path.is_file(),
            "path": str(path),
            "filename": path.name,
        }
        for name, path in file_map.items()
    }
    readiness["risk_explainer"] = {
        "ready": True,
        "path": None,
        "filename": None,
    }
    loaded_components = {
        "lgbm_risk_model": True,
        "calibrator": True,
        "encoding_state": True,
        "metadata": True,
        "risk_explainer": True,
    }
    return RuntimeArtifacts(
        artifact_dir=directory,
        model=model,
        calibrator=calibrator,
        encoding_state=encoding_state,
        metadata=metadata,
        explainer=explainer,
        model_version=model_version,
        coding_profile=coding_profile,
        loaded_components=loaded_components,
        artifact_readiness=readiness,
    )


# ---------------------------------------------------------------------------
# Prototype/demo SQLite persistence
# ---------------------------------------------------------------------------
class PrototypeClaimStore:
    """Local SQLite claim/review store for prototype demo use only.

    This is intentionally simple and local.  It is NOT a production system of
    record: a real deployment needs authentication, authorization, encryption,
    backups, and strict PHI handling.
    """

    def __init__(self, db_path: str | Path) -> None:
        self.db_path = Path(db_path)
        self.db_path.parent.mkdir(parents=True, exist_ok=True)

    def _connect(self) -> sqlite3.Connection:
        connection = sqlite3.connect(str(self.db_path), timeout=30.0)
        connection.row_factory = sqlite3.Row
        return connection

    def initialize(self) -> None:
        with self._connect() as connection:
            connection.executescript(
                """
                CREATE TABLE IF NOT EXISTS claims (
                    claim_id TEXT PRIMARY KEY,
                    claim_json TEXT NOT NULL,
                    adjudication_json TEXT NOT NULL,
                    ledger_json TEXT NOT NULL,
                    policy_chunk_map_json TEXT NOT NULL,
                    created_at TEXT NOT NULL,
                    updated_at TEXT NOT NULL,
                    final_decision TEXT,
                    reviewer_id TEXT,
                    reviewed_at TEXT
                );

                CREATE TABLE IF NOT EXISTS reviewer_overrides (
                    id INTEGER PRIMARY KEY AUTOINCREMENT,
                    claim_id TEXT NOT NULL,
                    reviewer_id TEXT NOT NULL,
                    final_decision TEXT NOT NULL,
                    decision TEXT NOT NULL,
                    ai_signal TEXT,
                    hitl_lane TEXT,
                    calibrated_risk REAL,
                    overridden_codes TEXT NOT NULL,
                    override_reason TEXT,
                    created_at TEXT NOT NULL
                );
                """
            )

    def save_adjudication(
        self,
        *,
        claim_id: str,
        claim_payload: Mapping[str, Any],
        adjudication_payload: Mapping[str, Any],
        ledger_payload: Sequence[Mapping[str, Any]],
        policy_chunk_map: Mapping[str, str],
    ) -> None:
        now = _utc_now_iso()
        with self._connect() as connection:
            connection.execute(
                """
                INSERT INTO claims (
                    claim_id, claim_json, adjudication_json, ledger_json,
                    policy_chunk_map_json, created_at, updated_at
                ) VALUES (?, ?, ?, ?, ?, ?, ?)
                ON CONFLICT(claim_id) DO UPDATE SET
                    claim_json = excluded.claim_json,
                    adjudication_json = excluded.adjudication_json,
                    ledger_json = excluded.ledger_json,
                    policy_chunk_map_json = excluded.policy_chunk_map_json,
                    updated_at = excluded.updated_at
                """,
                (
                    claim_id,
                    json.dumps(dict(claim_payload), ensure_ascii=False),
                    json.dumps(dict(adjudication_payload), ensure_ascii=False),
                    json.dumps(list(ledger_payload), ensure_ascii=False),
                    json.dumps(dict(policy_chunk_map), ensure_ascii=False),
                    now,
                    now,
                ),
            )

    def get_claim(self, claim_id: str) -> dict[str, Any] | None:
        with self._connect() as connection:
            row = connection.execute(
                "SELECT * FROM claims WHERE claim_id = ?", (claim_id,)
            ).fetchone()
        if row is None:
            return None
        return {
            "claim_id": row["claim_id"],
            "claim": json.loads(row["claim_json"]),
            "adjudication": json.loads(row["adjudication_json"]),
            "audit_ledger": json.loads(row["ledger_json"]),
            "policy_chunk_map": json.loads(row["policy_chunk_map_json"]),
            "created_at": row["created_at"],
            "updated_at": row["updated_at"],
            "final_decision": row["final_decision"],
            "reviewer_id": row["reviewer_id"],
            "reviewed_at": row["reviewed_at"],
        }

    def record_review(
        self,
        *,
        claim_id: str,
        reviewer_id: str,
        final_decision: str,
        ai_signal: str | None,
        hitl_lane: str | None,
        calibrated_risk: float | None,
        overridden_codes: list[Any],
        override_reason: str | None,
        updated_ledger: Sequence[Mapping[str, Any]],
    ) -> int:
        now = _utc_now_iso()
        override_json = json.dumps(overridden_codes, ensure_ascii=False)
        with self._connect() as connection:
            cursor = connection.execute(
                """
                INSERT INTO reviewer_overrides (
                    claim_id, reviewer_id, final_decision, decision,
                    ai_signal, hitl_lane, calibrated_risk, overridden_codes,
                    override_reason, created_at
                ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
                """,
                (
                    claim_id,
                    reviewer_id,
                    final_decision,
                    final_decision,
                    ai_signal,
                    hitl_lane,
                    calibrated_risk,
                    override_json,
                    override_reason,
                    now,
                ),
            )
            connection.execute(
                """
                UPDATE claims
                SET ledger_json = ?, final_decision = ?, reviewer_id = ?,
                    reviewed_at = ?, updated_at = ?
                WHERE claim_id = ?
                """,
                (
                    json.dumps(list(updated_ledger), ensure_ascii=False),
                    final_decision,
                    reviewer_id,
                    now,
                    now,
                    claim_id,
                ),
            )
            return int(cursor.lastrowid)


# ---------------------------------------------------------------------------
# Request parsing / small utilities
# ---------------------------------------------------------------------------
def _as_mapping(value: Any, label: str) -> dict[str, Any]:
    if isinstance(value, Mapping):
        return dict(value)
    if hasattr(value, "model_dump"):
        dumped = value.model_dump()
        if isinstance(dumped, Mapping):
            return dict(dumped)
    raise ValueError(f"{label} must be a JSON object/mapping.")


def _json_safe(value: Any) -> Any:
    if isinstance(value, Mapping):
        return {str(key): _json_safe(item) for key, item in value.items()}
    if isinstance(value, (list, tuple, set)):
        return [_json_safe(item) for item in value]
    if isinstance(value, np.generic):
        value = value.item()
    if isinstance(value, float):
        if not np.isfinite(value):
            return None
        return value
    if hasattr(value, "model_dump"):
        return _json_safe(value.model_dump(mode="json"))
    return value


def _parse_extraction_quality(value: Any) -> ExtractionQuality | None:
    if value is None:
        return None
    raw = _as_mapping(value, "extraction_quality")
    defaults: dict[str, Any] = {
        "ocr_chunk_count": 0,
        "ocr_total_chars": 0,
        "ocr_chars_per_page": 0.0,
        "ocr_missing_prov_ratio": 0.0,
        "inferred_null_range_fields": 0,
    }
    defaults.update(raw)
    return ExtractionQuality.model_validate(defaults)


def _parse_retrieval_features(value: Any) -> RetrievalFeatures | None:
    if value is None:
        return None
    raw = _as_mapping(value, "retrieval_features")
    defaults: dict[str, Any] = {
        "policy_top_dense_score": 0.0,
        "policy_top_sparse_score": 0.0,
        "policy_top1_rrf_margin": 0.0,
    }
    defaults.update(raw)
    return RetrievalFeatures.model_validate(defaults)


_CACHED_RETRIEVER: PolicyRetriever | None = None
_CACHED_RETRIEVER_MODE: str | None = None


def _get_policy_retriever() -> PolicyRetriever:
    """Return a cached singleton retriever.

    When ``MEDICLAIM_ENABLE_NEURAL_RETRIEVAL=true``, fail loudly if
    ``FlagEmbedding`` is not installed rather than silently falling back.
    """

    global _CACHED_RETRIEVER, _CACHED_RETRIEVER_MODE
    neural_requested = (
        os.getenv("MEDICLAIM_ENABLE_NEURAL_RETRIEVAL", "").strip().lower()
        in {"1", "true", "yes", "on"}
    )
    if neural_requested and importlib.util.find_spec("FlagEmbedding") is None:
        raise RuntimeError(
            "MEDICLAIM_ENABLE_NEURAL_RETRIEVAL=true requires 'FlagEmbedding' "
            "(install requirements-prod.txt)."
        )
    desired_mode = "hybrid" if neural_requested else "lexical"
    if _CACHED_RETRIEVER is None or _CACHED_RETRIEVER_MODE != desired_mode:
        _CACHED_RETRIEVER = (
            LocalHybridPolicyRetriever()
            if neural_requested
            else LocalLexicalFallbackRetriever()
        )
        _CACHED_RETRIEVER_MODE = desired_mode
    return _CACHED_RETRIEVER


def _compute_live_retrieval_features(
    claim: ClaimInput,
    chunk_map: Mapping[str, str],
    chunk_page_map: Mapping[str, int] | None = None,
) -> RetrievalFeatures | None:
    if not chunk_map:
        return None
    doc_chunks: list[DocChunk] = []
    for chunk_id, text in chunk_map.items():
        chunk_text = str(text or "")
        page_no = (
            int(chunk_page_map[chunk_id])
            if chunk_page_map is not None and chunk_id in chunk_page_map
            else 1
        )
        doc_chunks.append(
            DocChunk(
                chunk_id=str(chunk_id),
                page_no=max(1, page_no),
                text=chunk_text,
                char_start=0,
                char_end=len(chunk_text),
                bbox=None,
                sha256=hashlib.sha256(chunk_text.encode("utf-8")).hexdigest()[:16],
            )
        )
    query_parts = [
        claim.claim_type,
        claim.icd10_code,
        claim.cpt_code or "",
        *claim.medications,
    ]
    query = " ".join(part for part in query_parts if part).strip()
    if not query:
        return None
    try:
        retriever = _get_policy_retriever()
        retriever.index(doc_chunks)
        _, features = retriever.search(query, top_k=min(5, len(doc_chunks)))
        return features
    except Exception as exc:
        logger.warning(
            "Live retrieval feature calculation failed (%s); continuing with NaN.",
            type(exc).__name__,
        )
        return None


def _parse_policy_chunks(
    value: Any, extra_map: Any = None
) -> tuple[dict[str, str], dict[str, int]]:
    chunk_map: dict[str, str] = {}
    page_map: dict[str, int] = {}

    def record_page(key: str, raw_page: Any) -> None:
        if raw_page is None or isinstance(raw_page, bool):
            return
        try:
            page_no = int(raw_page)
        except (TypeError, ValueError):
            return
        if page_no > 0:
            page_map[key] = page_no

    def consume_map_item(key: Any, item: Any) -> None:
        key_str = str(key)
        if isinstance(item, Mapping) and "text" in item:
            chunk_map[key_str] = str(item.get("text") or "")
            record_page(key_str, item.get("page_no"))
        elif isinstance(item, str):
            chunk_map[key_str] = item
        else:
            raise ValueError("policy_chunks mapping values must be text strings or objects with 'text'.")

    if extra_map is not None:
        if isinstance(extra_map, Mapping):
            if "chunk_id" in extra_map and "text" in extra_map:
                key_str = str(extra_map["chunk_id"])
                chunk_map[key_str] = str(extra_map["text"])
                record_page(key_str, extra_map.get("page_no"))
            else:
                for key, item in extra_map.items():
                    consume_map_item(key, item)
        else:
            raise ValueError("chunk_map must be a mapping of chunk_id -> text.")

    if value is None:
        return chunk_map, page_map
    if isinstance(value, Mapping):
        if "chunk_id" in value and "text" in value:
            key_str = str(value["chunk_id"])
            chunk_map[key_str] = str(value["text"])
            record_page(key_str, value.get("page_no"))
        else:
            for key, item in value.items():
                consume_map_item(key, item)
        return chunk_map, page_map
    if isinstance(value, (str, bytes)):
        raise ValueError("policy_chunks must be a list of chunks or mapping.")
    for item in value:
        if isinstance(item, Mapping):
            chunk_id = item.get("chunk_id", item.get("id"))
            if chunk_id is None or "text" not in item:
                raise ValueError("Each policy chunk requires chunk_id and text.")
            key_str = str(chunk_id)
            chunk_map[key_str] = str(item.get("text") or "")
            record_page(key_str, item.get("page_no"))
        else:
            chunk_id = getattr(item, "chunk_id", None)
            text = getattr(item, "text", None)
            if chunk_id is None or text is None:
                raise ValueError("Each policy chunk requires chunk_id and text.")
            key_str = str(chunk_id)
            chunk_map[key_str] = str(text)
            record_page(key_str, getattr(item, "page_no", None))
    return chunk_map, page_map


def _parse_proposed_quotes(value: Any) -> list[Citation]:
    if value is None:
        return []
    if isinstance(value, Citation):
        return [value]
    if isinstance(value, Mapping):
        items: Sequence[Any] = [value]
    elif isinstance(value, (str, bytes)):
        raise ValueError("proposed_quotes must be a list of Citation objects.")
    else:
        items = list(value)
    citations: list[Citation] = []
    for item in items:
        if isinstance(item, Citation):
            citations.append(item)
        elif isinstance(item, Mapping):
            citations.append(Citation.model_validate(dict(item)))
        else:
            raise ValueError("proposed_quotes entries must be Citation objects/mappings.")
    return citations


def _validation_detail(exc: Exception) -> Any:
    if isinstance(exc, ValidationError):
        return exc.errors()
    return str(exc)


def _parse_adjudication_body(
    body: Mapping[str, Any],
) -> tuple[
    ClaimInput,
    ExtractionQuality | None,
    RetrievalFeatures | None,
    dict[str, str],
    dict[str, int],
    list[Citation],
]:
    if isinstance(body.get("claim"), Mapping):
        claim_raw = dict(body["claim"])
    else:
        claim_raw = {
            key: value
            for key, value in body.items()
            if key not in _ADJUDICATION_CONTEXT_KEYS
        }
    claim = ClaimInput.model_validate(claim_raw)

    quality = _parse_extraction_quality(
        body.get("extraction_quality", body.get("quality"))
    )
    retrieval = _parse_retrieval_features(
        body.get("retrieval_features", body.get("retrieval"))
    )
    chunk_map, chunk_page_map = _parse_policy_chunks(
        body.get("policy_chunks", body.get("chunks")),
        body.get("chunk_map", body.get("policy_chunk_map")),
    )
    proposed_quotes = _parse_proposed_quotes(
        body.get(
            "proposed_quotes",
            body.get(
                "proposed_citations",
                body.get("citations", body.get("llm_quotes")),
            ),
        )
    )
    return claim, quality, retrieval, chunk_map, chunk_page_map, proposed_quotes


def _safe_doc_prefix(filename: str | None) -> str:
    stem = Path(filename or "upload.pdf").stem
    cleaned = re.sub(r"[^A-Za-z0-9]+", "_", stem).strip("_").upper()
    return cleaned[:40] or "UPLOAD"


# ---------------------------------------------------------------------------
# Adjudication pipeline
# ---------------------------------------------------------------------------
def _combined_drug_counts(claim: ClaimInput) -> tuple[dict[str, Any], list[dict[str, Any]], int]:
    try:
        drug_result = check_drug_safety(
            claim.medications, offline_mode=_drug_offline_mode()
        )
    except Exception as exc:  # keep adjudication available; surface generic info
        logger.warning(
            "Drug safety check unavailable (%s); continuing with no live flags.",
            type(exc).__name__,
        )
        drug_result = {
            "drugs": [],
            "labels": [],
            "drug_flags": [],
            "drug_severe_flag_count": 0,
            "decision_support_only": True,
        }
    raw_flags = drug_result.get("drug_flags") or []
    flags = [_json_safe(flag) for flag in raw_flags if isinstance(flag, Mapping)]
    try:
        live_severe = int(drug_result.get("drug_severe_flag_count") or 0)
    except (TypeError, ValueError):
        live_severe = sum(
            1 for flag in flags if str(flag.get("severity", "")).lower() == "severe"
        )
    combined = max(int(claim.drug_severe_flag_count), max(0, live_severe))
    return drug_result, flags, combined


def _infer_ml_risk(
    runtime: RuntimeArtifacts,
    claim: ClaimInput,
    quality: ExtractionQuality | None,
    retrieval: RetrievalFeatures | None,
    drug_severe_flag_count: int,
) -> MlRiskOutput:
    raw_row = claim.model_dump()
    raw_row["drug_severe_flag_count"] = float(drug_severe_flag_count)
    raw_row["ocr_chars_per_page"] = (
        float(quality.ocr_chars_per_page) if quality is not None else np.nan
    )
    raw_row["ocr_missing_prov_ratio"] = (
        float(quality.ocr_missing_prov_ratio) if quality is not None else np.nan
    )
    raw_row["policy_top_dense_score"] = (
        float(retrieval.policy_top_dense_score) if retrieval is not None else np.nan
    )
    raw_row["policy_top_sparse_score"] = (
        float(retrieval.policy_top_sparse_score) if retrieval is not None else np.nan
    )
    raw_row["policy_top1_rrf_margin"] = (
        float(retrieval.policy_top1_rrf_margin) if retrieval is not None else np.nan
    )
    raw_frame = pd.DataFrame([raw_row])
    encoded = apply_encoding_state(raw_frame, runtime.encoding_state)
    result = runtime.explainer.explain(encoded)
    if not isinstance(result, MlRiskOutput):  # defensive single-row guarantee
        raise RuntimeError("RiskExplainer did not return a single MlRiskOutput.")
    return result


def _run_adjudication(
    *,
    runtime: RuntimeArtifacts,
    store: PrototypeClaimStore,
    claim: ClaimInput,
    quality: ExtractionQuality | None,
    retrieval: RetrievalFeatures | None,
    chunk_map: dict[str, str],
    chunk_page_map: dict[str, int] | None = None,
    proposed_quotes: list[Citation],
) -> AdjudicationResponse:
    drug_result, drug_flags, combined_drug_severe = _combined_drug_counts(claim)
    evaluated_claim = ClaimInput.model_validate(
        {
            **claim.model_dump(),
            "drug_severe_flag_count": combined_drug_severe,
        }
    )

    effective_retrieval = retrieval
    if effective_retrieval is None and chunk_map:
        effective_retrieval = _compute_live_retrieval_features(
            evaluated_claim, chunk_map, chunk_page_map
        )

    ml_risk = _infer_ml_risk(
        runtime,
        evaluated_claim,
        quality,
        effective_retrieval,
        combined_drug_severe,
    )

    verdict, reasons = run_deterministic_rules(evaluated_claim)
    verified_citations, dropped_quotes = verify_citations(
        proposed_quotes,
        chunk_map,
        chunk_page_map=chunk_page_map or None,
    )
    inferred_nulls = max(
        int(claim.inferred_null_range_fields),
        int(quality.inferred_null_range_fields) if quality is not None else 0,
    )
    lane = route_hitl_lane(
        verdict=verdict,
        calibrated_risk=ml_risk.calibrated_denial_risk,
        dropped_quotes=dropped_quotes,
        drug_flags=combined_drug_severe,
        inferred_nulls=inferred_nulls,
    )
    fhir_draft = build_fhir_claim_response_draft(
        evaluated_claim, verdict, reasons, verified_citations
    )

    chain: list[LedgerEntry] = []
    append_ledger_entry(
        chain,
        "CLAIM_RECEIVED",
        {
            "claim_id": evaluated_claim.claim_id,
            "claim_type": evaluated_claim.claim_type,
            "requested_amount": evaluated_claim.requested_amount,
            "coding_profile": runtime.coding_profile,
        },
    )
    append_ledger_entry(
        chain,
        "EXTRACTION_QUALITY",
        quality.model_dump(mode="json") if quality is not None else {"provided": False},
    )
    append_ledger_entry(chain, "ML_RISK", ml_risk.model_dump(mode="json"))
    append_ledger_entry(
        chain,
        "DRUG_SAFETY",
        {
            "drug_severe_flag_count": combined_drug_severe,
            "live_drug_severe_flag_count": int(
                drug_result.get("drug_severe_flag_count") or 0
            ),
            "drug_flag_count": len(drug_flags),
            "decision_support_only": True,
        },
    )
    append_ledger_entry(
        chain,
        "DETERMINISTIC_RULES",
        {
            "verdict": verdict,
            "reasons": list(reasons),
            "inferred_null_range_fields": inferred_nulls,
        },
    )
    append_ledger_entry(
        chain,
        "CITATION_VERIFICATION",
        {
            "verified_chunk_ids": [citation.chunk_id for citation in verified_citations],
            "verified_count": len(verified_citations),
            "dropped_unverified_quotes": dropped_quotes,
        },
    )
    append_ledger_entry(
        chain,
        "HITL_ROUTING",
        {
            "ai_signal": verdict,
            "hitl_lane": lane,
            "calibrated_denial_risk": ml_risk.calibrated_denial_risk,
            "dropped_quotes": dropped_quotes,
            "drug_flags": combined_drug_severe,
            "inferred_nulls": inferred_nulls,
        },
    )
    append_ledger_entry(
        chain,
        "FHIR_DRAFT",
        {
            "resourceType": fhir_draft.get("resourceType"),
            "draft": True,
            "outcome": fhir_draft.get("outcome"),
            "verified_chunk_ids": [
                citation.chunk_id for citation in verified_citations
            ],
        },
    )
    chain_valid = verify_chain(chain)

    response = AdjudicationResponse(
        claim_id=evaluated_claim.claim_id,
        claim_status="PENDING_HUMAN_APPROVAL",
        ai_signal=verdict,
        hitl_lane=lane,
        reasons=reasons,
        ml_risk=ml_risk,
        verified_citations=verified_citations,
        dropped_unverified_quotes=dropped_quotes,
        drug_flags=drug_flags,
        audit_ledger=chain,
        chain_valid=chain_valid,
        fhir_claim_response_draft=fhir_draft,
    )

    # PROTOTYPE DEMO persistence only; all public responses remain pending human.
    store.save_adjudication(
        claim_id=evaluated_claim.claim_id,
        claim_payload=evaluated_claim.model_dump(mode="json"),
        adjudication_payload=response.model_dump(mode="json"),
        ledger_payload=[entry.model_dump(mode="json") for entry in chain],
        policy_chunk_map=chunk_map,
    )
    logger.info(
        "Adjudication completed: ai_signal=%s hitl_lane=%s dropped_quotes=%d",
        verdict,
        lane,
        dropped_quotes,
    )
    return response


# ---------------------------------------------------------------------------
# App factory
# ---------------------------------------------------------------------------
def create_app(
    *,
    artifact_dir: str | Path | None = None,
    db_path: str | Path | None = None,
    allowed_origins: Sequence[str] | None = None,
) -> FastAPI:
    """Create the FastAPI app with CORS and once-per-process artifact loading."""

    explicit_artifact_dir = (
        Path(artifact_dir) if artifact_dir is not None else None
    )
    explicit_db_path = Path(db_path) if db_path is not None else None
    explicit_origins = (
        [str(origin) for origin in allowed_origins]
        if allowed_origins is not None
        else None
    )

    @asynccontextmanager
    async def lifespan(app: FastAPI):
        resolved_artifact_dir = _resolve_artifact_dir(explicit_artifact_dir)
        runtime = load_runtime_artifacts(resolved_artifact_dir)
        resolved_db_path = _resolve_db_path(explicit_db_path, resolved_artifact_dir)
        store = PrototypeClaimStore(resolved_db_path)
        store.initialize()
        repo = build_repository(resolved_db_path)
        app.state.runtime = runtime
        app.state.store = store
        app.state.repo = repo
        app.state.ready = True
        app.state.prototype_store_notice = PROTOTYPE_STORE_NOTICE
        logger.info(
            "MediClaim API ready: model_version=%s components=%d",
            runtime.model_version,
            len(runtime.loaded_components),
        )
        try:
            yield
        finally:
            app.state.ready = False

    app = FastAPI(
        title="MediClaim Neuro-Symbolic Adjudication API",
        description=(
            "Stage 9 prototype API. All adjudication responses remain "
            "PENDING_HUMAN_APPROVAL; the SQLite store is prototype/demo only."
        ),
        version="0.1.0",
        lifespan=lifespan,
    )
    app.add_middleware(
        _DynamicCORSMiddleware,
        explicit_origins=explicit_origins,
        allow_credentials=True,
        allow_methods=["GET", "POST", "OPTIONS"],
        allow_headers=["Content-Type", "Authorization", "Accept"],
    )

    @app.middleware("http")
    async def _prod_auth_rbac_guard(request: Request, call_next: Any) -> Any:
        # Active ONLY when ENV=production; local CPU demo mode stays unrestricted.
        if os.getenv("ENV", "").strip().lower() != "production":
            return await call_next(request)
        if request.url.path == "/health" or request.method == "OPTIONS":
            return await call_next(request)

        from fastapi.responses import JSONResponse

        auth_header = request.headers.get("Authorization", "")
        if not auth_header.startswith("Bearer "):
            return JSONResponse(
                status_code=401,
                content={"detail": "Missing Bearer token in production mode."},
            )
        token = auth_header.removeprefix("Bearer ").strip()
        is_review = request.url.path.endswith("/review")
        expected = (
            os.getenv("MEDICLAIM_REVIEWER_TOKEN")
            if is_review and os.getenv("MEDICLAIM_REVIEWER_TOKEN")
            else os.getenv("MEDICLAIM_API_TOKEN", "")
        )
        if not expected or token != expected:
            return JSONResponse(
                status_code=403,
                content={"detail": "Insufficient role/credentials for this endpoint."},
            )
        return await call_next(request)

    def _repo(request: Request) -> ClaimRepository:
        repo = getattr(request.app.state, "repo", None)
        if repo is None:
            raise HTTPException(status_code=503, detail="Claim repository is not initialized.")
        return repo

    def _runtime(request: Request) -> RuntimeArtifacts:
        runtime = getattr(request.app.state, "runtime", None)
        if runtime is None:
            raise HTTPException(status_code=503, detail="Model artifacts are not loaded.")
        return runtime

    def _store(request: Request) -> PrototypeClaimStore:
        store = getattr(request.app.state, "store", None)
        if store is None:
            raise HTTPException(status_code=503, detail="Claim store is not initialized.")
        return store

    # ------------------------------------------------------------------
    # Health
    # ------------------------------------------------------------------
    @app.get("/health")
    def health(request: Request) -> dict[str, Any]:
        runtime = _runtime(request)
        return {
            "status": "ok",
            "ready": bool(runtime.ready),
            "readiness": bool(runtime.ready),
            "model_version": runtime.model_version,
            "coding_profile": runtime.coding_profile,
            "loaded_components": runtime.loaded_components,
            "loaded_component_names": list(runtime.loaded_components),
            "artifact_readiness": runtime.artifact_readiness,
            "prototype_demo_store": True,
            "claim_status_invariant": "PENDING_HUMAN_APPROVAL",
        }

    # ------------------------------------------------------------------
    # Intake extraction + code linking
    # ------------------------------------------------------------------
    @app.post("/intake/extract")
    async def intake_extract(
        request: Request,
        file: UploadFile | None = File(default=None),
        pdf: UploadFile | None = File(default=None),
    ) -> dict[str, Any]:
        runtime = _runtime(request)
        upload = file or pdf
        if upload is None:
            raise HTTPException(
                status_code=422,
                detail="A multipart PDF upload is required in field 'file'.",
            )
        filename = upload.filename or "upload.pdf"
        content_type = (upload.content_type or "").lower()
        if not filename.lower().endswith(".pdf") and "pdf" not in content_type:
            raise HTTPException(
                status_code=400,
                detail="Only PDF uploads are supported by /intake/extract.",
            )

        data = await upload.read(MAX_UPLOAD_BYTES + 1)
        if not data:
            raise HTTPException(status_code=400, detail="Uploaded PDF is empty.")
        if len(data) > MAX_UPLOAD_BYTES:
            raise HTTPException(
                status_code=413,
                detail=f"Uploaded PDF exceeds the {MAX_UPLOAD_BYTES} byte limit.",
            )

        prefix = _safe_doc_prefix(filename)
        try:
            with tempfile.TemporaryDirectory(prefix="mediclaim_intake_") as tmp:
                # Use a generic temp filename so document filenames/PHI are not
                # emitted by ingestion logs.
                temp_path = Path(tmp) / "upload.pdf"
                temp_path.write_bytes(data)
                chunks, quality, engine_used = extract_chunks_with_provenance(
                    temp_path,
                    doc_prefix=prefix,
                )
            candidates = link_codes(
                chunks,
                profile=runtime.coding_profile,
                k=max(30, len(chunks) * 25),
            )
        except DocumentExtractionError as exc:
            raise HTTPException(
                status_code=422,
                detail=f"Document extraction failed: {exc}",
            ) from exc
        except (ValueError, TypeError) as exc:
            raise HTTPException(status_code=422, detail=str(exc)) from exc

        serialized_candidates = [
            candidate.model_dump(mode="json") for candidate in candidates
        ]
        grouped = {
            "cpt_candidates": [
                item for item in serialized_candidates if item["system"] == "CPT"
            ],
            "icd10_candidates": [
                item for item in serialized_candidates if item["system"] == "ICD10"
            ],
            "rxnorm_candidates": [
                item for item in serialized_candidates if item["system"] == "RXNORM"
            ],
            "hbp_candidates": [
                item for item in serialized_candidates if item["system"] == "HBP"
            ],
            "snomed_candidates": [
                item for item in serialized_candidates if item["system"] == "SNOMED_CT"
            ],
        }
        quality_payload = quality.model_dump(mode="json")
        logger.info(
            "Intake extraction complete: chunks=%d candidates=%d engine=%s",
            len(chunks),
            len(candidates),
            engine_used,
        )
        return {
            "chunks": [chunk.model_dump(mode="json") for chunk in chunks],
            "quality": quality_payload,
            "quality_features": quality_payload,
            "extraction_quality": quality_payload,
            "engine_used": engine_used,
            "coding_profile": runtime.coding_profile,
            "code_candidates": serialized_candidates,
            "candidates": serialized_candidates,
            **grouped,
            "offset_basis": "char_span offsets are relative to the containing chunk.text",
            "claim_status_invariant": "PENDING_HUMAN_APPROVAL",
        }

    # ------------------------------------------------------------------
    # Adjudication
    # ------------------------------------------------------------------
    @app.post("/adjudicate", response_model=AdjudicationResponse)
    def adjudicate(
        request: Request,
        payload: dict[str, Any] = Body(...),
    ) -> AdjudicationResponse:
        runtime = _runtime(request)
        store = _store(request)
        try:
            claim, quality, retrieval, chunk_map, chunk_page_map, proposed_quotes = (
                _parse_adjudication_body(payload)
            )
        except (ValidationError, ValueError, TypeError) as exc:
            raise HTTPException(
                status_code=422, detail=_validation_detail(exc)
            ) from exc
        try:
            return _run_adjudication(
                runtime=runtime,
                store=store,
                claim=claim,
                quality=quality,
                retrieval=retrieval,
                chunk_map=chunk_map,
                chunk_page_map=chunk_page_map,
                proposed_quotes=proposed_quotes,
            )
        except HTTPException:
            raise
        except (ValueError, TypeError, ValidationError, RuntimeError) as exc:
            logger.warning(
                "Adjudication failed validation/processing (%s).",
                type(exc).__name__,
            )
            raise HTTPException(status_code=422, detail=str(exc)) from exc

    # ------------------------------------------------------------------
    # Paginated claim read endpoints (metadata-first, no raw PHI dumps)
    # ------------------------------------------------------------------
    @app.get("/claims")
    def list_claims(
        request: Request,
        limit: int = 20,
        offset: int = 0,
        hitl_lane: str | None = None,
        claim_status: str | None = None,
    ) -> dict[str, Any]:
        repo = _repo(request)
        return repo.list_claims(
            limit=limit,
            offset=offset,
            hitl_lane=hitl_lane,
            claim_status=claim_status,
        )

    @app.get("/claims/{claim_id}")
    def get_claim(claim_id: str, request: Request) -> dict[str, Any]:
        repo = _repo(request)
        summary = repo.get_claim_summary(claim_id)
        if summary is None:
            raise HTTPException(
                status_code=404,
                detail=f"Claim {redact_phi_text(claim_id)!r} was not found.",
            )
        return summary

    # ------------------------------------------------------------------
    # Human review + override telemetry
    # ------------------------------------------------------------------
    @app.post("/claims/{claim_id}/review")
    def review_claim(
        claim_id: str,
        request: Request,
        payload: dict[str, Any] = Body(...),
    ) -> dict[str, Any]:
        _runtime(request)
        store = _store(request)
        reviewer_id = payload.get("reviewer_id")
        if not isinstance(reviewer_id, str) or not reviewer_id.strip():
            raise HTTPException(
                status_code=422, detail="reviewer_id must be a non-empty string."
            )
        reviewer_id = reviewer_id.strip()

        decision_raw = payload.get(
            "final_decision",
            payload.get(
                "decision",
                payload.get(
                    "human_decision",
                    payload.get("reviewer_decision", payload.get("review_decision")),
                ),
            ),
        )
        if not isinstance(decision_raw, str) or decision_raw.strip().upper() not in _DECISIONS:
            raise HTTPException(
                status_code=422,
                detail="final_decision/decision must be one of APPROVE, DENY, REQUEST_INFO.",
            )
        final_decision = decision_raw.strip().upper()

        override_reason = payload.get(
            "override_reason", payload.get("reason")
        )
        if override_reason is not None:
            override_reason = str(override_reason)
        overridden_raw = payload.get(
            "overridden_codes", payload.get("override_codes", [])
        )
        if overridden_raw is None:
            overridden_codes: list[Any] = []
        elif isinstance(overridden_raw, Mapping):
            overridden_codes = [_json_safe(dict(overridden_raw))]
        elif isinstance(overridden_raw, (str, bytes)):
            overridden_codes = [str(overridden_raw)]
        elif isinstance(overridden_raw, Sequence):
            overridden_codes = [_json_safe(item) for item in overridden_raw]
        else:
            raise HTTPException(
                status_code=422,
                detail="overridden_codes must be a list/array when provided.",
            )

        record = store.get_claim(claim_id)
        if record is None:
            raise HTTPException(
                status_code=404,
                detail=f"Claim {claim_id!r} was not found in the prototype claim store.",
            )

        try:
            ledger = [
                LedgerEntry.model_validate(entry)
                for entry in record.get("audit_ledger", [])
            ]
        except ValidationError as exc:
            raise HTTPException(
                status_code=500, detail="Stored audit ledger is invalid."
            ) from exc

        adjudication = record.get("adjudication", {}) or {}
        ml_risk = adjudication.get("ml_risk") or {}
        calibrated_risk = ml_risk.get("calibrated_denial_risk")
        try:
            calibrated_risk = (
                float(calibrated_risk) if calibrated_risk is not None else None
            )
        except (TypeError, ValueError):
            calibrated_risk = None

        # Human review is outside the AI response contract; keep raw PHI out of
        # ledger payload and seal only review/override metadata.
        sealed_entry = append_ledger_entry(
            ledger,
            "FINAL_DECISION_SEALED",
            {
                "claim_id": claim_id,
                "reviewer_id": reviewer_id,
                "final_decision": final_decision,
                "overridden_codes": overridden_codes,
                "override_reason": override_reason,
                "ai_signal": adjudication.get("ai_signal"),
                "hitl_lane": adjudication.get("hitl_lane"),
            },
        )
        chain_valid = verify_chain(ledger)
        serialized_ledger = [
            entry.model_dump(mode="json") for entry in ledger
        ]
        override_row_id = store.record_review(
            claim_id=claim_id,
            reviewer_id=reviewer_id,
            final_decision=final_decision,
            ai_signal=adjudication.get("ai_signal"),
            hitl_lane=adjudication.get("hitl_lane"),
            calibrated_risk=calibrated_risk,
            overridden_codes=overridden_codes,
            override_reason=override_reason,
            updated_ledger=serialized_ledger,
        )
        logger.info(
            "Human review sealed: final_decision=%s chain_valid=%s",
            final_decision,
            chain_valid,
        )
        return {
            "claim_id": claim_id,
            "reviewer_id": reviewer_id,
            "final_decision": final_decision,
            "decision": final_decision,
            "overridden_codes": overridden_codes,
            "override_reason": override_reason,
            "override_record_id": override_row_id,
            "ledger_entry": sealed_entry.model_dump(mode="json"),
            "audit_ledger": serialized_ledger,
            "chain_valid": chain_valid,
            "final_decision_sealed": True,
            "prototype_demo_store": True,
            "prototype_store_notice": PROTOTYPE_STORE_NOTICE,
        }

    # ------------------------------------------------------------------
    # Ledger verification
    # ------------------------------------------------------------------
    @app.post("/ledger/verify")
    def ledger_verify(payload: Any = Body(...)) -> dict[str, bool]:
        ledger_input: Any = payload
        if isinstance(payload, Mapping):
            for key in ("ledger", "chain", "audit_ledger"):
                if key in payload:
                    ledger_input = payload[key]
                    break
        if not isinstance(ledger_input, (list, tuple)):
            return {"chain_valid": False}
        try:
            return {"chain_valid": bool(verify_chain(ledger_input))}
        except Exception:
            return {"chain_valid": False}

    # ------------------------------------------------------------------
    # Grounded Claim Chat explain helper
    # ------------------------------------------------------------------
    @app.post("/chat/explain")
    def chat_explain(
        request: Request,
        payload: dict[str, Any] = Body(...),
    ) -> dict[str, Any]:
        runtime = _runtime(request)
        store = _store(request)
        if os.getenv("MEDICLAIM_REQUIRE_DPDP_CONSENT", "").strip().lower() in {
            "1",
            "true",
            "yes",
            "on",
        }:
            subject_id = str(payload.get("patient_id") or payload.get("subject_id") or "")
            if not subject_id or not _repo(request).has_valid_consent(
                subject_id=subject_id, purpose="claim_chat_explanation"
            ):
                raise HTTPException(
                    status_code=403,
                    detail="Active DPDP consent is required for external explanation calls.",
                )
        claim_id = payload.get("claim_id")
        if claim_id is not None:
            claim_id = str(claim_id)
        question = payload.get("question", payload.get("message", ""))
        question = str(question or "")

        record = store.get_claim(claim_id) if claim_id else None

        direct_quotes_raw = payload.get(
            "proposed_quotes",
            payload.get(
                "proposed_citations",
                payload.get(
                    "citations",
                    payload.get(
                        "llm_quotes",
                        payload.get("proposed_llm_quotes", payload.get("quotes")),
                    ),
                ),
            ),
        )
        direct_quotes_provided = direct_quotes_raw is not None
        try:
            direct_quotes = _parse_proposed_quotes(direct_quotes_raw)
            direct_map, direct_page_map = _parse_policy_chunks(
                payload.get("policy_chunks", payload.get("chunks")),
                payload.get("chunk_map", payload.get("policy_chunk_map")),
            )
        except (ValidationError, ValueError, TypeError) as exc:
            raise HTTPException(
                status_code=422, detail=_validation_detail(exc)
            ) from exc

        if claim_id and record is None and not direct_quotes_provided and not direct_map:
            raise HTTPException(
                status_code=404,
                detail=f"Claim {claim_id!r} was not found in the prototype claim store.",
            )

        combined_map: dict[str, str] = {}
        if record is not None:
            combined_map.update(record.get("policy_chunk_map") or {})
        combined_map.update(direct_map)

        if direct_quotes_provided:
            verified_citations, dropped_quotes = verify_citations(
                direct_quotes,
                combined_map,
                chunk_page_map=direct_page_map or None,
            )
            proposed_count = len(direct_quotes)
        elif record is not None:
            stored_adjudication = record.get("adjudication") or {}
            verified_citations = [
                Citation.model_validate(item)
                for item in stored_adjudication.get("verified_citations", []) or []
            ]
            dropped_quotes = int(
                stored_adjudication.get("dropped_unverified_quotes", 0) or 0
            )
            proposed_count = len(verified_citations) + dropped_quotes
        else:
            verified_citations = []
            dropped_quotes = 0
            proposed_count = 0

        ml_risk: MlRiskOutput | None = None
        ml_risk_raw = payload.get("ml_risk")
        try:
            if ml_risk_raw is not None:
                ml_risk = MlRiskOutput.model_validate(
                    _as_mapping(ml_risk_raw, "ml_risk")
                )
            elif record is not None:
                stored_ml = (record.get("adjudication") or {}).get("ml_risk")
                if stored_ml is not None:
                    ml_risk = MlRiskOutput.model_validate(stored_ml)
            elif payload.get("claim") is not None:
                chat_claim = ClaimInput.model_validate(
                    _as_mapping(payload.get("claim"), "claim")
                )
                chat_quality = _parse_extraction_quality(
                    payload.get("extraction_quality", payload.get("quality"))
                )
                chat_retrieval = _parse_retrieval_features(
                    payload.get("retrieval_features", payload.get("retrieval"))
                )
                chat_drug_count = int(chat_claim.drug_severe_flag_count)
                ml_risk = _infer_ml_risk(
                    runtime,
                    chat_claim,
                    chat_quality,
                    chat_retrieval,
                    chat_drug_count,
                )
        except (ValidationError, ValueError, TypeError) as exc:
            raise HTTPException(
                status_code=422, detail=_validation_detail(exc)
            ) from exc

        answer_parts: list[str] = []
        if verified_citations:
            citations_text = " | ".join(
                f'[{citation.chunk_id} page {citation.page_no}] "{citation.quote}"'
                for citation in verified_citations
            )
            answer_parts.append(f"Verified policy citations: {citations_text}.")
        elif proposed_count > 0 or dropped_quotes > 0:
            answer_parts.append(
                "I cannot state any policy clause because none of the proposed "
                "quotes could be verified as literal text in the source chunks."
            )
        else:
            answer_parts.append(
                "I cannot state any policy clause because no verified source "
                "citation was supplied."
            )
        if dropped_quotes > 0:
            answer_parts.append(
                f"{dropped_quotes} unverified proposed quote(s) were refused and omitted."
            )
        if ml_risk is not None:
            answer_parts.append(
                f"Calibrated denial risk is {ml_risk.calibrated_denial_risk:.4f} "
                f"for model {ml_risk.model_version}."
            )
            if ml_risk.top_shap_drivers:
                drivers_text = ", ".join(
                    f"{driver.feature} ({driver.direction}, "
                    f"log_odds_impact={driver.log_odds_impact:+.4f})"
                    for driver in ml_risk.top_shap_drivers
                )
                answer_parts.append(f"Top SHAP drivers: {drivers_text}.")
        answer_parts.append(
            "This is decision support only; final decisions remain PENDING_HUMAN_APPROVAL."
        )
        answer = " ".join(answer_parts)

        grounding_note = (
            "Grounded Claim Chat uses only literal verified citations and the "
            "calibrated model's top SHAP drivers; unverified clauses are never "
            "stated. Final decisions remain PENDING_HUMAN_APPROVAL."
        )
        if ml_risk is not None:
            shap_context = format_shap_for_explainer_llm(ml_risk)
        else:
            shap_context = None

        serialized_verified_citations = [
            citation.model_dump(mode="json") for citation in verified_citations
        ]
        serialized_shap_drivers = (
            [
                driver.model_dump(mode="json")
                for driver in ml_risk.top_shap_drivers
            ]
            if ml_risk is not None
            else []
        )
        return {
            "claim_id": claim_id,
            "question_received": bool(question.strip()),
            "answer": answer,
            "verified_citations": serialized_verified_citations,
            "citations": serialized_verified_citations,
            "top_shap_drivers": serialized_shap_drivers,
            "shap_drivers": serialized_shap_drivers,
            "model_version": ml_risk.model_version if ml_risk is not None else None,
            "calibrated_denial_risk": (
                ml_risk.calibrated_denial_risk if ml_risk is not None else None
            ),
            "ml_risk_context": shap_context,
            "dropped_unverified_quotes": dropped_quotes,
            "unverified_quotes_dropped": dropped_quotes,
            "refused_unverified_clauses": bool(
                dropped_quotes > 0 or not verified_citations
            ),
            "grounding_note": grounding_note,
            "claim_status": "PENDING_HUMAN_APPROVAL",
        }

    return app


# ASGI entry point for `uvicorn mediclaim_ml.app:app`.
app = create_app()


__all__ = [
    "ArtifactNotReadyError",
    "DEFAULT_ALLOWED_ORIGINS",
    "PROTOTYPE_DB_FILENAME",
    "PROTOTYPE_STORE_NOTICE",
    "PrototypeClaimStore",
    "RuntimeArtifacts",
    "app",
    "create_app",
    "load_runtime_artifacts",
]
