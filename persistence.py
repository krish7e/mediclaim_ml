"""Repository abstraction for MediClaim persistence, DPDP consent, and PHI redaction.

Supports:
- Local SQLite prototype store (default when ``DATABASE_URL`` is unset)
- PostgreSQL repository scaffold activated via ``DATABASE_URL=postgresql://...``
  (requires ``psycopg`` from ``requirements-prod.txt`` and real credentials)
- DPDP Act consent records table & validity check (purpose, timestamp,
  artifact_id, withdrawal status, retention expiry)
- Minimal regex PII/PHI redaction helper for logs
"""

from __future__ import annotations

import json
import os
import re
import sqlite3
from abc import ABC, abstractmethod
from collections.abc import Mapping, Sequence
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

_EMAIL_RE = re.compile(r"[A-Za-z0-9._%+-]+@[A-Za-z0-9.-]+\.[A-Za-z]{2,}")
_PHONE_RE = re.compile(r"(?<!\d)(?:\+91[\s-]?)?[6-9]\d{9}(?!\d)")
_AADHAAR_LIKE_RE = re.compile(r"(?<!\d)\d{4}[\s-]?\d{4}[\s-]?\d{4}(?!\d)")


def redact_phi_text(text: str) -> str:
    """Redact common PII/PHI patterns (email, Indian phone, 12-digit IDs) for logs."""
    out = _EMAIL_RE.sub("[REDACTED_EMAIL]", str(text))
    out = _PHONE_RE.sub("[REDACTED_PHONE]", out)
    out = _AADHAAR_LIKE_RE.sub("[REDACTED_ID]", out)
    return out


def _utc_now() -> datetime:
    return datetime.now(timezone.utc)


def _utc_now_iso() -> str:
    return _utc_now().isoformat().replace("+00:00", "Z")


def _parse_iso_utc(raw: str) -> datetime:
    text = raw.strip()
    if text.endswith(("Z", "z")):
        text = f"{text[:-1]}+00:00"
    parsed = datetime.fromisoformat(text)
    if parsed.tzinfo is None:
        parsed = parsed.replace(tzinfo=timezone.utc)
    return parsed.astimezone(timezone.utc)


class ClaimRepository(ABC):
    """Abstract repository interface for claim records and DPDP consent."""

    @abstractmethod
    def initialize(self) -> None: ...

    @abstractmethod
    def list_claims(
        self,
        *,
        limit: int = 20,
        offset: int = 0,
        hitl_lane: str | None = None,
        claim_status: str | None = None,
    ) -> dict[str, Any]: ...

    @abstractmethod
    def get_claim_summary(self, claim_id: str) -> dict[str, Any] | None: ...

    @abstractmethod
    def record_consent(
        self,
        *,
        subject_id: str,
        purpose: str,
        artifact_id: str,
        expires_at: str,
        granted_at: str | None = None,
    ) -> None: ...

    @abstractmethod
    def withdraw_consent(self, *, subject_id: str, purpose: str) -> bool: ...

    @abstractmethod
    def has_valid_consent(
        self,
        *,
        subject_id: str,
        purpose: str,
        now: datetime | None = None,
    ) -> bool: ...


class SQLiteConsentAndReadRepository(ClaimRepository):
    """SQLite-backed read/pagination + DPDP consent repository."""

    def __init__(self, db_path: str | Path) -> None:
        self.db_path = Path(db_path)
        self.db_path.parent.mkdir(parents=True, exist_ok=True)

    def _connect(self) -> sqlite3.Connection:
        conn = sqlite3.connect(str(self.db_path), timeout=30.0)
        conn.row_factory = sqlite3.Row
        return conn

    def initialize(self) -> None:
        with self._connect() as conn:
            conn.executescript(
                """
                CREATE TABLE IF NOT EXISTS consent_records (
                    id INTEGER PRIMARY KEY AUTOINCREMENT,
                    subject_id TEXT NOT NULL,
                    purpose TEXT NOT NULL,
                    artifact_id TEXT NOT NULL,
                    granted_at TEXT NOT NULL,
                    expires_at TEXT NOT NULL,
                    withdrawn_at TEXT
                );
                CREATE INDEX IF NOT EXISTS idx_consent_subject_purpose
                    ON consent_records (subject_id, purpose);
                """
            )

    def list_claims(
        self,
        *,
        limit: int = 20,
        offset: int = 0,
        hitl_lane: str | None = None,
        claim_status: str | None = None,
    ) -> dict[str, Any]:
        safe_limit = max(1, min(100, int(limit)))
        safe_offset = max(0, int(offset))
        with self._connect() as conn:
            exists = conn.execute(
                "SELECT 1 FROM sqlite_master WHERE type='table' AND name='claims'"
            ).fetchone()
            if exists is None:
                return {"items": [], "total": 0, "limit": safe_limit, "offset": safe_offset}
            rows = conn.execute(
                "SELECT claim_id, adjudication_json, created_at, updated_at, "
                "final_decision, reviewer_id, reviewed_at "
                "FROM claims ORDER BY updated_at DESC"
            ).fetchall()

        filtered: list[dict[str, Any]] = []
        for row in rows:
            adj = json.loads(row["adjudication_json"])
            row_lane = str(adj.get("hitl_lane", ""))
            row_status = (
                "FINAL_DECISION_SEALED"
                if row["final_decision"]
                else str(adj.get("claim_status", "PENDING_HUMAN_APPROVAL"))
            )
            if hitl_lane and row_lane.upper() != hitl_lane.strip().upper():
                continue
            if claim_status and row_status.upper() != claim_status.strip().upper():
                continue
            filtered.append(
                {
                    "claim_id": row["claim_id"],
                    "claim_status": row_status,
                    "ai_signal": adj.get("ai_signal"),
                    "hitl_lane": row_lane,
                    "calibrated_denial_risk": (adj.get("ml_risk") or {}).get(
                        "calibrated_denial_risk"
                    ),
                    "dropped_unverified_quotes": adj.get("dropped_unverified_quotes", 0),
                    "chain_valid": adj.get("chain_valid"),
                    "final_decision": row["final_decision"],
                    "reviewer_id": row["reviewer_id"],
                    "reviewed_at": row["reviewed_at"],
                    "created_at": row["created_at"],
                    "updated_at": row["updated_at"],
                }
            )

        total = len(filtered)
        return {
            "items": filtered[safe_offset : safe_offset + safe_limit],
            "total": total,
            "limit": safe_limit,
            "offset": safe_offset,
        }

    def get_claim_summary(self, claim_id: str) -> dict[str, Any] | None:
        with self._connect() as conn:
            exists = conn.execute(
                "SELECT 1 FROM sqlite_master WHERE type='table' AND name='claims'"
            ).fetchone()
            if exists is None:
                return None
            row = conn.execute(
                "SELECT * FROM claims WHERE claim_id = ?", (claim_id,)
            ).fetchone()
        if row is None:
            return None
        adj = json.loads(row["adjudication_json"])
        return {
            "claim_id": row["claim_id"],
            "claim_status": (
                "FINAL_DECISION_SEALED"
                if row["final_decision"]
                else adj.get("claim_status", "PENDING_HUMAN_APPROVAL")
            ),
            "adjudication": adj,
            "audit_ledger": json.loads(row["ledger_json"]),
            "final_decision": row["final_decision"],
            "reviewer_id": row["reviewer_id"],
            "reviewed_at": row["reviewed_at"],
            "created_at": row["created_at"],
            "updated_at": row["updated_at"],
        }

    def record_consent(
        self,
        *,
        subject_id: str,
        purpose: str,
        artifact_id: str,
        expires_at: str,
        granted_at: str | None = None,
    ) -> None:
        self.initialize()
        now_str = granted_at or _utc_now_iso()
        with self._connect() as conn:
            conn.execute(
                """
                INSERT INTO consent_records (
                    subject_id, purpose, artifact_id, granted_at, expires_at, withdrawn_at
                ) VALUES (?, ?, ?, ?, ?, NULL)
                """,
                (subject_id, purpose, artifact_id, now_str, expires_at),
            )

    def withdraw_consent(self, *, subject_id: str, purpose: str) -> bool:
        self.initialize()
        with self._connect() as conn:
            cursor = conn.execute(
                """
                UPDATE consent_records
                SET withdrawn_at = ?
                WHERE subject_id = ? AND purpose = ? AND withdrawn_at IS NULL
                """,
                (_utc_now_iso(), subject_id, purpose),
            )
            return cursor.rowcount > 0

    def has_valid_consent(
        self,
        *,
        subject_id: str,
        purpose: str,
        now: datetime | None = None,
    ) -> bool:
        self.initialize()
        ref_now = now or _utc_now()
        with self._connect() as conn:
            rows = conn.execute(
                """
                SELECT expires_at, withdrawn_at
                FROM consent_records
                WHERE subject_id = ? AND purpose = ?
                ORDER BY id DESC
                """,
                (subject_id, purpose),
            ).fetchall()
        for row in rows:
            if row["withdrawn_at"] is not None:
                continue
            try:
                if _parse_iso_utc(row["expires_at"]) > ref_now:
                    return True
            except Exception:
                continue
        return False


class PostgresClaimRepositoryScaffold(ClaimRepository):
    """Scaffold adapter activated when ``DATABASE_URL`` points to PostgreSQL."""

    def __init__(self, database_url: str) -> None:
        self.database_url = database_url

    def _not_ready(self) -> None:
        raise NotImplementedError(
            "PostgreSQL repository scaffold requires 'psycopg[binary]' "
            "(see requirements-prod.txt) and a live DATABASE_URL connection."
        )

    def initialize(self) -> None:
        self._not_ready()

    def list_claims(self, **kwargs: Any) -> dict[str, Any]:
        self._not_ready()
        return {}

    def get_claim_summary(self, claim_id: str) -> dict[str, Any] | None:
        self._not_ready()
        return None

    def record_consent(self, **kwargs: Any) -> None:
        self._not_ready()

    def withdraw_consent(self, **kwargs: Any) -> bool:
        self._not_ready()
        return False

    def has_valid_consent(self, **kwargs: Any) -> bool:
        self._not_ready()
        return False


def build_repository(db_path: str | Path) -> ClaimRepository:
    """Return PostgreSQL scaffold when ``DATABASE_URL`` is postgres, else SQLite."""
    database_url = os.getenv("DATABASE_URL", "").strip()
    if database_url.lower().startswith(("postgres://", "postgresql://")):
        return PostgresClaimRepositoryScaffold(database_url)
    repo = SQLiteConsentAndReadRepository(db_path)
    repo.initialize()
    return repo


__all__ = [
    "ClaimRepository",
    "PostgresClaimRepositoryScaffold",
    "SQLiteConsentAndReadRepository",
    "build_repository",
    "redact_phi_text",
]
