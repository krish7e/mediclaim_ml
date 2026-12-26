"""Stage 10 monitoring utilities for MediClaim.

This module provides three lightweight, dependency-minimal monitoring tools:

* Population Stability Index (PSI) drift detection between a reference feature
  distribution (typically training rows) and recent live inference rows.
* Rolling human override rates computed from the Stage 9 prototype SQLite
  ``reviewer_overrides`` table, split by GREEN / AMBER / RED HITL lane.
* Rolling Expected Calibration Error (ECE) once delayed ground-truth claim
  outcomes arrive in SQLite.

The monitoring helpers are read-only with respect to production artifacts.
The only write helper is :func:`record_claim_outcome`, which writes delayed
outcomes into the local prototype SQLite database for monitoring demos.
"""

from __future__ import annotations

import json
import math
import sqlite3
from collections.abc import Mapping, Sequence
from datetime import datetime, timedelta, timezone
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd

from mediclaim_ml.calibrate_explain import DEFAULT_ECE_BINS, compute_ece
from mediclaim_ml.features import NUMERIC_FEATURES

# ---------------------------------------------------------------------------
# Constants
# ---------------------------------------------------------------------------
PSI_MODERATE_THRESHOLD = 0.10
PSI_MAJOR_THRESHOLD = 0.25
PSI_EPSILON = 1e-6
DEFAULT_PSI_BINS = 10

LANES = ("GREEN", "AMBER", "RED")
LANE_FULL_NAMES = {
    "GREEN": "GREEN_FAST_TRACK",
    "AMBER": "AMBER_CODER_QUEUE",
    "RED": "RED_CLINICIAN_REVIEW",
}
_LANE_ALIASES = {
    "GREEN": "GREEN",
    "GREEN_FAST_TRACK": "GREEN",
    "FAST_TRACK": "GREEN",
    "AMBER": "AMBER",
    "AMBER_CODER_QUEUE": "AMBER",
    "CODER_QUEUE": "AMBER",
    "RED": "RED",
    "RED_CLINICIAN_REVIEW": "RED",
    "CLINICIAN_REVIEW": "RED",
}

_DRIFT_LEVEL_STABLE = "stable"
_DRIFT_LEVEL_MODERATE = "moderate_drift"
_DRIFT_LEVEL_MAJOR = "major_drift"

_OUTCOME_TABLE_CANDIDATES = (
    "claim_outcomes",
    "outcomes",
    "delayed_outcomes",
    "ground_truth_outcomes",
)
_OUTCOME_LABEL_COLUMNS = (
    "denied_or_queried",
    "outcome",
    "label",
    "y_true",
    "actual_outcome",
    "actual",
)
_OUTCOME_TIME_COLUMNS = (
    "outcome_at",
    "resolved_at",
    "recorded_at",
    "created_at",
)
_POSITIVE_OUTCOME_TOKENS = {
    "1",
    "true",
    "yes",
    "y",
    "denied",
    "deny",
    "queried",
    "query",
    "denied_or_queried",
    "rejected",
    "reject",
    "adverse",
}
_NEGATIVE_OUTCOME_TOKENS = {
    "0",
    "false",
    "no",
    "n",
    "approved",
    "approve",
    "clean",
    "paid",
    "settled",
    "accepted",
}


# ---------------------------------------------------------------------------
# PSI drift detection
# ---------------------------------------------------------------------------
def _finite_array(values: Any, *, name: str) -> np.ndarray:
    try:
        array = np.asarray(values, dtype="float64").reshape(-1)
    except (TypeError, ValueError) as exc:
        raise ValueError(f"{name} must be numeric array-like values.") from exc
    array = array[np.isfinite(array)]
    if array.size == 0:
        raise ValueError(
            f"{name} must contain at least one finite numeric value."
        )
    return array


def _validate_bins(bins: Any) -> int:
    if isinstance(bins, bool) or not isinstance(bins, (int, np.integer)):
        raise ValueError("bins must be a positive integer.")
    value = int(bins)
    if value < 1:
        raise ValueError("bins must be >= 1.")
    return value


def _psi_from_proportions(
    reference_props: np.ndarray,
    current_props: np.ndarray,
    *,
    epsilon: float = PSI_EPSILON,
) -> float:
    p = np.asarray(reference_props, dtype="float64")
    q = np.asarray(current_props, dtype="float64")
    p_safe = np.where(p > 0.0, p, epsilon)
    q_safe = np.where(q > 0.0, q, epsilon)
    contributions = (p_safe - q_safe) * np.log(p_safe / q_safe)
    psi_value = float(np.sum(contributions))
    if not math.isfinite(psi_value):
        return 0.0
    return float(max(0.0, psi_value))


def _exact_category_psi(
    reference: np.ndarray,
    current: np.ndarray,
    categories: np.ndarray,
    *,
    epsilon: float,
) -> float:
    category_list = list(categories)
    category_index = {float(value): position for position, value in enumerate(category_list)}
    other_index = len(category_list)
    bin_count = other_index + 1

    ref_bins = np.asarray(
        [category_index.get(float(value), other_index) for value in reference],
        dtype="int64",
    )
    cur_bins = np.asarray(
        [category_index.get(float(value), other_index) for value in current],
        dtype="int64",
    )
    p = np.bincount(ref_bins, minlength=bin_count).astype("float64") / reference.size
    q = np.bincount(cur_bins, minlength=bin_count).astype("float64") / current.size
    return _psi_from_proportions(p, q, epsilon=epsilon)


def compute_psi(
    reference: Any,
    current: Any,
    bins: int = DEFAULT_PSI_BINS,
    *,
    n_bins: int | None = None,
    epsilon: float = PSI_EPSILON,
) -> float:
    """Compute Population Stability Index using reference quantile bins.

    Quantile edges are derived only from ``reference`` and then reused to bin
    ``current``, so a shifted live distribution cannot move its own bins.  A
    non-negative finite PSI is returned.  Non-finite values (e.g. NaN missing
    markers) are ignored.  Degenerate reference features with at most two
    unique values fall back to exact-value + "other" bins.
    """

    bin_count = _validate_bins(bins if n_bins is None else n_bins)
    eps = float(epsilon)
    if not math.isfinite(eps) or eps <= 0.0:
        raise ValueError("epsilon must be a positive finite number.")

    ref = _finite_array(reference, name="reference")
    cur = _finite_array(current, name="current")
    unique_ref = np.unique(ref)

    quantile_levels = np.linspace(0.0, 1.0, bin_count + 1)
    edges = np.unique(np.quantile(ref, quantile_levels))

    # Continuous reference features use quantile boundaries.  Degenerate or
    # binary features use exact-value categories plus an "other" bucket so a
    # shifted live distribution is still flagged.
    if edges.size <= 2 or unique_ref.size <= 2:
        return _exact_category_psi(
            ref, cur, unique_ref, epsilon=eps
        )

    interior_edges = edges[1:-1]
    effective_bins = len(interior_edges) + 1
    ref_bins = np.searchsorted(interior_edges, ref, side="left")
    cur_bins = np.searchsorted(interior_edges, cur, side="left")
    p = np.bincount(ref_bins, minlength=effective_bins).astype("float64") / ref.size
    q = np.bincount(cur_bins, minlength=effective_bins).astype("float64") / cur.size
    return _psi_from_proportions(p, q, epsilon=eps)


population_stability_index = compute_psi
psi = compute_psi


def classify_psi(psi_value: float) -> str:
    """Classify a PSI value into stable, moderate drift, or major drift."""

    try:
        value = float(psi_value)
    except (TypeError, ValueError) as exc:
        raise ValueError("psi_value must be numeric.") from exc
    if not math.isfinite(value):
        raise ValueError("psi_value must be finite.")
    if value < 0.0:
        raise ValueError("psi_value must be non-negative.")
    if value > PSI_MAJOR_THRESHOLD:
        return _DRIFT_LEVEL_MAJOR
    if value > PSI_MODERATE_THRESHOLD:
        return _DRIFT_LEVEL_MODERATE
    return _DRIFT_LEVEL_STABLE


def _select_psi_features(
    reference_df: pd.DataFrame,
    current_df: pd.DataFrame,
    features: Sequence[str] | None,
) -> list[str]:
    if features is not None:
        selected = [str(feature) for feature in features]
        missing_ref = [name for name in selected if name not in reference_df.columns]
        missing_cur = [name for name in selected if name not in current_df.columns]
        if missing_ref or missing_cur:
            raise ValueError(
                "Requested PSI feature(s) missing from frames: "
                f"reference={missing_ref}, current={missing_cur}."
            )
        return selected

    common = [
        column
        for column in reference_df.columns
        if column in current_df.columns
        and pd.api.types.is_numeric_dtype(reference_df[column])
        and pd.api.types.is_numeric_dtype(current_df[column])
    ]
    preferred = [name for name in NUMERIC_FEATURES if name in common]
    if preferred:
        return preferred

    excluded = {
        "is_denied_or_queried",
        "target",
        "label",
        "y_true",
        "outcome",
        "denied_or_queried",
    }
    return [
        column
        for column in common
        if column not in excluded
        and not str(column).lower().endswith(("_id", "_at", "_date", "_timestamp"))
    ]


def compute_psi_report(
    reference: pd.DataFrame | Mapping[str, Any],
    current: pd.DataFrame | Mapping[str, Any],
    *,
    features: Sequence[str] | None = None,
    bins: int = DEFAULT_PSI_BINS,
    n_bins: int | None = None,
    epsilon: float = PSI_EPSILON,
) -> dict[str, Any]:
    """Compute per-feature PSI and drift warnings for reference vs live rows."""

    bin_count = _validate_bins(bins if n_bins is None else n_bins)
    if isinstance(reference, pd.DataFrame) and isinstance(current, pd.DataFrame):
        selected = _select_psi_features(reference, current, features)
        get_ref = lambda name: reference[name].to_numpy()  # noqa: E731
        get_cur = lambda name: current[name].to_numpy()  # noqa: E731
    elif isinstance(reference, Mapping) and isinstance(current, Mapping):
        if features is not None:
            selected = [str(feature) for feature in features]
        else:
            selected = [str(key) for key in reference.keys() if key in current]
        missing = [
            name for name in selected if name not in reference or name not in current
        ]
        if missing:
            raise ValueError(f"Requested PSI feature(s) missing: {missing}.")
        get_ref = lambda name: reference[name]  # noqa: E731
        get_cur = lambda name: current[name]  # noqa: E731
    else:
        raise TypeError(
            "reference and current must both be pandas DataFrames or mappings."
        )

    if not selected:
        raise ValueError("No numeric features are available for PSI monitoring.")

    details: dict[str, dict[str, Any]] = {}
    psi_by_feature: dict[str, float] = {}
    warnings: list[str] = []

    for feature in selected:
        value = compute_psi(
            get_ref(feature),
            get_cur(feature),
            bin_count,
            epsilon=epsilon,
        )
        level = classify_psi(value)
        moderate = bool(value > PSI_MODERATE_THRESHOLD)
        major = bool(value > PSI_MAJOR_THRESHOLD)
        psi_by_feature[feature] = value
        details[feature] = {
            "feature": feature,
            "psi": value,
            "drift_level": level,
            "severity": level,
            "moderate_drift": moderate,
            "major_drift": major,
            "drift_warning": moderate,
            "major_drift_warning": major,
        }
        if major:
            warnings.append(
                f"MAJOR DRIFT: feature {feature!r} PSI={value:.4f} exceeds "
                f"major threshold {PSI_MAJOR_THRESHOLD:.2f}."
            )
        elif moderate:
            warnings.append(
                f"MODERATE DRIFT: feature {feature!r} PSI={value:.4f} exceeds "
                f"moderate threshold {PSI_MODERATE_THRESHOLD:.2f}."
            )

    any_major = any(item["major_drift"] for item in details.values())
    any_moderate = any(item["moderate_drift"] for item in details.values())
    if any_major:
        overall_level = _DRIFT_LEVEL_MAJOR
        overall_status = "MAJOR_DRIFT"
    elif any_moderate:
        overall_level = _DRIFT_LEVEL_MODERATE
        overall_status = "MODERATE_DRIFT"
    else:
        overall_level = _DRIFT_LEVEL_STABLE
        overall_status = "STABLE"

    max_feature = max(psi_by_feature, key=lambda name: psi_by_feature[name])
    return {
        "features": details,
        "per_feature": psi_by_feature,
        "psi_by_feature": psi_by_feature,
        "features_checked": list(selected),
        "feature_count": len(selected),
        "max_psi": float(psi_by_feature[max_feature]),
        "max_psi_feature": max_feature,
        "drift_level": overall_level,
        "status": overall_status,
        "any_drift": bool(any_moderate),
        "any_moderate_drift": bool(any_moderate),
        "any_major_drift": bool(any_major),
        "drift_warning": bool(any_moderate),
        "major_drift_warning": bool(any_major),
        "has_drift_warning": bool(any_moderate),
        "has_major_drift": bool(any_major),
        "warnings": warnings,
        "drift_warnings": warnings,
        "primary_warning": warnings[0] if warnings else None,
        "warning": warnings[0] if warnings else None,
        "thresholds": {
            "moderate": PSI_MODERATE_THRESHOLD,
            "major": PSI_MAJOR_THRESHOLD,
        },
        "bins": bin_count,
    }


compute_drift_report = compute_psi_report
monitor_drift = compute_psi_report


def compute_feature_psi(
    reference: pd.DataFrame | Mapping[str, Any],
    current: pd.DataFrame | Mapping[str, Any],
    *,
    features: Sequence[str] | None = None,
    bins: int = DEFAULT_PSI_BINS,
) -> dict[str, float]:
    """Return a compact ``{feature: psi}`` mapping."""

    report = compute_psi_report(
        reference, current, features=features, bins=bins
    )
    return dict(report["psi_by_feature"])


# ---------------------------------------------------------------------------
# SQLite helpers
# ---------------------------------------------------------------------------
def _safe_connect(db_path: str | Path | sqlite3.Connection) -> sqlite3.Connection | None:
    if isinstance(db_path, sqlite3.Connection):
        return db_path
    path = Path(db_path)
    if not path.is_file():
        return None
    connection = sqlite3.connect(str(path), timeout=30.0)
    connection.row_factory = sqlite3.Row
    return connection


def _table_exists(connection: sqlite3.Connection, table_name: str) -> bool:
    row = connection.execute(
        "SELECT name FROM sqlite_master WHERE type = 'table' AND name = ?",
        (table_name,),
    ).fetchone()
    return row is not None


def _table_columns(connection: sqlite3.Connection, table_name: str) -> list[str]:
    try:
        rows = connection.execute(f'PRAGMA table_info("{table_name}")').fetchall()
    except sqlite3.Error:
        return []
    columns: list[str] = []
    for row in rows:
        try:
            columns.append(str(row["name"]))
        except (IndexError, KeyError, TypeError):
            columns.append(str(row[1]))
    return columns


def _parse_timestamp(value: Any) -> datetime | None:
    if value is None:
        return None
    if isinstance(value, datetime):
        parsed = value
    else:
        text = str(value).strip()
        if not text:
            return None
        if text.endswith(("Z", "z")):
            text = f"{text[:-1]}+00:00"
        try:
            parsed = datetime.fromisoformat(text)
        except ValueError:
            return None
    if parsed.tzinfo is None or parsed.utcoffset() is None:
        parsed = parsed.replace(tzinfo=timezone.utc)
    return parsed.astimezone(timezone.utc)


def _now_utc(now: datetime | None) -> datetime:
    if now is None:
        return datetime.now(timezone.utc)
    if now.tzinfo is None or now.utcoffset() is None:
        return now.replace(tzinfo=timezone.utc)
    return now.astimezone(timezone.utc)


def _iso_utc(value: datetime) -> str:
    return value.astimezone(timezone.utc).isoformat().replace("+00:00", "Z")


def _time_filter_bounds(
    *,
    since: str | datetime | None,
    lookback_days: float | None,
    now: datetime | None,
) -> tuple[datetime | None, datetime | None]:
    since_dt = _parse_timestamp(since) if since is not None else None
    reference_now = _now_utc(now)
    cutoff: datetime | None = since_dt
    if lookback_days is not None:
        try:
            days = float(lookback_days)
        except (TypeError, ValueError) as exc:
            raise ValueError("lookback_days must be numeric.") from exc
        if not math.isfinite(days) or days < 0.0:
            raise ValueError("lookback_days must be a non-negative finite number.")
        lookback_cutoff = reference_now - timedelta(days=days)
        cutoff = (
            max(cutoff, lookback_cutoff) if cutoff is not None else lookback_cutoff
        )
    return cutoff, reference_now


def _within_time_filter(
    timestamp: Any,
    cutoff: datetime | None,
) -> bool:
    if cutoff is None:
        return True
    parsed = _parse_timestamp(timestamp)
    if parsed is None:
        return False
    return parsed >= cutoff


def _validate_window(window: int | None) -> int | None:
    if window is None:
        return None
    if isinstance(window, bool) or not isinstance(window, (int, np.integer)):
        raise ValueError("window must be a positive integer or None.")
    value = int(window)
    if value < 1:
        raise ValueError("window must be >= 1.")
    return value


# ---------------------------------------------------------------------------
# Human override-rate monitoring
# ---------------------------------------------------------------------------
def normalize_lane(value: Any) -> str:
    """Normalize a HITL lane name to GREEN, AMBER, RED, or UNKNOWN."""

    if value is None:
        return "UNKNOWN"
    text = str(value).strip().upper().replace(" ", "_").replace("-", "_")
    return _LANE_ALIASES.get(text, "UNKNOWN")


def _overridden_codes_present(value: Any) -> bool:
    if value is None:
        return False
    if isinstance(value, (list, tuple, set, dict)):
        return len(value) > 0
    if isinstance(value, (bytes, bytearray)):
        value = value.decode("utf-8", errors="ignore")
    if isinstance(value, str):
        text = value.strip()
        if not text or text.lower() in {"[]", "{}", "null", "none"}:
            return False
        try:
            parsed = json.loads(text)
        except (json.JSONDecodeError, TypeError):
            return bool(text)
        if isinstance(parsed, (list, tuple, dict, set)):
            return len(parsed) > 0
        return bool(parsed)
    return bool(value)


def _reviewer_override_rows(
    db_path: str | Path | sqlite3.Connection,
) -> list[dict[str, Any]]:
    connection = _safe_connect(db_path)
    if connection is None:
        return []
    owns_connection = not isinstance(db_path, sqlite3.Connection)
    try:
        if not _table_exists(connection, "reviewer_overrides"):
            return []
        columns = _table_columns(connection, "reviewer_overrides")
        order_parts = []
        if "created_at" in columns:
            order_parts.append("created_at ASC")
        if "id" in columns:
            order_parts.append("id ASC")
        order_clause = f" ORDER BY {', '.join(order_parts)}" if order_parts else ""
        rows = connection.execute(
            f"SELECT * FROM reviewer_overrides{order_clause}"
        ).fetchall()
        return [dict(row) for row in rows]
    except sqlite3.Error:
        return []
    finally:
        if owns_connection:
            connection.close()


def _review_is_override(row: Mapping[str, Any]) -> tuple[bool, bool, bool]:
    final_decision = row.get("final_decision", row.get("decision"))
    ai_signal = row.get("ai_signal", row.get("ai_decision"))
    decision_changed = False
    if final_decision is not None and ai_signal is not None:
        decision_changed = (
            str(final_decision).strip().upper()
            != str(ai_signal).strip().upper()
        )
    codes_overridden = _overridden_codes_present(row.get("overridden_codes"))
    return bool(decision_changed or codes_overridden), bool(decision_changed), bool(codes_overridden)


def _summarize_reviews(rows: Sequence[Mapping[str, Any]]) -> dict[str, Any]:
    total = len(rows)
    override_count = 0
    decision_override_count = 0
    codes_override_count = 0
    for row in rows:
        is_override, decision_changed, codes_changed = _review_is_override(row)
        if is_override:
            override_count += 1
        if decision_changed:
            decision_override_count += 1
        if codes_changed:
            codes_override_count += 1
    return {
        "total_reviews": total,
        "n_reviews": total,
        "review_count": total,
        "override_count": override_count,
        "n_overrides": override_count,
        "override_rate": float(override_count / total) if total else 0.0,
        "decision_override_count": decision_override_count,
        "codes_override_count": codes_override_count,
    }


def compute_rolling_override_rate(
    db_path: str | Path | sqlite3.Connection,
    *,
    window: int | None = 100,
    lane: str | None = None,
    since: str | datetime | None = None,
    lookback_days: float | None = None,
    now: datetime | None = None,
) -> dict[str, Any]:
    """Compute rolling human override rates from ``reviewer_overrides``.

    Rows are ordered chronologically (``created_at`` then ``id``).  Optional
    time filters are applied first, then the latest ``window`` rows are kept.
    A review counts as an override when the human final decision differs from
    the AI signal or when the reviewer supplied overridden codes.
    """

    resolved_window = _validate_window(window)
    cutoff, _ = _time_filter_bounds(
        since=since, lookback_days=lookback_days, now=now
    )
    row_limit = _validate_window_or_none_for_lane(lane)

    rows = _reviewer_override_rows(db_path)
    if cutoff is not None:
        rows = [
            row
            for row in rows
            if _within_time_filter(row.get("created_at"), cutoff)
        ]
    if row_limit is not None:
        rows = [
            row
            for row in rows
            if normalize_lane(row.get("hitl_lane")) == row_limit
        ]
    if resolved_window is not None and len(rows) > resolved_window:
        rows = rows[-resolved_window:]

    overall = _summarize_reviews(rows)
    by_lane: dict[str, dict[str, Any]] = {}
    lane_names = list(LANES)
    observed_unknown = any(
        normalize_lane(row.get("hitl_lane")) == "UNKNOWN" for row in rows
    )
    if observed_unknown:
        lane_names.append("UNKNOWN")

    for lane_name in lane_names:
        lane_rows = [
            row
            for row in rows
            if normalize_lane(row.get("hitl_lane")) == lane_name
        ]
        summary = _summarize_reviews(lane_rows)
        summary["lane"] = lane_name
        summary["hitl_lane"] = (
            LANE_FULL_NAMES.get(lane_name, "UNKNOWN")
        )
        by_lane[lane_name] = summary

    return {
        "window": resolved_window,
        "lane_filter": row_limit,
        "since": _iso_utc(cutoff) if cutoff is not None else None,
        "total_reviews": overall["total_reviews"],
        "n_reviews": overall["total_reviews"],
        "override_count": overall["override_count"],
        "override_rate": overall["override_rate"],
        "overall": overall,
        "by_lane": by_lane,
        "lanes": by_lane,
        "green_override_rate": by_lane["GREEN"]["override_rate"],
        "amber_override_rate": by_lane["AMBER"]["override_rate"],
        "red_override_rate": by_lane["RED"]["override_rate"],
    }


def _validate_window_or_none_for_lane(lane: str | None) -> str | None:
    if lane is None:
        return None
    normalized = normalize_lane(lane)
    if normalized == "UNKNOWN":
        raise ValueError(
            "lane must be one of GREEN, AMBER, or RED (or a full HITL lane name)."
        )
    return normalized


compute_rolling_override_rates = compute_rolling_override_rate
rolling_override_rate = compute_rolling_override_rate
compute_override_rates = compute_rolling_override_rate


def compute_override_rate(
    db_path: str | Path | sqlite3.Connection,
    *,
    window: int | None = 100,
    lane: str | None = None,
    since: str | datetime | None = None,
    lookback_days: float | None = None,
    now: datetime | None = None,
) -> float:
    """Return only the overall rolling override rate as a float."""

    report = compute_rolling_override_rate(
        db_path,
        window=window,
        lane=lane,
        since=since,
        lookback_days=lookback_days,
        now=now,
    )
    return float(report["override_rate"])


# ---------------------------------------------------------------------------
# Delayed outcome recording and rolling ECE
# ---------------------------------------------------------------------------
def _parse_outcome_label(value: Any) -> int:
    if isinstance(value, (bool, np.bool_)):
        return int(bool(value))
    if isinstance(value, (int, np.integer)):
        if int(value) in (0, 1):
            return int(value)
        raise ValueError("outcome must be binary (0/1) or a recognized outcome label.")
    if isinstance(value, (float, np.floating)):
        number = float(value)
        if number in (0.0, 1.0):
            return int(number)
        raise ValueError("outcome must be binary (0/1) or a recognized outcome label.")
    if isinstance(value, str):
        token = value.strip().lower().replace(" ", "_").replace("-", "_")
        if token in _POSITIVE_OUTCOME_TOKENS:
            return 1
        if token in _NEGATIVE_OUTCOME_TOKENS:
            return 0
    raise ValueError(
        "outcome must be binary (0/1) or one of: "
        "denied/queried/approved/paid."
    )


def _ensure_outcomes_table(connection: sqlite3.Connection) -> None:
    connection.executescript(
        """
        CREATE TABLE IF NOT EXISTS claim_outcomes (
            claim_id TEXT PRIMARY KEY,
            denied_or_queried INTEGER NOT NULL,
            outcome_at TEXT NOT NULL,
            recorded_at TEXT NOT NULL
        );
        """
    )


def record_claim_outcome(
    db_path: str | Path,
    claim_id: str,
    outcome: Any,
    *,
    outcome_at: str | datetime | None = None,
) -> dict[str, Any]:
    """Record/upsert a delayed ground-truth outcome for rolling ECE monitoring.

    ``outcome`` may be 0/1, True/False, or labels such as ``denied``,
    ``queried``, ``approved``, or ``paid``.
    """

    if not isinstance(claim_id, str) or not claim_id.strip():
        raise ValueError("claim_id must be a non-empty string.")
    label = _parse_outcome_label(outcome)
    timestamp = _parse_timestamp(outcome_at) if outcome_at is not None else None
    if outcome_at is not None and timestamp is None:
        raise ValueError("outcome_at must be a valid ISO-8601 timestamp.")
    if timestamp is None:
        timestamp = datetime.now(timezone.utc)
    recorded_at = datetime.now(timezone.utc)
    path = Path(db_path)
    path.parent.mkdir(parents=True, exist_ok=True)
    connection = sqlite3.connect(str(path), timeout=30.0)
    try:
        _ensure_outcomes_table(connection)
        connection.execute(
            """
            INSERT INTO claim_outcomes (
                claim_id, denied_or_queried, outcome_at, recorded_at
            ) VALUES (?, ?, ?, ?)
            ON CONFLICT(claim_id) DO UPDATE SET
                denied_or_queried = excluded.denied_or_queried,
                outcome_at = excluded.outcome_at,
                recorded_at = excluded.recorded_at
            """,
            (
                claim_id.strip(),
                int(label),
                _iso_utc(timestamp),
                _iso_utc(recorded_at),
            ),
        )
        connection.commit()
    finally:
        connection.close()
    return {
        "claim_id": claim_id.strip(),
        "denied_or_queried": int(label),
        "outcome_at": _iso_utc(timestamp),
        "recorded_at": _iso_utc(recorded_at),
    }


record_outcome = record_claim_outcome


def compute_rolling_ece_from_predictions(
    y_true: Sequence[Any] | np.ndarray,
    probs: Sequence[float] | np.ndarray,
    *,
    window: int | None = None,
    n_bins: int = DEFAULT_ECE_BINS,
) -> dict[str, Any]:
    """Compute rolling ECE/Brier/log-loss over the latest prediction window."""

    resolved_window = _validate_window(window)
    y = np.asarray(y_true, dtype="float64").reshape(-1)
    p = np.asarray(probs, dtype="float64").reshape(-1)
    if y.shape[0] != p.shape[0]:
        raise ValueError("y_true and probs must have the same length.")
    if y.size > 0 and (not np.all(np.isfinite(y)) or not np.all(np.isfinite(p))):
        raise ValueError("y_true and probs must contain only finite values.")
    if y.size > 0:
        if not np.all((y == 0.0) | (y == 1.0)):
            raise ValueError("y_true must contain binary labels (0/1).")
        if np.any(p < 0.0) or np.any(p > 1.0):
            raise ValueError("probs must lie within [0, 1].")
    if resolved_window is not None and y.size > resolved_window:
        y = y[-resolved_window:]
        p = p[-resolved_window:]

    n_samples = int(y.size)
    if n_samples == 0:
        return {
            "ece": None,
            "expected_calibration_error": None,
            "rolling_ece": None,
            "brier_score": None,
            "log_loss": None,
            "positive_rate": None,
            "n_samples": 0,
            "window": resolved_window,
            "n_bins": int(n_bins),
            "insufficient_data": True,
            "status": "insufficient_data",
        }

    ece = compute_ece(y, p, n_bins=n_bins)
    p_clipped = np.clip(p, 1e-6, 1.0 - 1e-6)
    brier = float(np.mean((y - p) ** 2))
    log_loss_value = float(
        -np.mean(y * np.log(p_clipped) + (1.0 - y) * np.log(1.0 - p_clipped))
    )
    return {
        "ece": float(ece),
        "expected_calibration_error": float(ece),
        "rolling_ece": float(ece),
        "brier_score": brier,
        "log_loss": log_loss_value,
        "positive_rate": float(np.mean(y)),
        "n_samples": n_samples,
        "window": resolved_window,
        "n_bins": int(n_bins),
        "insufficient_data": False,
        "status": "ok",
    }


def _pick_first(columns: Sequence[str], candidates: Sequence[str]) -> str | None:
    column_set = set(columns)
    for candidate in candidates:
        if candidate in column_set:
            return candidate
    return None


def _load_joined_outcomes(
    db_path: str | Path | sqlite3.Connection,
) -> list[dict[str, Any]]:
    connection = _safe_connect(db_path)
    if connection is None:
        return []
    owns_connection = not isinstance(db_path, sqlite3.Connection)
    try:
        if not _table_exists(connection, "claims"):
            return []
        outcome_table = next(
            (
                name
                for name in _OUTCOME_TABLE_CANDIDATES
                if _table_exists(connection, name)
            ),
            None,
        )
        if outcome_table is None:
            return []

        outcome_columns = _table_columns(connection, outcome_table)
        label_column = _pick_first(outcome_columns, _OUTCOME_LABEL_COLUMNS)
        time_column = _pick_first(outcome_columns, _OUTCOME_TIME_COLUMNS)
        if "claim_id" not in outcome_columns or label_column is None:
            return []

        select_parts = ["claim_id", f'"{label_column}" AS outcome_label']
        if time_column is not None:
            select_parts.append(f'"{time_column}" AS outcome_ts')
        else:
            select_parts.append("NULL AS outcome_ts")
        outcome_rows = connection.execute(
            f"SELECT {', '.join(select_parts)} FROM \"{outcome_table}\""
        ).fetchall()
        outcomes: dict[str, dict[str, Any]] = {}
        for row in outcome_rows:
            claim_id = row["claim_id"]
            if claim_id is None:
                continue
            outcomes[str(claim_id)] = {
                "label": row["outcome_label"],
                "outcome_ts": row["outcome_ts"],
            }
        if not outcomes:
            return []

        claim_columns = _table_columns(connection, "claims")
        if "claim_id" not in claim_columns or "adjudication_json" not in claim_columns:
            return []
        # Prefer reviewed_at/updated_at/created_at as fallback ordering times.
        selected_claim_columns = ["claim_id", "adjudication_json"]
        for candidate in ("created_at", "updated_at", "reviewed_at"):
            if candidate in claim_columns:
                selected_claim_columns.append(candidate)
        claim_rows = connection.execute(
            f"SELECT {', '.join(selected_claim_columns)} FROM claims"
        ).fetchall()

        joined: list[dict[str, Any]] = []
        for row in claim_rows:
            claim_id = str(row["claim_id"])
            outcome = outcomes.get(claim_id)
            if outcome is None:
                continue
            try:
                adjudication = json.loads(row["adjudication_json"]) or {}
            except (TypeError, json.JSONDecodeError):
                adjudication = {}
            ml_risk = adjudication.get("ml_risk") or {}
            probability = ml_risk.get("calibrated_denial_risk")
            if probability is None:
                probability = adjudication.get("calibrated_denial_risk")
            try:
                probability_value = float(probability)
            except (TypeError, ValueError):
                continue
            if not math.isfinite(probability_value) or not 0.0 <= probability_value <= 1.0:
                continue
            try:
                label = _parse_outcome_label(outcome["label"])
            except ValueError:
                continue
            fallback_time = (
                row["reviewed_at"]
                if "reviewed_at" in row.keys() and row["reviewed_at"]
                else row["updated_at"]
                if "updated_at" in row.keys() and row["updated_at"]
                else row["created_at"]
                if "created_at" in row.keys()
                else None
            )
            event_ts = outcome.get("outcome_ts") or fallback_time
            joined.append(
                {
                    "claim_id": claim_id,
                    "probability": probability_value,
                    "label": label,
                    "timestamp": event_ts,
                    "hitl_lane": adjudication.get("hitl_lane"),
                }
            )
        joined.sort(
            key=lambda item: (
                _parse_timestamp(item.get("timestamp"))
                or datetime.min.replace(tzinfo=timezone.utc),
                item["claim_id"],
            )
        )
        return joined
    except sqlite3.Error:
        return []
    finally:
        if owns_connection:
            connection.close()


def _records_to_predictions(
    records: pd.DataFrame | Sequence[Mapping[str, Any]],
) -> tuple[list[float], list[float], list[Any]]:
    if isinstance(records, pd.DataFrame):
        rows = records.to_dict(orient="records")
        columns = list(records.columns)
    else:
        rows = [dict(row) for row in records]
        columns = list(rows[0].keys()) if rows else []
    probability_columns = (
        "calibrated_denial_risk",
        "predicted_risk",
        "calibrated_probability",
        "risk",
        "probability",
        "prob",
    )
    label_columns = (
        "denied_or_queried",
        "outcome",
        "y_true",
        "label",
        "actual_outcome",
        "actual",
    )
    prob_col = _pick_first(columns, probability_columns)
    label_col = _pick_first(columns, label_columns)
    time_col = _pick_first(
        columns,
        ("outcome_at", "created_at", "timestamp", "reviewed_at", "updated_at"),
    )
    if prob_col is None or label_col is None:
        raise ValueError(
            "Records must include a probability column and an outcome/label column."
        )
    probs: list[float] = []
    labels: list[float] = []
    timestamps: list[Any] = []
    for row in rows:
        try:
            probability = float(row[prob_col])
            label = _parse_outcome_label(row[label_col])
        except (TypeError, ValueError):
            continue
        if not math.isfinite(probability) or not 0.0 <= probability <= 1.0:
            continue
        probs.append(probability)
        labels.append(float(label))
        timestamps.append(row.get(time_col) if time_col else None)
    if any(ts is not None for ts in timestamps):
        order = sorted(
            range(len(timestamps)),
            key=lambda index: (
                _parse_timestamp(timestamps[index])
                or datetime.min.replace(tzinfo=timezone.utc),
                index,
            ),
        )
        probs = [probs[index] for index in order]
        labels = [labels[index] for index in order]
    return labels, probs, timestamps


def compute_rolling_ece(
    source: Any,
    probs: Any = None,
    *,
    window: int | None = 200,
    n_bins: int = DEFAULT_ECE_BINS,
    since: str | datetime | None = None,
    lookback_days: float | None = None,
    now: datetime | None = None,
    lane: str | None = None,
) -> dict[str, Any]:
    """Compute rolling ECE from delayed SQLite outcomes or prediction records.

    ``compute_rolling_ece(db_path, window=200)`` joins Stage 9 ``claims`` with
    delayed outcomes in ``claim_outcomes`` (or compatible outcome table).
    Passing two array-likes ``compute_rolling_ece(y_true, probs)`` delegates to
    :func:`compute_rolling_ece_from_predictions`.
    """

    if probs is not None:
        return compute_rolling_ece_from_predictions(
            source, probs, window=window, n_bins=n_bins
        )

    resolved_window = _validate_window(window)
    lane_filter = _validate_window_or_none_for_lane(lane)
    cutoff, _ = _time_filter_bounds(
        since=since, lookback_days=lookback_days, now=now
    )

    if isinstance(source, (str, Path)) or isinstance(source, sqlite3.Connection):
        rows = _load_joined_outcomes(source)
        total_with_outcomes = len(rows)
        if cutoff is not None:
            rows = [
                row
                for row in rows
                if _within_time_filter(row.get("timestamp"), cutoff)
            ]
        if lane_filter is not None:
            rows = [
                row
                for row in rows
                if normalize_lane(row.get("hitl_lane")) == lane_filter
            ]
        if resolved_window is not None and len(rows) > resolved_window:
            rows = rows[-resolved_window:]
        y_true = [row["label"] for row in rows]
        probabilities = [row["probability"] for row in rows]
        base = compute_rolling_ece_from_predictions(
            y_true,
            probabilities,
            window=None,
            n_bins=n_bins,
        )
        by_lane: dict[str, dict[str, Any]] = {}
        observed_lanes = sorted(
            {normalize_lane(row.get("hitl_lane")) for row in rows}
        )
        for lane_name in observed_lanes:
            lane_rows = [
                row
                for row in rows
                if normalize_lane(row.get("hitl_lane")) == lane_name
            ]
            lane_metrics = compute_rolling_ece_from_predictions(
                [row["label"] for row in lane_rows],
                [row["probability"] for row in lane_rows],
                window=None,
                n_bins=n_bins,
            )
            lane_metrics["lane"] = lane_name
            lane_metrics["hitl_lane"] = LANE_FULL_NAMES.get(
                lane_name, "UNKNOWN"
            )
            by_lane[lane_name] = lane_metrics
        base.update(
            {
                "window": resolved_window,
                "lane_filter": lane_filter,
                "since": _iso_utc(cutoff) if cutoff is not None else None,
                "total_claims_with_outcomes": total_with_outcomes,
                "rows_considered": len(rows),
                "by_lane": by_lane,
            }
        )
        return base

    if isinstance(source, pd.DataFrame) or (
        isinstance(source, Sequence) and not isinstance(source, (str, bytes, bytearray))
    ):
        y_true, probabilities, timestamps = _records_to_predictions(source)
        if cutoff is not None:
            kept = [
                index
                for index, timestamp in enumerate(timestamps)
                if _within_time_filter(timestamp, cutoff)
            ]
            y_true = [y_true[index] for index in kept]
            probabilities = [probabilities[index] for index in kept]
        result = compute_rolling_ece_from_predictions(
            y_true,
            probabilities,
            window=resolved_window,
            n_bins=n_bins,
        )
        result.update(
            {
                "lane_filter": lane_filter,
                "since": _iso_utc(cutoff) if cutoff is not None else None,
                "total_claims_with_outcomes": len(y_true),
            }
        )
        return result

    raise TypeError(
        "source must be a SQLite database path, prediction record DataFrame/list, "
        "or y_true array when probs is provided."
    )


rolling_ece = compute_rolling_ece


# ---------------------------------------------------------------------------
# Combined monitoring report
# ---------------------------------------------------------------------------
def build_monitoring_report(
    reference: pd.DataFrame | Mapping[str, Any],
    current: pd.DataFrame | Mapping[str, Any],
    *,
    db_path: str | Path | sqlite3.Connection | None = None,
    features: Sequence[str] | None = None,
    bins: int = DEFAULT_PSI_BINS,
    override_window: int | None = 100,
    ece_window: int | None = 200,
    n_bins: int = DEFAULT_ECE_BINS,
    since: str | datetime | None = None,
    lookback_days: float | None = None,
    now: datetime | None = None,
) -> dict[str, Any]:
    """Build a combined drift + override-rate + rolling-ECE report."""

    psi_report = compute_psi_report(
        reference, current, features=features, bins=bins
    )
    overrides = None
    ece = None
    if db_path is not None:
        overrides = compute_rolling_override_rate(
            db_path,
            window=override_window,
            since=since,
            lookback_days=lookback_days,
            now=now,
        )
        ece = compute_rolling_ece(
            db_path,
            window=ece_window,
            n_bins=n_bins,
            since=since,
            lookback_days=lookback_days,
            now=now,
        )
    return {
        "generated_at": _iso_utc(_now_utc(now)),
        "drift": psi_report,
        "psi": psi_report,
        "override_rates": overrides,
        "rolling_ece": ece,
        "alerts": {
            "drift_warning": bool(psi_report["drift_warning"]),
            "major_drift_warning": bool(psi_report["major_drift_warning"]),
            "warnings": list(psi_report["warnings"]),
        },
    }


# ---------------------------------------------------------------------------
# PSI self-check / CLI
# ---------------------------------------------------------------------------
def run_psi_self_check(
    *,
    seed: int = 42,
    n_samples: int = 2000,
    drift_shift: float = 2.5,
) -> dict[str, Any]:
    """Verify that a clearly shifted live distribution raises a drift warning.

    Uses realistic MediClaim numeric feature names.  A reference sample is
    drawn around standard prior-authorization values and a live sample is
    shifted materially (default: requested amounts shifted upward by 2.5
    standard deviations), which must produce ``PSI > 0.25`` and a major drift
    warning.
    """

    rng = np.random.default_rng(int(seed))
    reference = pd.DataFrame(
        {
            "requested_amount": rng.normal(60_000.0, 15_000.0, int(n_samples)),
            "room_rent_claimed": rng.normal(4_500.0, 800.0, int(n_samples)),
            "ocr_chars_per_page": rng.normal(950.0, 150.0, int(n_samples)),
        }
    )
    current = reference.copy()
    current["requested_amount"] = current["requested_amount"] + float(
        drift_shift
    ) * 15_000.0
    report = compute_psi_report(
        reference,
        current,
        features=["requested_amount", "room_rent_claimed", "ocr_chars_per_page"],
    )
    if not (
        report["any_major_drift"]
        and report["major_drift_warning"]
        and report["max_psi"] > PSI_MAJOR_THRESHOLD
    ):
        raise RuntimeError(
            "PSI self-check failed: expected major drift warning for shifted data."
        )
    return report


def main(argv: Sequence[str] | None = None) -> int:
    import argparse

    parser = argparse.ArgumentParser(
        description="MediClaim monitoring utilities (PSI drift self-check)."
    )
    parser.add_argument(
        "--self-check",
        action="store_true",
        help="Run the shifted-synthetic PSI drift self-check.",
    )
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--samples", type=int, default=2000)
    args = parser.parse_args(argv)

    report = run_psi_self_check(seed=args.seed, n_samples=args.samples)
    print(
        json.dumps(
            {
                "max_psi": report["max_psi"],
                "max_psi_feature": report["max_psi_feature"],
                "drift_level": report["drift_level"],
                "status": report["status"],
                "drift_warning": report["drift_warning"],
                "major_drift_warning": report["major_drift_warning"],
                "primary_warning": report["primary_warning"],
                "thresholds": report["thresholds"],
            },
            indent=2,
        )
    )
    return 0


__all__ = [
    "DEFAULT_PSI_BINS",
    "LANES",
    "LANE_FULL_NAMES",
    "PSI_EPSILON",
    "PSI_MAJOR_THRESHOLD",
    "PSI_MODERATE_THRESHOLD",
    "build_monitoring_report",
    "classify_psi",
    "compute_drift_report",
    "compute_feature_psi",
    "compute_override_rate",
    "compute_override_rates",
    "compute_psi",
    "compute_psi_report",
    "compute_rolling_ece",
    "compute_rolling_ece_from_predictions",
    "compute_rolling_override_rate",
    "compute_rolling_override_rates",
    "main",
    "monitor_drift",
    "normalize_lane",
    "population_stability_index",
    "psi",
    "record_claim_outcome",
    "record_outcome",
    "rolling_ece",
    "rolling_override_rate",
    "run_psi_self_check",
]


if __name__ == "__main__":  # pragma: no cover
    raise SystemExit(main())
