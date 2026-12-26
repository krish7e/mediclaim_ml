"""Stage 7 probability calibration, threshold guidance, and SHAP explanations.

Calibration is fitted with ``CalibratedClassifierCV(FrozenEstimator(model), ...)``
so the already-trained risk model is never refit.  The chronological holdout is
split into a calibration half and a strictly untouched evaluation half.
"""

from __future__ import annotations

import json
import math
import warnings
from collections.abc import Mapping, Sequence
from pathlib import Path
from typing import Any

import joblib
import numpy as np
import pandas as pd
import shap
from sklearn.calibration import CalibratedClassifierCV
from sklearn.frozen import FrozenEstimator
from sklearn.metrics import log_loss

from mediclaim_ml import config
from mediclaim_ml.features import (
    ALL_FEATURES,
    CATEGORICAL_FEATURES,
    NUMERIC_FEATURES,
    apply_encoding_state,
    build_base_features,
)
from mediclaim_ml.schemas import MlRiskOutput, ShapDriver
from mediclaim_ml.train_risk_model import (
    ENCODING_STATE_FILENAME,
    METADATA_FILENAME,
    _atomic_joblib_dump,
    _atomic_json_dump,
    _json_safe,
    _utc_now_iso,
)

CALIBRATOR_FILENAME = "calibrator.joblib"
DEFAULT_CALIBRATION_METHOD = "sigmoid"
VALID_CALIBRATION_METHODS = ("sigmoid", "temperature", "isotonic")
ISOTONIC_MIN_CALIBRATION_ROWS = 1000
DEFAULT_ECE_BINS = 10
DEFAULT_TPA_ALERT_BUDGET = 0.10

_BASE_RAW_REQUIRED = (
    "requested_amount",
    "sum_insured_remaining",
    "room_rent_claimed",
    "room_rent_cap",
    "days_since_inception",
    "policy_waiting_period_days",
    "icd10_code",
    "payer_id",
    "claim_type",
    "hospital_tier",
)


# ---------------------------------------------------------------------------
# Metrics
# ---------------------------------------------------------------------------
def compute_ece(
    y_true: Sequence[Any] | np.ndarray,
    probs: Sequence[float] | np.ndarray,
    n_bins: int = DEFAULT_ECE_BINS,
) -> float:
    """Compute Expected Calibration Error over equal-width [0, 1] bins."""

    y = np.asarray(y_true, dtype="float64").reshape(-1)
    p = np.asarray(probs, dtype="float64").reshape(-1)
    if y.shape[0] != p.shape[0]:
        raise ValueError("y_true and probs must have the same length.")
    if y.size == 0:
        raise ValueError("compute_ece requires at least one sample.")
    if isinstance(n_bins, bool) or not isinstance(n_bins, (int, np.integer)):
        raise ValueError("n_bins must be a positive integer.")
    n_bins = int(n_bins)
    if n_bins < 1:
        raise ValueError("n_bins must be >= 1.")
    if not np.all(np.isfinite(y)) or not np.all(np.isfinite(p)):
        raise ValueError("y_true and probs must contain only finite values.")
    if not np.all((y == 0.0) | (y == 1.0)):
        raise ValueError("y_true must contain binary labels (0/1).")
    if np.any(p < 0.0) or np.any(p > 1.0):
        raise ValueError("probs must lie within [0, 1].")

    # Equal-width bins: [0, 1/n), [1/n, 2/n), ..., [(n-1)/n, 1].
    bin_indices = np.minimum((p * n_bins).astype(np.int64), n_bins - 1)
    ece = 0.0
    n_samples = float(y.size)
    for bin_index in range(n_bins):
        mask = bin_indices == bin_index
        count = int(mask.sum())
        if count == 0:
            continue
        mean_confidence = float(np.mean(p[mask]))
        mean_accuracy = float(np.mean(y[mask]))
        ece += (count / n_samples) * abs(mean_accuracy - mean_confidence)
    return float(min(max(ece, 0.0), 1.0))


def _probability_metrics(
    y_true: Sequence[Any] | np.ndarray,
    probs: Sequence[float] | np.ndarray,
    *,
    n_bins: int = DEFAULT_ECE_BINS,
) -> dict[str, float | int]:
    y = np.asarray(y_true, dtype="float64").reshape(-1)
    p = np.asarray(probs, dtype="float64").reshape(-1)
    if y.shape[0] != p.shape[0] or y.size == 0:
        raise ValueError("Metric inputs must be non-empty and equally sized.")
    if not np.all(np.isfinite(p)):
        raise ValueError("Predicted probabilities contain non-finite values.")
    p_clipped = np.clip(p, 1e-6, 1.0 - 1e-6)
    brier_score = float(np.mean((y - p) ** 2))
    log_loss_value = float(log_loss(y, p_clipped, labels=[0, 1]))
    ece = compute_ece(y, p, n_bins=n_bins)
    return {
        "brier_score": brier_score,
        "brier": brier_score,
        "log_loss": log_loss_value,
        "logloss": log_loss_value,
        "ece": ece,
        "expected_calibration_error": ece,
        "n_samples": int(y.size),
    }


# ---------------------------------------------------------------------------
# Feature/dtype harmonization against the fitted model
# ---------------------------------------------------------------------------
def _category_strings(series: pd.Series) -> pd.Series:
    values: list[str] = []
    for value in series.tolist():
        if value is None:
            values.append("UNK")
            continue
        try:
            missing = bool(pd.isna(value))
        except (TypeError, ValueError):
            missing = False
        if missing:
            values.append("UNK")
            continue
        text = str(value).strip()
        values.append(text if text else "UNK")
    return pd.Series(values, index=series.index, dtype="object")


def _extract_model_categories(model: Any) -> dict[str, list[str]]:
    """Best-effort recovery of categorical vocabulary from a fitted model."""

    if model is None:
        return {}
    if isinstance(model, FrozenEstimator):
        inner = getattr(model, "estimator", None)
        if inner is not None:
            return _extract_model_categories(inner)

    booster = getattr(model, "booster_", None)
    if booster is not None:
        pandas_categorical = getattr(booster, "pandas_categorical", None)
        if pandas_categorical:
            feature_names = list(getattr(model, "feature_name_", []) or [])
            if not feature_names and hasattr(booster, "feature_name"):
                try:
                    feature_names = list(booster.feature_name())
                except Exception:
                    feature_names = []
            if feature_names:
                categorical_order = [
                    name for name in feature_names if name in CATEGORICAL_FEATURES
                ]
            else:
                categorical_order = list(CATEGORICAL_FEATURES)
            category_lists = list(pandas_categorical)
            if len(category_lists) == len(categorical_order) and categorical_order:
                return {
                    column: [str(value) for value in categories]
                    for column, categories in zip(
                        categorical_order, category_lists
                    )
                }
            if len(category_lists) == len(CATEGORICAL_FEATURES):
                return {
                    column: [str(value) for value in categories]
                    for column, categories in zip(
                        CATEGORICAL_FEATURES, category_lists
                    )
                }

    for attribute in ("categories_", "category_dtypes_", "category_categories_"):
        candidate = getattr(model, attribute, None)
        if isinstance(candidate, Mapping):
            extracted = {
                column: [str(value) for value in list(candidate[column])]
                for column in CATEGORICAL_FEATURES
                if column in candidate and candidate[column] is not None
            }
            if extracted:
                return extracted
    return {}


def _align_categories_to_model(
    frame: pd.DataFrame,
    model: Any,
) -> pd.DataFrame:
    out = frame.copy()
    model_categories = _extract_model_categories(model)
    for column in CATEGORICAL_FEATURES:
        if column in out.columns:
            raw_values = _category_strings(out[column])
        else:
            raw_values = pd.Series("UNK", index=out.index, dtype="object")

        categories = model_categories.get(column)
        if not categories:
            observed = sorted(set(raw_values.tolist()))
            categories = sorted(set(observed) | {"UNK"})
        else:
            deduped: list[str] = []
            seen: set[str] = set()
            for category in categories:
                text = str(category)
                if text not in seen:
                    seen.add(text)
                    deduped.append(text)
            categories = deduped

        category_set = set(categories)
        fallback: Any = "UNK" if "UNK" in category_set else np.nan
        mapped = [
            value if value in category_set else fallback
            for value in raw_values.tolist()
        ]
        dtype = pd.CategoricalDtype(categories=categories, ordered=False)
        out[column] = pd.Series(mapped, index=out.index, dtype="object").astype(dtype)

    for column in NUMERIC_FEATURES:
        if column in out.columns:
            out[column] = pd.to_numeric(out[column], errors="coerce").astype(
                "float32"
            )
    return out.loc[:, ALL_FEATURES]


def _coerce_feature_frame(
    df: pd.DataFrame,
    *,
    encoding_state: Mapping[str, Any] | None = None,
) -> pd.DataFrame:
    if not isinstance(df, pd.DataFrame):
        raise TypeError("Expected a pandas DataFrame.")
    if all(column in df.columns for column in ALL_FEATURES):
        out = df.loc[:, ALL_FEATURES].copy()
        for column in NUMERIC_FEATURES:
            out[column] = pd.to_numeric(out[column], errors="coerce").astype(
                "float32"
            )
        for column in CATEGORICAL_FEATURES:
            out[column] = _category_strings(out[column])
        return out

    if all(column in df.columns for column in _BASE_RAW_REQUIRED):
        if isinstance(encoding_state, Mapping):
            try:
                return apply_encoding_state(df, encoding_state)
            except Exception:
                pass
        return build_base_features(df)

    if any(column in df.columns for column in ALL_FEATURES):
        data: dict[str, pd.Series] = {}
        for column in NUMERIC_FEATURES:
            if column in df.columns:
                data[column] = pd.to_numeric(
                    df[column], errors="coerce"
                ).astype("float32")
            else:
                data[column] = pd.Series(
                    np.nan, index=df.index, dtype="float32"
                )
        for column in CATEGORICAL_FEATURES:
            if column in df.columns:
                data[column] = _category_strings(df[column])
            else:
                data[column] = pd.Series("UNK", index=df.index, dtype="object")
        return pd.DataFrame(data, index=df.index).loc[:, ALL_FEATURES]

    raise ValueError(
        "Input DataFrame is missing both the engineered feature columns "
        f"({ALL_FEATURES}) and the raw claim columns required to build them."
    )


def _prepare_model_features(
    df: pd.DataFrame,
    model: Any,
    *,
    encoding_state: Mapping[str, Any] | None = None,
) -> pd.DataFrame:
    frame = _coerce_feature_frame(df, encoding_state=encoding_state)
    return _align_categories_to_model(frame, model)


def _load_encoding_state(
    artifact_dir: str | Path | None,
    explicit: Mapping[str, Any] | None,
) -> Mapping[str, Any] | None:
    if explicit is not None:
        return explicit
    directory = (
        Path(artifact_dir) if artifact_dir is not None else Path(config.ARTIFACT_DIR)
    )
    state_path = directory / ENCODING_STATE_FILENAME
    if not state_path.is_file():
        return None
    try:
        state = joblib.load(state_path)
    except Exception:
        return None
    return state if isinstance(state, Mapping) else None


def _sort_chronologically(df: pd.DataFrame, date_col: str | None) -> pd.DataFrame:
    out = df.reset_index(drop=True).copy()
    if date_col and date_col in out.columns and len(out) > 1:
        try:
            parsed = pd.to_datetime(out[date_col], errors="coerce")
        except Exception:
            parsed = None
        if parsed is not None and bool(parsed.notna().any()):
            order_frame = pd.DataFrame(
                {
                    "_row_order": np.arange(len(out), dtype="int64"),
                    "_parsed_date": parsed.to_numpy(),
                }
            )
            sorted_order = order_frame.sort_values(
                ["_parsed_date", "_row_order"],
                kind="mergesort",
                na_position="last",
            ).index.to_numpy()
            out = out.iloc[sorted_order].reset_index(drop=True)
    return out


def _resolve_calibration_method(
    method: str,
    n_calibration_rows: int,
) -> tuple[str, str, bool, str | None]:
    if not isinstance(method, str):
        raise ValueError(
            f"method must be one of {VALID_CALIBRATION_METHODS}; got {method!r}."
        )
    requested = method.strip().lower()
    if requested == "platt":
        requested = "sigmoid"
    if requested not in VALID_CALIBRATION_METHODS:
        raise ValueError(
            f"Unsupported calibration method {method!r}; expected one of "
            f"{VALID_CALIBRATION_METHODS}."
        )
    if (
        requested == "isotonic"
        and n_calibration_rows < ISOTONIC_MIN_CALIBRATION_ROWS
    ):
        warning_message = (
            "Isotonic calibration requires at least "
            f"{ISOTONIC_MIN_CALIBRATION_ROWS} rows in the calibration-fit half; "
            f"got {n_calibration_rows}. Falling back to 'sigmoid'."
        )
        warnings.warn(warning_message, UserWarning, stacklevel=3)
        return "sigmoid", requested, True, warning_message
    return requested, requested, False, None


# ---------------------------------------------------------------------------
# Calibration + artifact persistence
# ---------------------------------------------------------------------------
def calibrate_and_save(
    fitted_model: Any,
    calib_df: pd.DataFrame,
    target_col: str = "is_denied_or_queried",
    method: str = DEFAULT_CALIBRATION_METHOD,
    artifact_dir: str | Path | None = None,
    *,
    encoding_state: Mapping[str, Any] | None = None,
    date_col: str = "submitted_at",
    n_bins: int = DEFAULT_ECE_BINS,
    verbose: bool = True,
) -> dict[str, Any]:
    """Calibrate a fitted risk model on the first half of a chronological holdout.

    The second half is never touched until final raw-vs-calibrated evaluation.
    The calibrated wrapper and an updated metadata report are persisted
    atomically under ``artifacts/``.
    """

    if not isinstance(calib_df, pd.DataFrame) or calib_df.empty:
        raise ValueError("calib_df must be a non-empty pandas DataFrame.")
    if target_col not in calib_df.columns:
        raise ValueError(f"calib_df is missing target column {target_col!r}.")
    if not hasattr(fitted_model, "predict_proba"):
        raise ValueError("fitted_model must expose predict_proba.")

    ordered = _sort_chronologically(calib_df, date_col=date_col)
    if len(ordered) < 2:
        raise ValueError(
            "calib_df must contain at least two rows to form calibration and test halves."
        )
    split_index = len(ordered) // 2
    cal_part = ordered.iloc[:split_index].reset_index(drop=True)
    test_part = ordered.iloc[split_index:].reset_index(drop=True)
    if cal_part.empty or test_part.empty:
        raise ValueError("Calibration and test halves must both be non-empty.")

    y_cal = (
        pd.to_numeric(cal_part[target_col], errors="raise")
        .astype("int64")
        .to_numpy()
    )
    if len(np.unique(y_cal)) < 2:
        raise ValueError(
            "The calibration-fit half must contain both positive and negative labels."
        )

    target_dir = (
        Path(artifact_dir)
        if artifact_dir is not None
        else Path(config.ARTIFACT_DIR)
    )
    state = _load_encoding_state(target_dir, encoding_state)
    X_cal = _prepare_model_features(
        cal_part, fitted_model, encoding_state=state
    ).reset_index(drop=True)
    X_test = _prepare_model_features(
        test_part, fitted_model, encoding_state=state
    ).reset_index(drop=True)

    effective_method, requested_method, fell_back, warning_message = (
        _resolve_calibration_method(method, len(cal_part))
    )

    # scikit-learn >= 1.6: wrap the fitted estimator with FrozenEstimator rather
    # than relying on the deprecated legacy prefit calibration API.
    calibrator = CalibratedClassifierCV(
        FrozenEstimator(fitted_model), method=effective_method
    )
    calibrator.fit(X_cal, y_cal)

    raw_test_probs = np.asarray(
        fitted_model.predict_proba(X_test)[:, 1], dtype="float64"
    )
    calibrated_test_probs = np.asarray(
        calibrator.predict_proba(X_test)[:, 1], dtype="float64"
    )
    y_test = (
        pd.to_numeric(test_part[target_col], errors="raise")
        .astype("int64")
        .to_numpy()
    )

    raw_metrics = _probability_metrics(y_test, raw_test_probs, n_bins=n_bins)
    calibrated_metrics = _probability_metrics(
        y_test, calibrated_test_probs, n_bins=n_bins
    )

    if verbose:
        print(
            "[Calibration raw] "
            f"Brier={raw_metrics['brier_score']:.4f} | "
            f"LogLoss={raw_metrics['log_loss']:.4f} | "
            f"ECE={raw_metrics['ece']:.4f}",
            flush=True,
        )
        print(
            "[Calibration calibrated] "
            f"Brier={calibrated_metrics['brier_score']:.4f} | "
            f"LogLoss={calibrated_metrics['log_loss']:.4f} | "
            f"ECE={calibrated_metrics['ece']:.4f} | "
            f"method={effective_method}",
            flush=True,
        )

    target_dir.mkdir(parents=True, exist_ok=True)
    calibrator_path = target_dir / CALIBRATOR_FILENAME
    metadata_path = target_dir / METADATA_FILENAME
    _atomic_joblib_dump(calibrator, calibrator_path)

    existing_metadata: dict[str, Any] = {}
    if metadata_path.is_file():
        try:
            loaded_metadata = json.loads(
                metadata_path.read_text(encoding="utf-8")
            )
        except Exception:
            loaded_metadata = None
        if isinstance(loaded_metadata, dict):
            existing_metadata = loaded_metadata
        elif loaded_metadata is not None:
            existing_metadata = {"previous_metadata": loaded_metadata}

    model_version = str(
        existing_metadata.get("model_version", config.MODEL_VERSION)
    )
    created_at = _utc_now_iso()
    report: dict[str, Any] = {
        "created_at": created_at,
        "model_version": model_version,
        "requested_method": requested_method,
        "effective_method": effective_method,
        "method": effective_method,
        "fell_back_to_sigmoid": bool(fell_back),
        "method_fallback_reason": warning_message,
        "warning": warning_message,
        "n_calib_rows": int(len(ordered)),
        "n_calibration_fit": int(len(cal_part)),
        "n_calib_fit": int(len(cal_part)),
        "n_calibration_test": int(len(test_part)),
        "n_calib_test": int(len(test_part)),
        "n_test": int(len(test_part)),
        "ece_bins": int(n_bins),
        "raw_metrics": raw_metrics,
        "calibrated_metrics": calibrated_metrics,
        "raw": raw_metrics,
        "calibrated": calibrated_metrics,
        "test_metrics_raw": raw_metrics,
        "test_metrics_calibrated": calibrated_metrics,
        "brier_score_raw": raw_metrics["brier_score"],
        "brier_score_calibrated": calibrated_metrics["brier_score"],
        "brier_raw": raw_metrics["brier_score"],
        "brier_calibrated": calibrated_metrics["brier_score"],
        "log_loss_raw": raw_metrics["log_loss"],
        "log_loss_calibrated": calibrated_metrics["log_loss"],
        "logloss_raw": raw_metrics["log_loss"],
        "logloss_calibrated": calibrated_metrics["log_loss"],
        "ece_raw": raw_metrics["ece"],
        "ece_calibrated": calibrated_metrics["ece"],
        "raw_ece": raw_metrics["ece"],
        "calibrated_ece": calibrated_metrics["ece"],
        "calibrator_file": CALIBRATOR_FILENAME,
    }

    existing_metadata["model_version"] = model_version
    existing_metadata["calibration_report"] = report
    existing_metadata["calibrator_file"] = CALIBRATOR_FILENAME
    existing_metadata["calibration_updated_at"] = created_at
    history = existing_metadata.get("calibration_history")
    if not isinstance(history, list):
        history = []
    history.append(
        {
            "created_at": created_at,
            "requested_method": requested_method,
            "effective_method": effective_method,
            "n_calibration_fit": int(len(cal_part)),
            "n_test": int(len(test_part)),
            "raw_metrics": raw_metrics,
            "calibrated_metrics": calibrated_metrics,
        }
    )
    existing_metadata["calibration_history"] = history
    _atomic_json_dump(_json_safe(existing_metadata), metadata_path)

    return {
        "calibrator": calibrator,
        "calibration_report": report,
        "report": report,
        "raw_metrics": raw_metrics,
        "calibrated_metrics": calibrated_metrics,
        "raw_test_probs": raw_test_probs,
        "calibrated_test_probs": calibrated_test_probs,
        "calibrated_probs": calibrated_test_probs,
        "raw_probs": raw_test_probs,
        "y_test": y_test,
        "calibrator_path": calibrator_path,
        "metadata_path": metadata_path,
        "artifacts": {
            "calibrator_path": calibrator_path,
            "metadata_path": metadata_path,
        },
        "method": effective_method,
        "requested_method": requested_method,
        "effective_method": effective_method,
        "fell_back_to_sigmoid": bool(fell_back),
        "n_calibration_fit": int(len(cal_part)),
        "n_test": int(len(test_part)),
    }


# ---------------------------------------------------------------------------
# Threshold sweep / TPA capacity guidance
# ---------------------------------------------------------------------------
def recommend_thresholds(
    y_true: Sequence[Any] | np.ndarray,
    cal_probs: Sequence[float] | np.ndarray,
    cost_false_negative: float = 5.0,
    cost_false_positive: float = 1.0,
) -> dict[str, Any]:
    """Sweep thresholds and report precision, recall, alert rate, and cost."""

    y = np.asarray(y_true, dtype="float64").reshape(-1)
    p = np.asarray(cal_probs, dtype="float64").reshape(-1)
    if y.shape[0] != p.shape[0]:
        raise ValueError("y_true and cal_probs must have the same length.")
    if y.size == 0:
        raise ValueError("recommend_thresholds requires at least one sample.")
    if not np.all(np.isfinite(y)) or not np.all(np.isfinite(p)):
        raise ValueError("y_true and cal_probs must contain finite values.")
    if not np.all((y == 0.0) | (y == 1.0)):
        raise ValueError("y_true must contain binary labels (0/1).")
    if np.any(p < 0.0) or np.any(p > 1.0):
        raise ValueError("cal_probs must lie within [0, 1].")
    try:
        cost_fn = float(cost_false_negative)
        cost_fp = float(cost_false_positive)
    except (TypeError, ValueError) as exc:
        raise ValueError("Costs must be numeric.") from exc
    if not math.isfinite(cost_fn) or not math.isfinite(cost_fp):
        raise ValueError("Costs must be finite.")
    if cost_fn < 0.0 or cost_fp < 0.0:
        raise ValueError("Costs must be non-negative.")

    n_samples = int(y.size)
    positives = int(np.sum(y == 1.0))
    negatives = int(np.sum(y == 0.0))
    candidate_thresholds = [round(float(value), 2) for value in np.linspace(0.0, 1.0, 101)]
    rows: list[dict[str, Any]] = []
    for threshold in candidate_thresholds:
        flagged = p >= threshold
        true_positives = int(np.sum(flagged & (y == 1.0)))
        false_positives = int(np.sum(flagged & (y == 0.0)))
        false_negatives = int(np.sum((~flagged) & (y == 1.0)))
        true_negatives = int(np.sum((~flagged) & (y == 0.0)))
        flagged_count = true_positives + false_positives
        precision = (
            true_positives / flagged_count if flagged_count > 0 else 0.0
        )
        recall = (
            true_positives / positives if positives > 0 else 0.0
        )
        alert_volume_rate = flagged_count / n_samples
        expected_cost = (
            cost_fn * false_negatives + cost_fp * false_positives
        )
        f1 = (
            2.0 * precision * recall / (precision + recall)
            if (precision + recall) > 0.0
            else 0.0
        )
        rows.append(
            {
                "threshold": threshold,
                "precision": float(precision),
                "recall": float(recall),
                "f1": float(f1),
                "alert_volume_rate": float(alert_volume_rate),
                "alert_rate": float(alert_volume_rate),
                "flag_rate": float(alert_volume_rate),
                "flagged_count": int(flagged_count),
                "true_positives": true_positives,
                "false_positives": false_positives,
                "false_negatives": false_negatives,
                "true_negatives": true_negatives,
                "expected_cost": float(expected_cost),
                "total_expected_cost": float(expected_cost),
                "expected_cost_per_claim": float(expected_cost / n_samples),
                "cost_per_claim": float(expected_cost / n_samples),
            }
        )

    cost_optimal = min(
        rows,
        key=lambda row: (
            float(row["expected_cost"]),
            -float(row["recall"]),
            float(row["threshold"]),
        ),
    )
    best_f1 = max(
        rows,
        key=lambda row: (float(row["f1"]), float(row["precision"]), -float(row["threshold"])),
    )

    # Capacity-oriented GREEN suggestion: highest threshold whose alert volume
    # stays within a conservative default budget of 10% of claims.
    capacity_rows = [
        row
        for row in rows
        if float(row["alert_volume_rate"]) <= DEFAULT_TPA_ALERT_BUDGET + 1e-12
    ]
    if capacity_rows:
        green_row = max(
            capacity_rows,
            key=lambda row: (float(row["threshold"]), float(row["precision"])),
        )
    else:
        green_row = min(
            rows,
            key=lambda row: (
                float(row["alert_volume_rate"]),
                float(row["threshold"]),
            ),
        )

    red_threshold = float(cost_optimal["threshold"])
    green_threshold = min(float(green_row["threshold"]), red_threshold)
    routing_recommendation = {
        "green_max_risk": green_threshold,
        "red_min_risk": red_threshold,
        "green_basis": (
            f"highest swept threshold with alert volume <= "
            f"{DEFAULT_TPA_ALERT_BUDGET:.0%}"
        ),
        "red_basis": "swept threshold minimizing expected false-negative/false-positive cost",
    }

    result: dict[str, Any] = {
        "n_samples": n_samples,
        "positive_rate": float(positives / n_samples),
        "cost_false_negative": cost_fn,
        "cost_false_positive": cost_fp,
        "candidate_thresholds": candidate_thresholds,
        "thresholds": rows,
        "candidates": rows,
        "sweep": rows,
        "by_threshold": {f"{row['threshold']:.2f}": row for row in rows},
        "recommended": cost_optimal,
        "best": cost_optimal,
        "cost_optimal": cost_optimal,
        "recommended_threshold": float(cost_optimal["threshold"]),
        "best_threshold": float(cost_optimal["threshold"]),
        "optimal_threshold": float(cost_optimal["threshold"]),
        "min_cost_threshold": float(cost_optimal["threshold"]),
        "cost_optimal_threshold": float(cost_optimal["threshold"]),
        "best_f1": best_f1,
        "best_f1_threshold": float(best_f1["threshold"]),
        "green_max_risk": green_threshold,
        "red_min_risk": red_threshold,
        "green_max_risk_suggestion": green_threshold,
        "red_min_risk_suggestion": red_threshold,
        "routing_recommendation": routing_recommendation,
        "note": (
            "Use the swept operating points to tune config.GREEN_MAX_RISK and "
            "config.RED_MIN_RISK against TPA hourly review capacity while "
            "respecting the IRDAI 1-hour pre-authorization SLA."
        ),
    }
    for metric_key in ("precision", "recall", "alert_volume_rate", "expected_cost"):
        result[metric_key] = cost_optimal[metric_key]
    return result


# ---------------------------------------------------------------------------
# SHAP explanation
# ---------------------------------------------------------------------------
def _select_positive_shap_matrix(
    shap_values: Any,
    n_rows: int,
    n_features: int,
) -> np.ndarray:
    """Normalize SHAP outputs to a positive-class ``(n_rows, n_features)`` array."""

    if hasattr(shap_values, "values") and not isinstance(
        shap_values, (list, tuple, np.ndarray)
    ):
        shap_values = shap_values.values

    if isinstance(shap_values, (list, tuple)):
        if len(shap_values) == 0:
            raise ValueError("SHAP output list is empty.")
        # Legacy binary TreeExplainer returned [negative_class, positive_class].
        selected = shap_values[1] if len(shap_values) >= 2 else shap_values[0]
        if hasattr(selected, "values") and not isinstance(
            selected, (list, tuple, np.ndarray)
        ):
            selected = selected.values
        array = np.asarray(selected, dtype="float64")
    else:
        array = np.asarray(shap_values, dtype="float64")

    if array.ndim == 3:
        if array.shape[2] >= 2 and array.shape[0] == n_rows and array.shape[1] == n_features:
            array = array[:, :, 1]
        elif array.shape[1] >= 2 and array.shape[0] == n_rows and array.shape[2] == n_features:
            array = array[:, 1, :]
        else:
            array = array[..., 1] if array.shape[-1] >= 2 else array[..., 0]
    elif array.ndim == 1:
        if n_rows == 1 and array.size == n_features:
            array = array.reshape(1, -1)
        elif n_features == 1 and array.size == n_rows:
            array = array.reshape(-1, 1)
    elif array.ndim == 2:
        if array.shape == (n_rows, n_features):
            pass
        elif array.shape == (n_features, n_rows):
            array = array.T
        elif array.size == n_rows * n_features:
            array = array.reshape(n_rows, n_features)
    else:
        raise ValueError(f"Unsupported SHAP output shape {array.shape}.")

    if array.shape != (n_rows, n_features):
        raise ValueError(
            f"SHAP output normalized to shape {array.shape}; expected "
            f"{(n_rows, n_features)}."
        )
    return array


def _schema_safe_value(value: Any, *, categorical: bool) -> str | float | None:
    if value is None or value is pd.NA:
        return None
    try:
        missing = pd.isna(value)
        if missing is True or (isinstance(missing, np.bool_) and bool(missing)):
            return None
    except (TypeError, ValueError):
        pass
    if categorical:
        text = str(value)
        return text if text else None
    if isinstance(value, (bool, np.bool_)):
        return float(value)
    if isinstance(value, (int, float, np.integer, np.floating)):
        number = float(value)
        return number if math.isfinite(number) else None
    try:
        number = float(value)
    except (TypeError, ValueError):
        text = str(value)
        return text if text else None
    return number if math.isfinite(number) else None


def _to_row_frame(row: Any) -> pd.DataFrame:
    if isinstance(row, pd.DataFrame):
        if row.empty:
            raise ValueError("Input row DataFrame must not be empty.")
        return row.reset_index(drop=True).copy()
    if isinstance(row, pd.Series):
        return row.to_frame().T.reset_index(drop=True)
    if isinstance(row, Mapping):
        return pd.DataFrame([dict(row)]).reset_index(drop=True)
    if isinstance(row, np.ndarray) and row.ndim == 1:
        if row.shape[0] != len(ALL_FEATURES):
            raise ValueError(
                f"1D array row must have {len(ALL_FEATURES)} feature values."
            )
        return pd.DataFrame([row], columns=ALL_FEATURES)
    raise TypeError(
        "row must be a pandas DataFrame, Series, mapping, or 1D numpy array."
    )


class RiskExplainer:
    """Calibrated probability + top SHAP drivers for a single claim row."""

    def __init__(
        self,
        base_model: Any,
        calibrator: Any,
        model_version: str,
        *,
        encoding_state: Mapping[str, Any] | None = None,
    ) -> None:
        if base_model is None:
            raise ValueError("base_model must not be None.")
        self.base_model = base_model
        self.calibrator = calibrator
        self.model_version = str(model_version)
        self.encoding_state = encoding_state
        self.explainer = shap.TreeExplainer(base_model)
        self.shap_explainer = self.explainer

        candidate_names = (
            getattr(base_model, "feature_name_", None)
            or getattr(base_model, "feature_names_in_", None)
            or ALL_FEATURES
        )
        self.feature_names = [str(name) for name in list(candidate_names)]

    def _predict_positive_proba(self, features: pd.DataFrame) -> np.ndarray:
        if self.calibrator is None:
            probs = self.base_model.predict_proba(features)[:, 1]
            return np.asarray(probs, dtype="float64").reshape(-1)
        if hasattr(self.calibrator, "predict_proba"):
            probs = self.calibrator.predict_proba(features)[:, 1]
            return np.asarray(probs, dtype="float64").reshape(-1)
        if callable(self.calibrator):
            probs = np.asarray(self.calibrator(features), dtype="float64")
            if probs.ndim == 2 and probs.shape[1] >= 2:
                probs = probs[:, 1]
            return probs.reshape(-1)
        raise TypeError("calibrator must expose predict_proba or be callable.")

    def _raw_shap_values(self, features: pd.DataFrame) -> Any:
        with warnings.catch_warnings():
            warnings.filterwarnings(
                "ignore",
                message=".*TreeExplainer shap values output has changed.*",
                category=UserWarning,
            )
            try:
                return self.explainer.shap_values(features)
            except TypeError:
                return self.explainer.shap_values(
                    features, check_additivity=False
                )

    def _explain_one(
        self,
        row_frame: pd.DataFrame,
        *,
        top_n: int = 3,
    ) -> MlRiskOutput:
        if isinstance(top_n, bool) or not isinstance(top_n, (int, np.integer)):
            raise ValueError("top_n must be an integer.")
        top_n = int(top_n)
        if top_n < 0:
            raise ValueError("top_n must be >= 0.")
        if len(row_frame) != 1:
            raise ValueError("_explain_one expects a single-row DataFrame.")

        original_row = row_frame.reset_index(drop=True).iloc[0]
        prepared = _prepare_model_features(
            row_frame,
            self.base_model,
            encoding_state=self.encoding_state,
        ).reset_index(drop=True)
        if len(prepared) != 1:
            raise ValueError("Feature preparation must preserve the single row.")

        prob = self._predict_positive_proba(prepared)
        if prob.size != 1 or not math.isfinite(float(prob[0])):
            raise ValueError("Model returned an invalid probability.")
        calibrated_risk = round(float(np.clip(prob[0], 0.0, 1.0)), 4)

        raw_shap = self._raw_shap_values(prepared)
        matrix = _select_positive_shap_matrix(
            raw_shap, n_rows=1, n_features=len(self.feature_names)
        )
        impacts = matrix[0]
        prepared_row = prepared.iloc[0]

        ranked: list[tuple[float, int, ShapDriver]] = []
        for position, (feature, raw_impact) in enumerate(
            zip(self.feature_names, impacts)
        ):
            impact = float(raw_impact)
            if not math.isfinite(impact):
                impact = 0.0
            is_categorical = feature in CATEGORICAL_FEATURES
            if feature in original_row.index:
                raw_value = original_row[feature]
            else:
                raw_value = (
                    prepared_row[feature]
                    if feature in prepared_row.index
                    else None
                )
            driver_value = _schema_safe_value(
                raw_value, categorical=is_categorical
            )
            driver = ShapDriver(
                feature=str(feature),
                value=driver_value,
                log_odds_impact=impact,
                direction=(
                    "increases_denial_risk"
                    if impact >= 0.0
                    else "lowers_denial_risk"
                ),
            )
            ranked.append((abs(impact), position, driver))

        ranked.sort(key=lambda item: (-item[0], item[1]))
        top_drivers = [driver for _, _, driver in ranked[:top_n]]
        return MlRiskOutput(
            calibrated_denial_risk=calibrated_risk,
            model_version=self.model_version,
            top_shap_drivers=top_drivers,
        )

    def explain(self, row: Any, top_n: int = 3) -> MlRiskOutput | list[MlRiskOutput]:
        frame = _to_row_frame(row)
        if len(frame) == 1:
            return self._explain_one(frame, top_n=top_n)
        return [
            self._explain_one(frame.iloc[[index]].reset_index(drop=True), top_n=top_n)
            for index in range(len(frame))
        ]

    explain_row = explain
    explain_one = explain
    explain_claim = explain
    explain_prediction = explain
    explain_risk = explain
    explain_many = explain
    risk_explanation = explain
    predict = explain
    predict_one = explain
    predict_risk = explain
    predict_and_explain = explain
    score = explain
    score_claim = explain
    get_risk = explain
    get_explanation = explain
    __call__ = explain


def format_shap_for_explainer_llm(
    ml_risk: MlRiskOutput | Mapping[str, Any],
) -> str:
    """Return compact grounded JSON for the Claim Chat explainer LLM."""

    if isinstance(ml_risk, Mapping):
        ml_risk = MlRiskOutput.model_validate(dict(ml_risk))
    if not isinstance(ml_risk, MlRiskOutput):
        raise TypeError("ml_risk must be an MlRiskOutput or compatible mapping.")

    payload = {
        "model_version": ml_risk.model_version,
        "calibrated_denial_risk": ml_risk.calibrated_denial_risk,
        "top_shap_drivers": [
            {
                "feature": driver.feature,
                "value": driver.value,
                "log_odds_impact": driver.log_odds_impact,
                "direction": driver.direction,
            }
            for driver in ml_risk.top_shap_drivers
        ],
        "grounding_note": (
            "Explain using only these calibrated model drivers. "
            "Final claim decisions remain PENDING_HUMAN_APPROVAL."
        ),
    }
    return json.dumps(payload, ensure_ascii=False, separators=(",", ":"))


format_shap_for_llm = format_shap_for_explainer_llm


# ---------------------------------------------------------------------------
# Split-conformal abstention helper
# ---------------------------------------------------------------------------
class SplitConformalAbstainer:
    """Binary split-conformal prediction set wrapper for AMBER abstention.

    Produces prediction sets ``{0}``, ``{1}``, or ``{0, 1}`` (ambiguous ->
    escalate to ``AMBER_CODER_QUEUE``) at target coverage ``1 - alpha``.
    """

    def __init__(self, alpha: float = 0.10) -> None:
        if not 0.0 < float(alpha) < 1.0:
            raise ValueError("alpha must be strictly between 0 and 1.")
        self.alpha = float(alpha)
        self.q_hat_: float | None = None

    def fit(self, y_cal: Sequence[Any] | np.ndarray, p_cal: Sequence[float] | np.ndarray) -> "SplitConformalAbstainer":
        y = np.asarray(y_cal, dtype="int64").reshape(-1)
        p = np.clip(np.asarray(p_cal, dtype="float64").reshape(-1), 0.0, 1.0)
        if y.size == 0 or y.size != p.size:
            raise ValueError("y_cal and p_cal must be non-empty and equally sized.")
        # Nonconformity score = 1 - p(true_class)
        scores = np.where(y == 1, 1.0 - p, p)
        n = scores.size
        level = min(1.0, math.ceil((n + 1) * (1.0 - self.alpha)) / n)
        self.q_hat_ = float(np.quantile(scores, level, method="higher"))
        return self

    def predict_set(self, prob_positive: float) -> set[int]:
        if self.q_hat_ is None:
            raise RuntimeError("SplitConformalAbstainer must be fitted before predict_set.")
        p = float(np.clip(float(prob_positive), 0.0, 1.0))
        labels: set[int] = set()
        if (1.0 - p) <= self.q_hat_:
            labels.add(1)
        if p <= self.q_hat_:
            labels.add(0)
        return labels

    def should_abstain_to_amber(self, prob_positive: float) -> bool:
        """Return True when the conformal prediction set is ``{0, 1}`` (or empty)."""
        pred_set = self.predict_set(prob_positive)
        return len(pred_set) != 1


__all__ = [
    "CALIBRATOR_FILENAME",
    "DEFAULT_CALIBRATION_METHOD",
    "DEFAULT_ECE_BINS",
    "ISOTONIC_MIN_CALIBRATION_ROWS",
    "VALID_CALIBRATION_METHODS",
    "RiskExplainer",
    "SplitConformalAbstainer",
    "calibrate_and_save",
    "compute_ece",
    "format_shap_for_explainer_llm",
    "format_shap_for_llm",
    "recommend_thresholds",
]
