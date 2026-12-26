"""Stage 4 feature engineering for MediClaim tabular denial-risk scoring.

The module defines the exact model feature contract and keeps all leakage-prone
encoding logic strictly inside the training fold. Numeric features are float32
so LightGBM/XGBoost/CatBoost can consume them efficiently while preserving NaN
for native missing-value handling.
"""

from __future__ import annotations

import math
from collections.abc import Mapping, Sequence
from typing import Any

import numpy as np
import pandas as pd

# ---------------------------------------------------------------------------
# Exact public feature contract
# ---------------------------------------------------------------------------
NUMERIC_FEATURES = [
    "log_requested_amount",
    "amount_to_sum_insured_ratio",
    "room_rent_to_cap_ratio",
    "days_since_inception",
    "waiting_period_slack_days",
    "missing_policy_inception_flag",
    "ocr_chars_per_page",
    "ocr_missing_prov_ratio",
    "policy_top_dense_score",
    "policy_top_sparse_score",
    "policy_top1_rrf_margin",
    "drug_severe_flag_count",
    "prior_preauth_count_episode",
    "provider_oof_denial_rate",
    "icd10_oof_amount_ratio",
]

CATEGORICAL_FEATURES = ["payer_id", "claim_type", "icd10_chapter", "hospital_tier"]

ALL_FEATURES = NUMERIC_FEATURES + CATEGORICAL_FEATURES

# Raw columns required to derive base features.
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

# Context columns passed through directly if present in the input frame.
_PASSTHROUGH_NUMERIC = (
    "ocr_chars_per_page",
    "ocr_missing_prov_ratio",
    "policy_top_dense_score",
    "policy_top_sparse_score",
    "policy_top1_rrf_margin",
    "drug_severe_flag_count",
    "prior_preauth_count_episode",
)

_ENCODING_VERSION = 1
_MISSING_CATEGORY = "UNK"


# ---------------------------------------------------------------------------
# Low-level helpers
# ---------------------------------------------------------------------------
def _numeric_series(df: pd.DataFrame, column: str) -> pd.Series:
    if column not in df.columns:
        return pd.Series(np.nan, index=df.index, dtype="float64")
    return pd.to_numeric(df[column], errors="coerce").astype("float64")


def _categorical_series(df: pd.DataFrame, column: str) -> pd.Series:
    if column not in df.columns:
        return pd.Series(_MISSING_CATEGORY, index=df.index, dtype="object")
    values: list[str] = []
    for value in df[column].tolist():
        if value is None or pd.isna(value):
            values.append(_MISSING_CATEGORY)
            continue
        text = str(value).strip()
        values.append(text if text else _MISSING_CATEGORY)
    return pd.Series(values, index=df.index, dtype="object")


def _safe_divide(numerator: pd.Series, denominator: pd.Series) -> pd.Series:
    """Divide elementwise, mapping zero denominators to NaN (never inf)."""

    den = pd.to_numeric(denominator, errors="coerce").astype("float64")
    num = pd.to_numeric(numerator, errors="coerce").astype("float64")
    return num / den.where(den != 0.0, np.nan)


def _build_icd10_chapter(icd10_code: pd.Series) -> pd.Series:
    chapters: list[str] = []
    for value in icd10_code.tolist():
        if value is None or pd.isna(value):
            chapters.append(_MISSING_CATEGORY)
            continue
        text = str(value).strip()
        chapters.append(text[:3] if text else _MISSING_CATEGORY)
    return pd.Series(chapters, index=icd10_code.index, dtype="object")


def _is_raw_base_input(df: pd.DataFrame) -> bool:
    return all(column in df.columns for column in _BASE_RAW_REQUIRED)


def _prepare_base_frame(df: pd.DataFrame) -> pd.DataFrame:
    """Return a normalized ALL_FEATURES frame without mutating ``df``.

    Accepts either raw claim rows or an already-built feature frame. When raw
    claim columns exist, base features are rebuilt deterministically.
    """

    if _is_raw_base_input(df):
        return build_base_features(df)

    missing = [column for column in ALL_FEATURES if column not in df.columns]
    if missing:
        missing_raw = [
            column for column in _BASE_RAW_REQUIRED if column not in df.columns
        ]
        raise ValueError(
            "Input DataFrame is missing required feature columns "
            f"{missing} and raw columns {missing_raw}."
        )

    out = df.loc[:, ALL_FEATURES].copy()
    for column in NUMERIC_FEATURES:
        out[column] = pd.to_numeric(out[column], errors="coerce").astype("float32")
    for column in CATEGORICAL_FEATURES:
        out[column] = _categorical_series(out, column)
    return out.loc[:, ALL_FEATURES]


def _extract_provider_series(df: pd.DataFrame) -> pd.Series:
    return _categorical_series(df, "provider_id")


def _extract_amount_series(df: pd.DataFrame, base: pd.DataFrame) -> pd.Series:
    if "requested_amount" in df.columns:
        return pd.to_numeric(df["requested_amount"], errors="coerce").astype("float64")
    # log_requested_amount = log1p(clip(requested_amount, lower=0)), so the
    # inverse recovers the non-negative amount for already-built feature rows.
    log_amount = pd.to_numeric(
        base["log_requested_amount"], errors="coerce"
    ).astype("float64")
    return np.expm1(log_amount)


def _validate_smoothing(smoothing: float) -> float:
    if isinstance(smoothing, bool):
        raise ValueError("smoothing must be a non-negative finite number.")
    try:
        value = float(smoothing)
    except (TypeError, ValueError) as exc:
        raise ValueError("smoothing must be a non-negative finite number.") from exc
    if not math.isfinite(value) or value < 0.0:
        raise ValueError("smoothing must be a non-negative finite number.")
    return value


def _validate_target(train_df: pd.DataFrame, target_col: str) -> pd.Series:
    if target_col not in train_df.columns:
        raise ValueError(
            f"Training DataFrame is missing target column {target_col!r}."
        )
    target = pd.to_numeric(train_df[target_col], errors="coerce").astype("float64")
    if target.isna().any():
        raise ValueError("Training target contains missing/non-numeric values.")
    if not len(target):
        raise ValueError("Training DataFrame must not be empty.")
    return target


# ---------------------------------------------------------------------------
# Base feature builder
# ---------------------------------------------------------------------------
def build_base_features(df: pd.DataFrame) -> pd.DataFrame:
    """Build deterministic base features from raw claim rows.

    The input DataFrame is never mutated. Ratios use NaN for zero denominators
    so downstream tree boosters can route missing values natively. The output
    always has exactly ``ALL_FEATURES`` in that order.
    """

    requested_amount = _numeric_series(df, "requested_amount")
    sum_insured_remaining = _numeric_series(df, "sum_insured_remaining")
    room_rent_claimed = _numeric_series(df, "room_rent_claimed")
    room_rent_cap = _numeric_series(df, "room_rent_cap")
    days_since_inception = _numeric_series(df, "days_since_inception")
    waiting_period_days = _numeric_series(df, "policy_waiting_period_days")

    log_requested_amount = np.log1p(requested_amount.clip(lower=0.0))
    amount_to_sum_insured_ratio = _safe_divide(
        requested_amount, sum_insured_remaining
    )
    room_rent_to_cap_ratio = _safe_divide(room_rent_claimed, room_rent_cap)
    waiting_period_slack_days = days_since_inception - waiting_period_days
    missing_policy_inception_flag = (
        days_since_inception.isna().astype("float32")
    )

    features: dict[str, pd.Series] = {
        "log_requested_amount": log_requested_amount,
        "amount_to_sum_insured_ratio": amount_to_sum_insured_ratio,
        "room_rent_to_cap_ratio": room_rent_to_cap_ratio,
        "days_since_inception": days_since_inception,
        "waiting_period_slack_days": waiting_period_slack_days,
        "missing_policy_inception_flag": missing_policy_inception_flag,
    }
    for column in _PASSTHROUGH_NUMERIC:
        features[column] = _numeric_series(df, column)

    # Encoding features are populated by fit_apply_fold_encodings or
    # apply_encoding_state; placeholders keep the base column contract exact.
    features["provider_oof_denial_rate"] = pd.Series(
        np.nan, index=df.index, dtype="float32"
    )
    features["icd10_oof_amount_ratio"] = pd.Series(
        np.nan, index=df.index, dtype="float32"
    )
    features["payer_id"] = _categorical_series(df, "payer_id")
    features["claim_type"] = _categorical_series(df, "claim_type")
    features["icd10_chapter"] = _build_icd10_chapter(
        df["icd10_code"] if "icd10_code" in df.columns else pd.Series(
            np.nan, index=df.index, dtype="object"
        )
    )
    features["hospital_tier"] = _categorical_series(df, "hospital_tier")

    out = pd.DataFrame(features, index=df.index)
    for column in NUMERIC_FEATURES:
        out[column] = out[column].astype("float32")
    for column in CATEGORICAL_FEATURES:
        out[column] = out[column].astype("object")
    return out.loc[:, ALL_FEATURES]


# ---------------------------------------------------------------------------
# Fold-fitted leakage-safe encodings
# ---------------------------------------------------------------------------
def _build_training_state(
    train_base: pd.DataFrame,
    train_provider: pd.Series,
    train_amounts: pd.Series,
    target: pd.Series,
    *,
    target_col: str,
    smoothing: float,
) -> dict[str, Any]:
    total_count = int(target.count())
    total_sum = float(target.sum())
    global_rate = total_sum / total_count if total_count else 0.0

    provider_frame = pd.DataFrame(
        {"provider_id": train_provider.to_numpy(), "target": target.to_numpy()},
        index=train_base.index,
    )
    grouped = provider_frame.groupby("provider_id", sort=True)["target"].agg(
        ["count", "sum"]
    )
    provider_stats: dict[str, dict[str, float | int]] = {}
    for provider, row in grouped.iterrows():
        count = int(row["count"])
        target_sum = float(row["sum"])
        mean = target_sum / count if count else global_rate
        smoothed = (
            (target_sum + smoothing * global_rate) / (count + smoothing)
            if (count + smoothing) > 0.0
            else global_rate
        )
        provider_stats[str(provider)] = {
            "count": count,
            "mean": float(mean),
            "smoothed_rate": float(smoothed),
        }

    chapter_frame = pd.DataFrame(
        {"chapter": train_base["icd10_chapter"].to_numpy(), "amount": train_amounts.to_numpy()},
        index=train_base.index,
    )
    chapter_medians_series = chapter_frame.groupby("chapter")["amount"].median()
    global_med_series = chapter_frame["amount"].median()
    global_med = (
        float(global_med_series) if pd.notna(global_med_series) else 0.0
    )
    chapter_medians = {
        str(chapter): float(value)
        for chapter, value in chapter_medians_series.items()
        if pd.notna(value)
    }

    return {
        "version": _ENCODING_VERSION,
        "target_col": target_col,
        "smoothing": smoothing,
        "global_rate": float(global_rate),
        "global_med": global_med,
        "provider_stats": provider_stats,
        "chapter_amount_medians": chapter_medians,
    }


def _provider_rate_from_state(
    state: Mapping[str, Any], providers: pd.Series
) -> pd.Series:
    global_rate = float(state.get("global_rate", 0.0))
    provider_stats = state.get("provider_stats", {}) or {}
    rates: list[float] = []
    for provider in providers.tolist():
        stats = provider_stats.get(str(provider))
        if isinstance(stats, Mapping) and "smoothed_rate" in stats:
            rates.append(float(stats["smoothed_rate"]))
        else:
            rates.append(global_rate)
    return pd.Series(rates, index=providers.index, dtype="float64")


def _chapter_amount_ratio_from_state(
    state: Mapping[str, Any],
    chapters: pd.Series,
    amounts: pd.Series,
) -> pd.Series:
    global_med = float(state.get("global_med", 0.0))
    chapter_medians = state.get("chapter_amount_medians", {}) or {}
    medians: list[float] = []
    for chapter in chapters.tolist():
        median = chapter_medians.get(str(chapter), global_med)
        try:
            median_value = float(median)
        except (TypeError, ValueError):
            median_value = global_med
        medians.append(median_value)
    median_series = pd.Series(medians, index=chapters.index, dtype="float64")
    return _safe_divide(amounts, median_series)


def _training_inner_oof_provider_rate(
    provider: pd.Series,
    target: pd.Series,
    smoothing: float,
) -> pd.Series:
    """Deterministic leave-one-row-out rate for training rows.

    Each row's own label is removed from both its provider aggregate and the
    global prior before applying the smoothing formula. This is the default
    inner-OOF strategy so training rows cannot memorize their own outcome.
    """

    total_count = float(target.count())
    total_sum = float(target.sum())
    group = target.groupby(provider)
    group_count = provider.map(group.count()).astype("float64")
    group_sum = provider.map(group.sum()).astype("float64")

    count_without_self = group_count - 1.0
    sum_without_self = group_sum - target
    if total_count > 1.0:
        global_without_self = (total_sum - target) / (total_count - 1.0)
    else:
        global_without_self = pd.Series(0.0, index=target.index, dtype="float64")

    denominator = count_without_self + smoothing
    safe_denominator = denominator.where(denominator > 0.0, np.nan)
    rate = (
        sum_without_self + smoothing * global_without_self
    ) / safe_denominator
    rate = rate.fillna(global_without_self)
    return rate.clip(lower=0.0, upper=1.0)


def fit_apply_fold_encodings(
    train_df: pd.DataFrame,
    val_df: pd.DataFrame,
    target_col: str = "is_denied_or_queried",
    smoothing: float = 20.0,
    *,
    use_inner_oof: bool = True,
) -> tuple[pd.DataFrame, pd.DataFrame, dict[str, Any]]:
    """Fit target encodings on train only, then transform train/validation.

    ``use_inner_oof=True`` (default) computes training-row
    ``provider_oof_denial_rate`` with leave-one-row-out smoothing so a row's
    own label never enters its training feature. Set ``use_inner_oof=False``
    only when intentionally using the full-train smoothed provider rate.

    Validation targets are never read; changing them has zero effect on either
    returned frame or the fitted state.
    """

    smoothing_value = _validate_smoothing(smoothing)
    if "provider_id" not in train_df.columns:
        raise ValueError("train_df must contain 'provider_id' for provider encoding.")
    if "provider_id" not in val_df.columns:
        raise ValueError("val_df must contain 'provider_id' for provider encoding.")

    target = _validate_target(train_df, target_col)

    # Preserve original indexes while building trainer-only base features.
    train_base = _prepare_base_frame(train_df)
    val_base = _prepare_base_frame(val_df)

    train_provider = _extract_provider_series(train_df)
    val_provider = _extract_provider_series(val_df)
    train_amounts = _extract_amount_series(train_df, train_base)
    val_amounts = _extract_amount_series(val_df, val_base)

    state = _build_training_state(
        train_base,
        train_provider,
        train_amounts,
        target,
        target_col=target_col,
        smoothing=smoothing_value,
    )

    if use_inner_oof:
        train_provider_rate = _training_inner_oof_provider_rate(
            train_provider, target, smoothing_value
        )
    else:
        train_provider_rate = _provider_rate_from_state(state, train_provider)

    val_provider_rate = _provider_rate_from_state(state, val_provider)

    train_amount_ratio = _chapter_amount_ratio_from_state(
        state, train_base["icd10_chapter"], train_amounts
    )
    val_amount_ratio = _chapter_amount_ratio_from_state(
        state, val_base["icd10_chapter"], val_amounts
    )

    train_encoded = train_base.copy()
    train_encoded["provider_oof_denial_rate"] = train_provider_rate.astype("float32")
    train_encoded["icd10_oof_amount_ratio"] = train_amount_ratio.astype("float32")
    train_encoded = train_encoded.loc[:, ALL_FEATURES]
    for column in NUMERIC_FEATURES:
        train_encoded[column] = train_encoded[column].astype("float32")

    val_encoded = val_base.copy()
    val_encoded["provider_oof_denial_rate"] = val_provider_rate.astype("float32")
    val_encoded["icd10_oof_amount_ratio"] = val_amount_ratio.astype("float32")
    val_encoded = val_encoded.loc[:, ALL_FEATURES]
    for column in NUMERIC_FEATURES:
        val_encoded[column] = val_encoded[column].astype("float32")

    state["use_inner_oof"] = bool(use_inner_oof)
    return train_encoded, val_encoded, state


def apply_encoding_state(
    df: pd.DataFrame,
    state_dict: Mapping[str, Any],
) -> pd.DataFrame:
    """Apply a fitted encoding state to a single-row inference DataFrame.

    Accepts either raw claim columns (including ``provider_id``) or an
    already-built feature row. Output always has exactly ``ALL_FEATURES`` in
    canonical order.
    """

    if not isinstance(state_dict, Mapping):
        raise ValueError("state_dict must be a mapping produced by fit_apply_fold_encodings.")
    if "global_rate" not in state_dict or "global_med" not in state_dict:
        raise ValueError("state_dict is missing global_rate/global_med fallbacks.")

    base = _prepare_base_frame(df)
    if "provider_id" in df.columns:
        providers = _extract_provider_series(df)
    else:
        providers = pd.Series(_MISSING_CATEGORY, index=df.index, dtype="object")
    amounts = _extract_amount_series(df, base)

    provider_rate = _provider_rate_from_state(state_dict, providers)
    amount_ratio = _chapter_amount_ratio_from_state(
        state_dict, base["icd10_chapter"], amounts
    )

    out = base.copy()
    out["provider_oof_denial_rate"] = provider_rate.astype("float32")
    out["icd10_oof_amount_ratio"] = amount_ratio.astype("float32")
    for column in NUMERIC_FEATURES:
        out[column] = out[column].astype("float32")
    for column in CATEGORICAL_FEATURES:
        out[column] = _categorical_series(out, column)
    return out.loc[:, ALL_FEATURES]


__all__ = [
    "ALL_FEATURES",
    "CATEGORICAL_FEATURES",
    "NUMERIC_FEATURES",
    "apply_encoding_state",
    "build_base_features",
    "fit_apply_fold_encodings",
]
