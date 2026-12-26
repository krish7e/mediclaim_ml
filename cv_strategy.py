"""Stage 5 cross-validation strategy and leakage guards for MediClaim.

The project uses three complementary validation strategies:

* A chronological hold-out split where the newest rows stay untouched for
  calibration and final testing.
* Patient-grouped, class-stratified K-fold splits for model selection.
* Rolling-origin time-series splits for temporal / quarter-over-quarter drift
  checks.

The helpers in this module never mutate caller DataFrames and fail loudly when
the data cannot support the requested split.
"""

from __future__ import annotations

import math
from collections.abc import Iterable, Sequence
from numbers import Real
from typing import Any

import numpy as np
import pandas as pd
from sklearn.model_selection import StratifiedGroupKFold, TimeSeriesSplit

# ---------------------------------------------------------------------------
# Validation helpers
# ---------------------------------------------------------------------------
def _require_dataframe(df: Any, name: str) -> None:
    if not isinstance(df, pd.DataFrame):
        raise TypeError(f"{name} must be a pandas DataFrame.")


def _require_columns(df: pd.DataFrame, columns: Sequence[str], *, frame_name: str) -> None:
    missing = [column for column in columns if column not in df.columns]
    if missing:
        raise ValueError(
            f"{frame_name} is missing required column(s): {', '.join(missing)}."
        )


def _parse_timestamp_series(series: pd.Series, *, column: str) -> pd.Series:
    parsed = pd.to_datetime(series, errors="coerce")
    if parsed.isna().any():
        bad_count = int(parsed.isna().sum())
        raise ValueError(
            f"{column!r} contains {bad_count} missing or unparseable timestamp(s)."
        )
    return parsed


def _validate_n_splits(n_splits: Any) -> int:
    if isinstance(n_splits, bool) or not isinstance(n_splits, (int, np.integer)):
        raise ValueError("n_splits must be an integer >= 2.")
    value = int(n_splits)
    if value < 2:
        raise ValueError("n_splits must be an integer >= 2.")
    return value


def _validate_fraction(value: Any, name: str) -> float:
    if isinstance(value, bool) or not isinstance(value, Real):
        raise ValueError(f"{name} must be a number strictly between 0 and 1.")
    fraction = float(value)
    if not math.isfinite(fraction) or not 0.0 < fraction < 1.0:
        raise ValueError(f"{name} must be strictly between 0 and 1.")
    return fraction


def _sorted_chronologically(df: pd.DataFrame, date_col: str) -> pd.DataFrame:
    """Return a copy sorted by parsed timestamps using a stable sort."""

    working = df.copy()
    parsed = _parse_timestamp_series(working[date_col], column=date_col)
    working[date_col] = parsed
    return working.sort_values(date_col, kind="mergesort").reset_index(drop=True)


def _positive_rate(values: pd.Series) -> float:
    numeric = pd.to_numeric(values, errors="coerce")
    if numeric.isna().any():
        raise ValueError("target column contains missing or non-numeric values.")
    if len(numeric) == 0:
        return 0.0
    return float(numeric.astype("float64").mean())


# ---------------------------------------------------------------------------
# 1. Chronological hold-out split
# ---------------------------------------------------------------------------
def get_temporal_split(
    df: pd.DataFrame,
    date_col: str = "submitted_at",
    test_fraction: float = 0.2,
) -> tuple[pd.DataFrame, pd.DataFrame]:
    """Split ``df`` chronologically, keeping the newest rows as the test set.

    The returned train and test frames are sorted ascending by ``date_col``
    (parsed to datetime) and are new copies; the input frame is not mutated.
    The test set has ``ceil(len(df) * test_fraction)`` rows (at least one and
    always leaving at least one training row).
    """

    _require_dataframe(df, "df")
    _require_columns(df, [date_col], frame_name="df")
    fraction = _validate_fraction(test_fraction, "test_fraction")
    if len(df) < 2:
        raise ValueError("get_temporal_split requires at least two rows.")

    ordered = _sorted_chronologically(df, date_col)
    n_rows = len(ordered)
    n_test = max(1, int(math.ceil(n_rows * fraction)))
    n_test = min(n_test, n_rows - 1)
    split_index = n_rows - n_test

    train_df = ordered.iloc[:split_index].copy()
    test_df = ordered.iloc[split_index:].copy()
    return train_df, test_df


# ---------------------------------------------------------------------------
# 2. Patient-grouped stratified K-fold
# ---------------------------------------------------------------------------
def get_cv_splits(
    train_df: pd.DataFrame,
    target_col: str = "is_denied_or_queried",
    group_col: str = "patient_id",
    n_splits: int = 5,
) -> list[tuple[np.ndarray, np.ndarray]]:
    """Return StratifiedGroupKFold ``(train_idx, val_idx)`` positional splits.

    Class ratios are stratified while all rows for a ``group_col`` value stay
    in exactly one fold. Raises a clear error when there are fewer unique
    groups than ``n_splits`` or any class has fewer than ``n_splits`` members.
    """

    _require_dataframe(train_df, "train_df")
    _require_columns(
        train_df, [target_col, group_col], frame_name="train_df"
    )
    splits_count = _validate_n_splits(n_splits)
    if train_df.empty:
        raise ValueError("train_df must not be empty.")

    target = train_df[target_col]
    if target.isna().any():
        raise ValueError(f"Target column {target_col!r} contains missing values.")

    groups = train_df[group_col]
    if groups.isna().any():
        raise ValueError(f"Group column {group_col!r} contains missing values.")

    unique_groups = int(groups.nunique(dropna=True))
    if unique_groups < splits_count:
        raise ValueError(
            f"StratifiedGroupKFold requires at least {splits_count} unique "
            f"groups in {group_col!r}; found {unique_groups}."
        )

    class_counts = target.value_counts(dropna=True)
    undersized = {
        str(label): int(count)
        for label, count in class_counts.items()
        if int(count) < splits_count
    }
    if undersized:
        details = ", ".join(
            f"{label!r}: {count}" for label, count in sorted(undersized.items())
        )
        raise ValueError(
            f"Every target class needs at least {splits_count} members for "
            f"{splits_count}-fold CV; insufficient class counts: {details}."
        )

    splitter = StratifiedGroupKFold(n_splits=splits_count)
    splits = [
        (np.asarray(train_idx), np.asarray(val_idx))
        for train_idx, val_idx in splitter.split(
            train_df, y=target, groups=groups
        )
    ]
    return splits


# ---------------------------------------------------------------------------
# 3. Rolling-origin time-series splits
# ---------------------------------------------------------------------------
def get_rolling_time_splits(
    df: pd.DataFrame,
    date_col: str = "submitted_at",
    n_splits: int = 4,
) -> list[tuple[np.ndarray, np.ndarray]]:
    """Return sorted-position TimeSeriesSplit indices for drift validation.

    The input frame is sorted chronologically by parsed ``date_col`` without
    mutating the caller's frame. Returned indices are positional indices into
    that chronologically sorted frame and can be applied with ``.iloc``.
    """

    _require_dataframe(df, "df")
    _require_columns(df, [date_col], frame_name="df")
    splits_count = _validate_n_splits(n_splits)
    if len(df) < splits_count + 1:
        raise ValueError(
            f"TimeSeriesSplit with n_splits={splits_count} requires at least "
            f"{splits_count + 1} rows; found {len(df)}."
        )

    ordered = _sorted_chronologically(df, date_col)
    splitter = TimeSeriesSplit(n_splits=splits_count)
    return [
        (np.asarray(train_idx), np.asarray(val_idx))
        for train_idx, val_idx in splitter.split(ordered)
    ]


# ---------------------------------------------------------------------------
# 4. Leakage validation
# ---------------------------------------------------------------------------
def validate_no_entity_leakage(
    train_df: pd.DataFrame,
    val_df: pd.DataFrame,
    group_col: str = "patient_id",
    date_col: str = "submitted_at",
    check_groups: bool = True,
    check_dates: bool = False,
    *,
    check_entity: bool | None = None,
    check_temporal: bool | None = None,
) -> bool:
    """Assert that train/validation frames do not leak across the chosen axis.

    Parameters
    ----------
    check_groups / check_entity:
        When enabled (default), assert that no non-null ``group_col`` value
        appears in both frames.
    check_dates / check_temporal:
        When enabled, assert ``max(train[date_col]) <= min(val[date_col])``.

    Returns ``True`` when all enabled checks pass; raises ``AssertionError``
    with a diagnostic message when leakage is detected.
    """

    _require_dataframe(train_df, "train_df")
    _require_dataframe(val_df, "val_df")

    if check_entity is not None:
        check_groups = bool(check_entity)
    if check_temporal is not None:
        check_dates = bool(check_temporal)

    if check_groups:
        _require_columns(
            train_df, [group_col], frame_name="train_df"
        )
        _require_columns(
            val_df, [group_col], frame_name="val_df"
        )
        train_groups = {
            value for value in train_df[group_col].tolist() if not pd.isna(value)
        }
        val_groups = {
            value for value in val_df[group_col].tolist() if not pd.isna(value)
        }
        overlap = train_groups.intersection(val_groups)
        if overlap:
            sample = sorted((str(value) for value in overlap))[:5]
            raise AssertionError(
                f"Entity leakage detected: {len(overlap)} {group_col!r} value(s) "
                f"appear in both train and validation (examples: {sample})."
            )

    if check_dates:
        _require_columns(
            train_df, [date_col], frame_name="train_df"
        )
        _require_columns(
            val_df, [date_col], frame_name="val_df"
        )
        if train_df.empty or val_df.empty:
            raise ValueError(
                "Temporal leakage check requires non-empty train and validation frames."
            )
        train_dates = _parse_timestamp_series(
            train_df[date_col], column=date_col
        )
        val_dates = _parse_timestamp_series(
            val_df[date_col], column=date_col
        )
        max_train = train_dates.max()
        min_val = val_dates.min()
        if not max_train <= min_val:
            raise AssertionError(
                f"Temporal leakage detected: max(train {date_col!r})="
                f"{max_train.isoformat()} > min(val {date_col!r})="
                f"{min_val.isoformat()}."
            )

    return True


# ---------------------------------------------------------------------------
# 5. Fold diagnostics
# ---------------------------------------------------------------------------
def summarize_folds(
    train_df: pd.DataFrame,
    splits: Iterable[tuple[Sequence[int], Sequence[int]]],
    target_col: str = "is_denied_or_queried",
    group_col: str = "patient_id",
) -> list[dict[str, Any]]:
    """Print per-fold size, positive rate, and unique group counts.

    Returns the same diagnostics as a list of dictionaries for programmatic
    inspection/logging.
    """

    _require_dataframe(train_df, "train_df")
    _require_columns(
        train_df, [target_col, group_col], frame_name="train_df"
    )

    summaries: list[dict[str, Any]] = []
    for fold_index, (train_idx, val_idx) in enumerate(splits):
        train_positions = np.asarray(train_idx, dtype=int)
        val_positions = np.asarray(val_idx, dtype=int)
        train_part = train_df.iloc[train_positions]
        val_part = train_df.iloc[val_positions]

        train_positive_rate = _positive_rate(train_part[target_col])
        val_positive_rate = _positive_rate(val_part[target_col])
        train_unique_groups = int(train_part[group_col].nunique(dropna=True))
        val_unique_groups = int(val_part[group_col].nunique(dropna=True))

        summary: dict[str, Any] = {
            "fold": fold_index,
            "train_size": int(len(train_part)),
            "val_size": int(len(val_part)),
            "train_positive_rate": train_positive_rate,
            "val_positive_rate": val_positive_rate,
            "train_unique_groups": train_unique_groups,
            "val_unique_groups": val_unique_groups,
        }
        summaries.append(summary)

        print(
            f"Fold {fold_index}: "
            f"train_size={summary['train_size']}, "
            f"val_size={summary['val_size']}, "
            f"train_positive_rate={train_positive_rate:.4f}, "
            f"val_positive_rate={val_positive_rate:.4f}, "
            f"train_unique_groups={train_unique_groups}, "
            f"val_unique_groups={val_unique_groups}"
        )

    return summaries


__all__ = [
    "get_cv_splits",
    "get_rolling_time_splits",
    "get_temporal_split",
    "summarize_folds",
    "validate_no_entity_leakage",
]
