"""Stage 5 verification tests for cross-validation and leakage guards."""

from __future__ import annotations

import numpy as np
import pandas as pd
import pytest

from mediclaim_ml.cv_strategy import (
    get_cv_splits,
    get_rolling_time_splits,
    get_temporal_split,
    summarize_folds,
    validate_no_entity_leakage,
)


def _synthetic_claims(
    n_patients: int = 24,
    repeats: int = 3,
) -> pd.DataFrame:
    """Ordered-timestamp claims with repeated patient IDs and stable labels."""

    n_rows = n_patients * repeats
    dates = pd.date_range("2024-01-01", periods=n_rows, freq="D")
    patient_ids = [f"PAT-{index % n_patients:03d}" for index in range(n_rows)]
    positive_patients = {f"PAT-{index:03d}" for index in range(10)}
    targets = [1 if patient in positive_patients else 0 for patient in patient_ids]
    return pd.DataFrame(
        {
            "claim_id": [f"CLM-{index:04d}" for index in range(n_rows)],
            "patient_id": patient_ids,
            "provider_id": [f"PROV-{index % 8:02d}" for index in range(n_rows)],
            "submitted_at": dates,
            "is_denied_or_queried": targets,
            "requested_amount": [1000.0 + 50.0 * index for index in range(n_rows)],
        }
    )


def test_temporal_split_is_chronological_and_untouched_boundary():
    df = _synthetic_claims()
    shuffled = df.sample(frac=1.0, random_state=42).reset_index(drop=True)
    original = shuffled.copy(deep=True)

    train_df, test_df = get_temporal_split(
        shuffled, date_col="submitted_at", test_fraction=0.2
    )

    pd.testing.assert_frame_equal(shuffled, original)
    assert len(train_df) == 57
    assert len(test_df) == 15
    assert len(train_df) + len(test_df) == len(df)
    assert pd.api.types.is_datetime64_any_dtype(train_df["submitted_at"])
    assert pd.api.types.is_datetime64_any_dtype(test_df["submitted_at"])
    assert train_df["submitted_at"].is_monotonic_increasing
    assert test_df["submitted_at"].is_monotonic_increasing
    assert train_df["submitted_at"].max() <= test_df["submitted_at"].min()
    assert validate_no_entity_leakage(
        train_df, test_df, check_groups=False, check_dates=True
    )

    assert set(train_df["claim_id"]).isdisjoint(set(test_df["claim_id"]))
    assert set(train_df["claim_id"]).union(set(test_df["claim_id"])) == set(
        df["claim_id"]
    )

    # String timestamps are parsed before sorting.
    string_df = shuffled.copy()
    string_df["submitted_at"] = string_df["submitted_at"].dt.strftime("%Y-%m-%d")
    str_train, str_test = get_temporal_split(
        string_df, date_col="submitted_at", test_fraction=0.25
    )
    assert pd.api.types.is_datetime64_any_dtype(str_train["submitted_at"])
    assert pd.api.types.is_datetime64_any_dtype(str_test["submitted_at"])
    assert str_train["submitted_at"].max() <= str_test["submitted_at"].min()
    assert len(str_test) == 18

    with pytest.raises(ValueError):
        get_temporal_split(df, test_fraction=0.0)
    with pytest.raises(ValueError):
        get_temporal_split(df, test_fraction=1.0)
    with pytest.raises(ValueError):
        get_temporal_split(df, date_col="missing_date")
    with pytest.raises(ValueError):
        get_temporal_split(df.iloc[[0]], test_fraction=0.2)


def test_stratified_group_cv_has_zero_patient_overlap_and_balanced_rates():
    df = _synthetic_claims()
    splits = get_cv_splits(
        df,
        target_col="is_denied_or_queried",
        group_col="patient_id",
        n_splits=5,
    )

    assert len(splits) == 5
    all_val_positions: list[int] = []
    val_positive_rates: list[float] = []
    for train_idx, val_idx in splits:
        assert len(train_idx) > 0
        assert len(val_idx) > 0
        assert np.intersect1d(train_idx, val_idx).size == 0
        assert len(train_idx) + len(val_idx) == len(df)

        train_part = df.iloc[train_idx]
        val_part = df.iloc[val_idx]
        assert set(train_part["patient_id"]).isdisjoint(
            set(val_part["patient_id"])
        )
        assert validate_no_entity_leakage(
            train_part,
            val_part,
            group_col="patient_id",
            check_groups=True,
            check_dates=False,
        )
        all_val_positions.extend(val_idx.tolist())
        val_positive_rates.append(float(val_part["is_denied_or_queried"].mean()))

    assert sorted(all_val_positions) == list(range(len(df)))
    overall_rate = float(df["is_denied_or_queried"].mean())
    assert max(val_positive_rates) - min(val_positive_rates) <= 0.2
    assert all(
        abs(rate - overall_rate) <= 0.2 for rate in val_positive_rates
    )

    repeated = get_cv_splits(df, n_splits=5)
    for (train_a, val_a), (train_b, val_b) in zip(splits, repeated):
        assert np.array_equal(train_a, train_b)
        assert np.array_equal(val_a, val_b)


def test_group_cv_raises_clear_errors_for_insufficient_groups_or_classes():
    too_few_groups = pd.DataFrame(
        {
            "patient_id": ["PAT-A"] * 6 + ["PAT-B"] * 6,
            "is_denied_or_queried": [0, 1] * 6,
        }
    )
    with pytest.raises(ValueError, match="unique groups"):
        get_cv_splits(too_few_groups, n_splits=5)

    too_few_in_class = pd.DataFrame(
        {
            "patient_id": [f"PAT-{index:02d}" for index in range(10)],
            "is_denied_or_queried": [1, 1, 1, 0, 0, 0, 0, 0, 0, 0],
        }
    )
    with pytest.raises(ValueError, match="class"):
        get_cv_splits(too_few_in_class, n_splits=5)

    valid = _synthetic_claims()
    with pytest.raises(ValueError):
        get_cv_splits(valid, n_splits=1)
    with pytest.raises(ValueError):
        get_cv_splits(valid, group_col="missing_group")
    missing_target = valid.copy()
    missing_target.loc[missing_target.index[0], "is_denied_or_queried"] = np.nan
    with pytest.raises(ValueError):
        get_cv_splits(missing_target, n_splits=5)


def test_rolling_time_splits_expand_chronologically_and_have_no_boundary_leakage():
    df = _synthetic_claims()
    shuffled = df.sample(frac=1.0, random_state=7).reset_index(drop=True)
    splits = get_rolling_time_splits(
        shuffled, date_col="submitted_at", n_splits=4
    )

    ordered = shuffled.copy()
    ordered["submitted_at"] = pd.to_datetime(ordered["submitted_at"])
    ordered = ordered.sort_values(
        "submitted_at", kind="mergesort"
    ).reset_index(drop=True)

    assert len(splits) == 4
    previous_train_size = 0
    for train_idx, val_idx in splits:
        assert len(train_idx) > 0
        assert len(val_idx) > 0
        assert np.intersect1d(train_idx, val_idx).size == 0
        assert train_idx.min() == 0
        assert train_idx.max() < val_idx.min()
        assert len(train_idx) > previous_train_size
        previous_train_size = len(train_idx)

        train_part = ordered.iloc[train_idx]
        val_part = ordered.iloc[val_idx]
        assert train_part["submitted_at"].max() <= val_part["submitted_at"].min()
        assert validate_no_entity_leakage(
            train_part,
            val_part,
            check_groups=False,
            check_dates=True,
        )

    with pytest.raises(ValueError):
        get_rolling_time_splits(df.iloc[:4], n_splits=4)
    with pytest.raises(ValueError):
        get_rolling_time_splits(df, n_splits=1)


def test_validate_no_entity_leakage_detects_group_and_temporal_violations():
    df = _synthetic_claims()
    splits = get_cv_splits(df, n_splits=5)
    train_idx, val_idx = splits[0]
    train_part = df.iloc[train_idx].copy()
    val_part = df.iloc[val_idx].copy()

    assert validate_no_entity_leakage(
        train_part, val_part, check_groups=True, check_dates=False
    )
    assert validate_no_entity_leakage(
        train_part, val_part, check_entity=True, check_temporal=False
    )

    leaked_val = val_part.copy()
    leaked_val.iloc[0, leaked_val.columns.get_loc("patient_id")] = (
        train_part.iloc[0]["patient_id"]
    )
    with pytest.raises(AssertionError, match="Entity leakage"):
        validate_no_entity_leakage(
            train_part, leaked_val, check_groups=True, check_dates=False
        )

    time_train, time_val = get_temporal_split(df, test_fraction=0.2)
    assert validate_no_entity_leakage(
        time_train, time_val, check_groups=False, check_dates=True
    )
    assert validate_no_entity_leakage(
        time_train, time_val, check_entity=False, check_temporal=True
    )

    earlier_val = time_val.copy()
    earlier_val.iloc[0, earlier_val.columns.get_loc("submitted_at")] = (
        time_train["submitted_at"].min() - pd.Timedelta(days=5)
    )
    with pytest.raises(AssertionError, match="Temporal leakage"):
        validate_no_entity_leakage(
            time_train, earlier_val, check_groups=False, check_dates=True
        )

    # Disabling both axes makes the validator a no-op true assertion.
    assert validate_no_entity_leakage(
        train_part, leaked_val, check_groups=False, check_dates=False
    )


def test_summarize_folds_prints_and_returns_size_rate_group_diagnostics(capsys):
    df = _synthetic_claims()
    splits = get_cv_splits(df, n_splits=5)

    summaries = summarize_folds(
        df, splits, target_col="is_denied_or_queried", group_col="patient_id"
    )
    output = capsys.readouterr().out

    assert len(summaries) == 5
    for fold_index, (summary, (train_idx, val_idx)) in enumerate(
        zip(summaries, splits)
    ):
        val_part = df.iloc[val_idx]
        train_part = df.iloc[train_idx]
        assert summary["fold"] == fold_index
        assert summary["train_size"] == len(train_part)
        assert summary["val_size"] == len(val_part)
        assert summary["train_size"] + summary["val_size"] == len(df)
        assert summary["train_positive_rate"] == pytest.approx(
            float(train_part["is_denied_or_queried"].mean())
        )
        assert summary["val_positive_rate"] == pytest.approx(
            float(val_part["is_denied_or_queried"].mean())
        )
        assert summary["train_unique_groups"] == train_part["patient_id"].nunique()
        assert summary["val_unique_groups"] == val_part["patient_id"].nunique()

    assert "Fold 0:" in output
    assert "val_size=" in output
    assert "val_positive_rate=" in output
    assert "val_unique_groups=" in output
