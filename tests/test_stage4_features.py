"""Stage 4 verification tests for feature engineering and leakage-safe encoding."""

from __future__ import annotations

import math

import numpy as np
import pandas as pd
import pytest

import mediclaim_ml.features as features
from mediclaim_ml.features import (
    ALL_FEATURES,
    CATEGORICAL_FEATURES,
    NUMERIC_FEATURES,
    apply_encoding_state,
    build_base_features,
    fit_apply_fold_encodings,
)


def _base_rows() -> tuple[list[dict], list[dict]]:
    train_rows = [
        {
            "provider_id": "PROV-A",
            "payer_id": "PAY-1",
            "claim_type": "INPATIENT",
            "icd10_code": "E11.9",
            "hospital_tier": "TIER_2",
            "requested_amount": 100000.0,
            "sum_insured_remaining": 500000.0,
            "room_rent_claimed": 3000.0,
            "room_rent_cap": 5000.0,
            "days_since_inception": 100,
            "policy_waiting_period_days": 30,
            "ocr_chars_per_page": 900.0,
            "ocr_missing_prov_ratio": 0.0,
            "policy_top_dense_score": 0.85,
            "policy_top_sparse_score": 4.2,
            "policy_top1_rrf_margin": 0.02,
            "drug_severe_flag_count": 0,
            "prior_preauth_count_episode": 1,
            "is_denied_or_queried": 0,
        },
        {
            "provider_id": "PROV-A",
            "payer_id": "PAY-1",
            "claim_type": "INPATIENT",
            "icd10_code": "I10",
            "hospital_tier": "TIER_2",
            "requested_amount": 50000.0,
            "sum_insured_remaining": 200000.0,
            "room_rent_claimed": 2000.0,
            "room_rent_cap": 5000.0,
            "days_since_inception": 20,
            "policy_waiting_period_days": 30,
            "ocr_chars_per_page": 800.0,
            "ocr_missing_prov_ratio": 0.1,
            "policy_top_dense_score": 0.78,
            "policy_top_sparse_score": 3.5,
            "policy_top1_rrf_margin": 0.01,
            "drug_severe_flag_count": 1,
            "prior_preauth_count_episode": 0,
            "is_denied_or_queried": 1,
        },
        {
            "provider_id": "PROV-B",
            "payer_id": "PAY-2",
            "claim_type": "OUTPATIENT",
            "icd10_code": "M17.9",
            "hospital_tier": "TIER_1",
            "requested_amount": 20000.0,
            "sum_insured_remaining": 100000.0,
            "room_rent_claimed": 0.0,
            "room_rent_cap": 1000.0,
            "days_since_inception": None,
            "policy_waiting_period_days": 30,
            "ocr_chars_per_page": 400.0,
            "ocr_missing_prov_ratio": 0.2,
            "policy_top_dense_score": 0.65,
            "policy_top_sparse_score": 2.1,
            "policy_top1_rrf_margin": 0.0,
            "drug_severe_flag_count": 0,
            "prior_preauth_count_episode": 2,
            "is_denied_or_queried": 0,
        },
        {
            "provider_id": "PROV-C",
            "payer_id": None,
            "claim_type": "INPATIENT",
            "icd10_code": None,
            "hospital_tier": None,
            "requested_amount": 80000.0,
            "sum_insured_remaining": 0.0,
            "room_rent_claimed": 4000.0,
            "room_rent_cap": 4000.0,
            "days_since_inception": 50,
            "policy_waiting_period_days": 30,
            "ocr_chars_per_page": 1000.0,
            "ocr_missing_prov_ratio": 0.0,
            "policy_top_dense_score": 0.7,
            "policy_top_sparse_score": 3.0,
            "policy_top1_rrf_margin": 0.005,
            "drug_severe_flag_count": 2,
            "prior_preauth_count_episode": 0,
            "is_denied_or_queried": 1,
        },
    ]
    val_rows = [
        {
            "provider_id": "PROV-A",
            "payer_id": "PAY-1",
            "claim_type": "INPATIENT",
            "icd10_code": "E11.9",
            "hospital_tier": "TIER_2",
            "requested_amount": 120000.0,
            "sum_insured_remaining": 400000.0,
            "room_rent_claimed": 3500.0,
            "room_rent_cap": 5000.0,
            "days_since_inception": 90,
            "policy_waiting_period_days": 30,
            "ocr_chars_per_page": 700.0,
            "ocr_missing_prov_ratio": 0.05,
            "policy_top_dense_score": 0.8,
            "policy_top_sparse_score": 4.0,
            "policy_top1_rrf_margin": 0.015,
            "drug_severe_flag_count": 0,
            "prior_preauth_count_episode": 1,
            "is_denied_or_queried": 0,
        },
        {
            "provider_id": "PROV-UNSEEN",
            "payer_id": "PAY-3",
            "claim_type": "OUTPATIENT",
            "icd10_code": "Z99.9",
            "hospital_tier": "TIER_3",
            "requested_amount": 30000.0,
            "sum_insured_remaining": 150000.0,
            "room_rent_claimed": 0.0,
            "room_rent_cap": 2000.0,
            "days_since_inception": 15,
            "policy_waiting_period_days": 30,
            "ocr_chars_per_page": 500.0,
            "ocr_missing_prov_ratio": 0.3,
            "policy_top_dense_score": 0.6,
            "policy_top_sparse_score": 1.8,
            "policy_top1_rrf_margin": 0.0,
            "drug_severe_flag_count": 1,
            "prior_preauth_count_episode": 0,
            "is_denied_or_queried": 1,
        },
        {
            "provider_id": "PROV-B",
            "payer_id": "PAY-2",
            "claim_type": "INPATIENT",
            "icd10_code": "I10",
            "hospital_tier": "TIER_1",
            "requested_amount": 40000.0,
            "sum_insured_remaining": 0.0,
            "room_rent_claimed": 1500.0,
            "room_rent_cap": 0.0,
            "days_since_inception": None,
            "policy_waiting_period_days": 30,
            "ocr_chars_per_page": 650.0,
            "ocr_missing_prov_ratio": 0.0,
            "policy_top_dense_score": 0.72,
            "policy_top_sparse_score": 2.9,
            "policy_top1_rrf_margin": 0.01,
            "drug_severe_flag_count": 0,
            "prior_preauth_count_episode": 1,
            "is_denied_or_queried": 0,
        },
    ]
    return train_rows, val_rows


def _train_val_frames() -> tuple[pd.DataFrame, pd.DataFrame]:
    train_rows, val_rows = _base_rows()
    return pd.DataFrame(train_rows), pd.DataFrame(val_rows)


def test_exact_feature_contract_matches_requested_lists():
    assert NUMERIC_FEATURES == [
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
    assert CATEGORICAL_FEATURES == [
        "payer_id",
        "claim_type",
        "icd10_chapter",
        "hospital_tier",
    ]
    assert ALL_FEATURES == NUMERIC_FEATURES + CATEGORICAL_FEATURES

    train_df, val_df = _train_val_frames()
    base = build_base_features(train_df)
    train_encoded, val_encoded, state = fit_apply_fold_encodings(
        train_df, val_df, smoothing=20.0
    )
    inferred = apply_encoding_state(val_df.iloc[[0]].copy(), state)

    assert list(base.columns) == ALL_FEATURES
    assert list(train_encoded.columns) == ALL_FEATURES
    assert list(val_encoded.columns) == ALL_FEATURES
    assert list(inferred.columns) == ALL_FEATURES


def test_build_base_features_does_not_mutate_and_computes_expected_values():
    train_df, _ = _train_val_frames()
    original = train_df.copy(deep=True)

    base = build_base_features(train_df)

    pd.testing.assert_frame_equal(train_df, original)
    assert list(base.columns) == ALL_FEATURES
    assert base.index.equals(train_df.index)

    for column in NUMERIC_FEATURES:
        assert base[column].dtype == np.float32, column
    for column in CATEGORICAL_FEATURES:
        assert base[column].dtype == object, column
        assert not base[column].isna().any(), column

    row0 = base.iloc[0]
    assert row0["log_requested_amount"] == pytest.approx(math.log1p(100000.0))
    assert row0["amount_to_sum_insured_ratio"] == pytest.approx(100000.0 / 500000.0)
    assert row0["room_rent_to_cap_ratio"] == pytest.approx(3000.0 / 5000.0)
    assert row0["days_since_inception"] == pytest.approx(100.0)
    assert row0["waiting_period_slack_days"] == pytest.approx(70.0)
    assert row0["missing_policy_inception_flag"] == pytest.approx(0.0)
    assert row0["icd10_chapter"] == "E11"
    assert row0["ocr_chars_per_page"] == pytest.approx(900.0)
    assert row0["prior_preauth_count_episode"] == pytest.approx(1.0)

    # Row 2 has missing days_since_inception.
    row2 = base.iloc[2]
    assert np.isnan(row2["days_since_inception"])
    assert np.isnan(row2["waiting_period_slack_days"])
    assert row2["missing_policy_inception_flag"] == pytest.approx(1.0)
    assert row2["icd10_chapter"] == "M17"

    # Row 3 has missing categoricals/icd10_code and a zero sum-insured denominator.
    row3 = base.iloc[3]
    assert row3["payer_id"] == "UNK"
    assert row3["hospital_tier"] == "UNK"
    assert row3["icd10_chapter"] == "UNK"
    assert np.isnan(row3["amount_to_sum_insured_ratio"])
    assert not np.isinf(row3["amount_to_sum_insured_ratio"])


def test_zero_denominators_produce_nan_not_inf_and_log_clips_negative():
    df = pd.DataFrame(
        [
            {
                "requested_amount": -500.0,
                "sum_insured_remaining": 0.0,
                "room_rent_claimed": 1000.0,
                "room_rent_cap": 0.0,
                "days_since_inception": 10,
                "policy_waiting_period_days": 30,
                "icd10_code": "E11.9",
                "payer_id": "PAY-1",
                "claim_type": "INPATIENT",
                "hospital_tier": "TIER_2",
            },
            {
                "requested_amount": 1000.0,
                "sum_insured_remaining": 5000.0,
                "room_rent_claimed": 0.0,
                "room_rent_cap": 1000.0,
                "days_since_inception": 40,
                "policy_waiting_period_days": 30,
                "icd10_code": "I10",
                "payer_id": "PAY-1",
                "claim_type": "OUTPATIENT",
                "hospital_tier": "TIER_1",
            },
        ]
    )

    base = build_base_features(df)

    assert base.iloc[0]["log_requested_amount"] == pytest.approx(0.0)
    assert np.isnan(base.iloc[0]["amount_to_sum_insured_ratio"])
    assert np.isnan(base.iloc[0]["room_rent_to_cap_ratio"])
    assert not np.isinf(base.iloc[0]["amount_to_sum_insured_ratio"])
    assert not np.isinf(base.iloc[0]["room_rent_to_cap_ratio"])

    assert base.iloc[1]["amount_to_sum_insured_ratio"] == pytest.approx(0.2)
    assert base.iloc[1]["room_rent_to_cap_ratio"] == pytest.approx(0.0)
    assert base.iloc[1]["waiting_period_slack_days"] == pytest.approx(10.0)
    assert base.iloc[1]["missing_policy_inception_flag"] == pytest.approx(0.0)


def test_fold_encodings_have_zero_validation_target_leakage():
    train_df, val_df = _train_val_frames()
    modified_val = val_df.copy(deep=True)
    modified_val["is_denied_or_queried"] = 1 - modified_val["is_denied_or_queried"]

    train_a, val_a, state_a = fit_apply_fold_encodings(
        train_df, val_df, target_col="is_denied_or_queried", smoothing=20.0
    )
    train_b, val_b, state_b = fit_apply_fold_encodings(
        train_df, modified_val, target_col="is_denied_or_queried", smoothing=20.0
    )

    pd.testing.assert_frame_equal(train_a, train_b)
    pd.testing.assert_frame_equal(val_a, val_b)
    assert state_a == state_b
    assert list(val_a.columns) == ALL_FEATURES

    # Validation labels must not be required at all.
    val_without_target = val_df.drop(columns=["is_denied_or_queried"])
    _, val_c, state_c = fit_apply_fold_encodings(
        train_df, val_without_target, smoothing=20.0
    )
    pd.testing.assert_frame_equal(val_a, val_c)
    assert state_a == state_c


def test_smoothing_formula_inner_oof_and_unseen_fallbacks():
    train_df, val_df = _train_val_frames()
    train_encoded, val_encoded, state = fit_apply_fold_encodings(
        train_df, val_df, smoothing=20.0, use_inner_oof=True
    )

    global_rate = state["global_rate"]
    assert global_rate == pytest.approx(0.5)  # 2 of 4 train rows have target=1
    assert state["target_col"] == "is_denied_or_queried"
    assert state["smoothing"] == pytest.approx(20.0)
    assert state["use_inner_oof"] is True

    # Exact smoothing formula for PROV-A: count=2, mean=0.5.
    prov_a_stats = state["provider_stats"]["PROV-A"]
    assert prov_a_stats["count"] == 2
    assert prov_a_stats["mean"] == pytest.approx(0.5)
    expected_prov_a = (2 * 0.5 + 20.0 * global_rate) / (2 + 20.0)
    assert prov_a_stats["smoothed_rate"] == pytest.approx(expected_prov_a)

    # Validation uses the fitted smoothed rate for seen providers.
    val_prov_a = val_encoded.iloc[0]
    assert val_prov_a["provider_oof_denial_rate"] == pytest.approx(
        expected_prov_a, rel=1e-6
    )

    # Unseen provider and unseen icd10 chapter fall back to global values.
    unseen = val_encoded.iloc[1]
    assert unseen["icd10_chapter"] == "Z99"
    assert unseen["provider_oof_denial_rate"] == pytest.approx(
        global_rate, rel=1e-6
    )
    assert unseen["icd10_oof_amount_ratio"] == pytest.approx(
        30000.0 / state["global_med"], rel=1e-6
    )
    assert not np.isnan(unseen["provider_oof_denial_rate"])
    assert not np.isnan(unseen["icd10_oof_amount_ratio"])

    # Seen chapter ratio uses its own training median (only row 0 is E11).
    e11_median = 100000.0
    assert state["chapter_amount_medians"]["E11"] == pytest.approx(e11_median)
    assert val_encoded.iloc[0]["icd10_oof_amount_ratio"] == pytest.approx(
        120000.0 / e11_median, rel=1e-6
    )

    # Inner OOF training rates exclude each row's own label, so two rows at the
    # same provider with labels 0 and 1 receive different feature values.
    train_a_rates = list(
        train_encoded.loc[
            train_df["provider_id"] == "PROV-A", "provider_oof_denial_rate"
        ]
    )
    assert train_a_rates[0] != pytest.approx(train_a_rates[1])

    train_full, _, _ = fit_apply_fold_encodings(
        train_df, val_df, smoothing=20.0, use_inner_oof=False
    )
    full_a_rates = set(
        train_full.loc[
            train_df["provider_id"] == "PROV-A", "provider_oof_denial_rate"
        ].tolist()
    )
    assert len(full_a_rates) == 1
    assert next(iter(full_a_rates)) == pytest.approx(expected_prov_a, rel=1e-6)

    # All numeric outputs are float32 and categoricals have no missing values.
    for frame in (train_encoded, val_encoded):
        for column in NUMERIC_FEATURES:
            assert frame[column].dtype == np.float32, column
        for column in CATEGORICAL_FEATURES:
            assert frame[column].dtype == object, column
            assert not frame[column].isna().any(), column


def test_apply_encoding_state_single_row_seen_and_unseen():
    train_df, val_df = _train_val_frames()
    train_encoded, val_encoded, state = fit_apply_fold_encodings(
        train_df, val_df, smoothing=20.0
    )

    seen_row = val_df.iloc[[0]].copy()
    seen_features = apply_encoding_state(seen_row, state)
    assert list(seen_features.columns) == ALL_FEATURES
    assert len(seen_features) == 1
    assert seen_features.iloc[0]["provider_oof_denial_rate"] == pytest.approx(
        val_encoded.iloc[0]["provider_oof_denial_rate"], rel=1e-6
    )
    assert seen_features.iloc[0]["icd10_oof_amount_ratio"] == pytest.approx(
        val_encoded.iloc[0]["icd10_oof_amount_ratio"], rel=1e-6
    )

    unseen_row = val_df.iloc[[1]].copy()
    unseen_features = apply_encoding_state(unseen_row, state)
    assert list(unseen_features.columns) == ALL_FEATURES
    assert unseen_features.iloc[0]["provider_oof_denial_rate"] == pytest.approx(
        state["global_rate"], rel=1e-6
    )
    assert unseen_features.iloc[0]["icd10_oof_amount_ratio"] == pytest.approx(
        30000.0 / state["global_med"], rel=1e-6
    )
    assert not unseen_features.isna().any(axis=None)

    # A already-built base feature row without provider_id still applies safely:
    # provider falls back to global_rate, chapter median is still available.
    base_row = build_base_features(val_df.iloc[[0]].copy())
    base_inferred = apply_encoding_state(base_row, state)
    assert list(base_inferred.columns) == ALL_FEATURES
    assert base_inferred.iloc[0]["provider_oof_denial_rate"] == pytest.approx(
        state["global_rate"], rel=1e-6
    )
    assert base_inferred.iloc[0]["icd10_oof_amount_ratio"] == pytest.approx(
        120000.0 / state["chapter_amount_medians"]["E11"], rel=1e-6
    )

    # Zero-denominator ratios remain NaN and never become inf during inference.
    zero_den_val = val_df.iloc[[2]].copy()
    zero_features = apply_encoding_state(zero_den_val, state)
    assert np.isnan(zero_features.iloc[0]["amount_to_sum_insured_ratio"])
    assert np.isnan(zero_features.iloc[0]["room_rent_to_cap_ratio"])
    assert not np.isinf(zero_features.iloc[0]["amount_to_sum_insured_ratio"])
    assert not np.isinf(zero_features.iloc[0]["room_rent_to_cap_ratio"])

    with pytest.raises(ValueError):
        apply_encoding_state(seen_row, {"bad": "state"})
