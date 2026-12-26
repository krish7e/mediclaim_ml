"""Stage 7 verification tests for calibration, thresholding, and SHAP explainability."""

from __future__ import annotations

import json
import math
import warnings

import joblib
import lightgbm as lgb
import numpy as np
import pandas as pd
import pytest
from pydantic import ValidationError
from sklearn.calibration import CalibratedClassifierCV
from sklearn.metrics import log_loss

import mediclaim_ml.config as config
from mediclaim_ml.calibrate_explain import (
    CALIBRATOR_FILENAME,
    RiskExplainer,
    _select_positive_shap_matrix,
    calibrate_and_save,
    compute_ece,
    format_shap_for_explainer_llm,
    recommend_thresholds,
)
from mediclaim_ml.features import (
    ALL_FEATURES,
    CATEGORICAL_FEATURES,
    NUMERIC_FEATURES,
)
from mediclaim_ml.schemas import MlRiskOutput, ShapDriver
from mediclaim_ml.train_risk_model import METADATA_FILENAME, _prep_dtypes


def _synthetic_claims(n_rows: int = 420) -> pd.DataFrame:
    """Balanced, learnable synthetic feature frame with chronological dates."""

    rng = np.random.default_rng(707)
    signal = rng.normal(size=n_rows)
    requested = np.expm1(np.clip(signal * 0.35 + rng.normal(scale=0.5, size=n_rows), -2, 4))
    requested = np.maximum(requested, 100.0)

    payers = [f"PAY-{index % 5}" for index in range(n_rows)]
    claim_types = [
        "INPATIENT" if index % 3 == 0 else "OUTPATIENT" for index in range(n_rows)
    ]
    icd10_chapters = [["E11", "I10", "M17", "J18"][index % 4] for index in range(n_rows)]
    tiers = [f"TIER_{index % 3 + 1}" for index in range(n_rows)]
    # Ensure training data contains the explicit missing-category marker.
    payers[5] = None
    tiers[6] = None

    # Pairwise labels guarantee exact class balance in every contiguous even
    # half while still being learnable from the signal-backed amount feature.
    labels = np.zeros(n_rows, dtype="int64")
    for start in range(0, n_rows, 2):
        pair_signal = signal[start : start + 2] + 0.2 * rng.normal(size=2)
        labels[start + int(np.argmax(pair_signal))] = 1

    frame = pd.DataFrame(
        {
            "log_requested_amount": np.log1p(requested),
            "amount_to_sum_insured_ratio": rng.uniform(0.01, 0.5, size=n_rows),
            "room_rent_to_cap_ratio": rng.uniform(0.2, 1.5, size=n_rows),
            "days_since_inception": rng.integers(10, 500, size=n_rows).astype("float64"),
            "waiting_period_slack_days": rng.normal(80.0, 40.0, size=n_rows),
            "missing_policy_inception_flag": (rng.random(n_rows) < 0.1).astype("float32"),
            "ocr_chars_per_page": rng.uniform(500.0, 1500.0, size=n_rows),
            "ocr_missing_prov_ratio": rng.uniform(0.0, 0.25, size=n_rows),
            "policy_top_dense_score": rng.uniform(0.55, 0.95, size=n_rows),
            "policy_top_sparse_score": rng.uniform(1.5, 5.0, size=n_rows),
            "policy_top1_rrf_margin": rng.uniform(0.0, 0.04, size=n_rows),
            "drug_severe_flag_count": rng.integers(0, 3, size=n_rows).astype("float64"),
            "prior_preauth_count_episode": rng.integers(0, 4, size=n_rows).astype("float64"),
            "provider_oof_denial_rate": rng.uniform(0.05, 0.35, size=n_rows),
            "icd10_oof_amount_ratio": rng.uniform(0.5, 1.8, size=n_rows),
            "payer_id": payers,
            "claim_type": claim_types,
            "icd10_chapter": icd10_chapters,
            "hospital_tier": tiers,
            "submitted_at": pd.date_range("2024-01-01", periods=n_rows, freq="D"),
            "is_denied_or_queried": labels,
        }
    )
    return frame


@pytest.fixture(scope="module")
def base_bundle():
    frame = _synthetic_claims(420)
    prepared = _prep_dtypes(frame.loc[:, ALL_FEATURES])
    model = lgb.LGBMClassifier(
        n_estimators=25,
        num_leaves=7,
        learning_rate=0.05,
        min_child_samples=10,
        random_state=707,
        n_jobs=1,
        verbosity=-1,
    )
    model.fit(prepared.iloc[:300], frame["is_denied_or_queried"].iloc[:300])

    calib_df = frame.iloc[300:].reset_index(drop=True)
    # Exercise unseen categories and NaNs in the calibration/test halves.
    calib_df.loc[calib_df.index % 2 == 0, "payer_id"] = "PAY-UNSEEN"
    calib_df.loc[calib_df.index % 5 == 0, "claim_type"] = "NEW-CLAIM-TYPE"
    calib_df.loc[0, "icd10_oof_amount_ratio"] = np.nan
    calib_df.loc[1, "ocr_chars_per_page"] = np.nan
    calib_df.loc[2, "hospital_tier"] = None
    return {"frame": frame, "prepared": prepared, "model": model, "calib_df": calib_df}


def test_compute_ece_bounds_and_known_values():
    assert compute_ece([0, 0, 1, 1], [0.05, 0.05, 0.95, 0.95]) == pytest.approx(0.05)
    assert compute_ece([0, 1], [1.0, 0.0]) == pytest.approx(1.0)
    assert compute_ece([0, 1], [0.0, 1.0]) == pytest.approx(0.0)

    rng = np.random.default_rng(123)
    y = rng.integers(0, 2, size=200)
    probs = rng.random(200)
    ece = compute_ece(y, probs, n_bins=10)
    assert isinstance(ece, float)
    assert 0.0 <= ece <= 1.0

    # Manual equal-width bin calculation over four bins of width 0.25.
    y_small = np.array([0.0, 0.0, 1.0, 1.0])
    p_small = np.array([0.1, 0.4, 0.6, 0.9])
    expected = 0.25 * (
        abs(0.0 - 0.1) + abs(0.0 - 0.4) + abs(1.0 - 0.6) + abs(1.0 - 0.9)
    )
    assert compute_ece(y_small, p_small, n_bins=4) == pytest.approx(expected)

    with pytest.raises(ValueError):
        compute_ece([0, 1], [0.2])
    with pytest.raises(ValueError):
        compute_ece([0, 1], [0.2, 1.2])
    with pytest.raises(ValueError):
        compute_ece([], [], n_bins=10)
    with pytest.raises(ValueError):
        compute_ece([0, 1], [0.2, 0.8], n_bins=0)


def test_calibrate_and_save_frozen_estimator_no_deprecation_and_metadata(
    base_bundle, tmp_path
):
    model = base_bundle["model"]
    calib_df = base_bundle["calib_df"]
    metadata_path = tmp_path / METADATA_FILENAME
    metadata_path.write_text(
        json.dumps({"existing_key": "preserve-me", "model_version": config.MODEL_VERSION}),
        encoding="utf-8",
    )

    with warnings.catch_warnings(record=True) as caught:
        warnings.simplefilter("always")
        result = calibrate_and_save(
            model,
            calib_df,
            target_col="is_denied_or_queried",
            method="sigmoid",
            artifact_dir=tmp_path,
            verbose=False,
        )

    deprecations = [
        warning
        for warning in caught
        if issubclass(warning.category, (DeprecationWarning, FutureWarning))
    ]
    assert deprecations == []
    assert not any("prefit" in str(warning.message).lower() for warning in caught)

    report = result["calibration_report"]
    assert report["requested_method"] == "sigmoid"
    assert report["effective_method"] == "sigmoid"
    assert report["method"] == "sigmoid"
    assert report["fell_back_to_sigmoid"] is False
    assert report["n_calib_rows"] == 120
    assert report["n_calibration_fit"] == 60
    assert report["n_test"] == 60
    assert report["n_calibration_test"] == 60

    for metric_group in ("raw_metrics", "calibrated_metrics"):
        metrics = report[metric_group]
        assert 0.0 <= metrics["brier_score"] <= 1.0
        assert 0.0 <= metrics["ece"] <= 1.0
        assert math.isfinite(metrics["log_loss"])
        assert metrics["log_loss"] >= 0.0
        assert metrics["n_samples"] == 60
        assert metrics["brier"] == pytest.approx(metrics["brier_score"])
        assert metrics["expected_calibration_error"] == pytest.approx(metrics["ece"])

    # Verify metrics were computed on the returned untouched test-half predictions.
    y_test = result["y_test"]
    cal_probs = result["calibrated_test_probs"]
    assert y_test.shape == cal_probs.shape == (60,)
    assert np.all((cal_probs >= 0.0) & (cal_probs <= 1.0))
    clipped = np.clip(cal_probs, 1e-6, 1.0 - 1e-6)
    assert report["calibrated_metrics"]["brier_score"] == pytest.approx(
        float(np.mean((y_test - cal_probs) ** 2))
    )
    assert report["calibrated_metrics"]["log_loss"] == pytest.approx(
        float(log_loss(y_test, clipped, labels=[0, 1]))
    )
    assert report["calibrated_metrics"]["ece"] == pytest.approx(
        compute_ece(y_test, cal_probs)
    )

    calibrator_path = tmp_path / CALIBRATOR_FILENAME
    assert calibrator_path.is_file()
    loaded = joblib.load(calibrator_path)
    assert isinstance(loaded, CalibratedClassifierCV)
    assert loaded.method == "sigmoid"
    assert hasattr(loaded, "calibrated_classifiers_")
    X_check = _prep_model_features_for_test(model, calib_df.iloc[60:])
    assert loaded.predict_proba(X_check).shape == (60, 2)

    metadata = json.loads(metadata_path.read_text(encoding="utf-8"))
    assert metadata["existing_key"] == "preserve-me"
    assert metadata["model_version"] == config.MODEL_VERSION
    assert metadata["calibration_report"] == report
    assert metadata["calibrator_file"] == CALIBRATOR_FILENAME
    assert metadata["calibration_history"][-1]["effective_method"] == "sigmoid"
    assert {path.name for path in tmp_path.iterdir()} == {
        CALIBRATOR_FILENAME,
        METADATA_FILENAME,
    }


def _prep_model_features_for_test(model, frame: pd.DataFrame) -> pd.DataFrame:
    from mediclaim_ml.calibrate_explain import _prepare_model_features

    return _prepare_model_features(frame, model)


def test_calibration_method_fallbacks_and_temperature(base_bundle, tmp_path):
    model = base_bundle["model"]
    calib_df = base_bundle["calib_df"]

    with pytest.warns(UserWarning, match="Isotonic calibration requires"):
        iso_result = calibrate_and_save(
            model,
            calib_df,
            method="isotonic",
            artifact_dir=tmp_path / "iso_small",
            verbose=False,
        )
    assert iso_result["report"]["requested_method"] == "isotonic"
    assert iso_result["report"]["effective_method"] == "sigmoid"
    assert iso_result["report"]["fell_back_to_sigmoid"] is True
    assert iso_result["report"]["warning"] is not None
    assert joblib.load(tmp_path / "iso_small" / CALIBRATOR_FILENAME).method == "sigmoid"

    temp_result = calibrate_and_save(
        model,
        calib_df,
        method="temperature",
        artifact_dir=tmp_path / "temperature",
        verbose=False,
    )
    assert temp_result["report"]["requested_method"] == "temperature"
    assert temp_result["report"]["effective_method"] == "temperature"
    assert temp_result["report"]["fell_back_to_sigmoid"] is False
    assert joblib.load(tmp_path / "temperature" / CALIBRATOR_FILENAME).method == "temperature"

    with pytest.raises(ValueError):
        calibrate_and_save(
            model,
            calib_df,
            method="not-a-method",
            artifact_dir=tmp_path / "invalid",
            verbose=False,
        )

    # At >= 1000 calibration-fit rows, isotonic is used without fallback.
    large_calib = pd.concat([calib_df] * 17, ignore_index=True)
    large_calib["submitted_at"] = pd.date_range(
        "2025-01-01", periods=len(large_calib), freq="min"
    )
    with warnings.catch_warnings(record=True) as caught:
        warnings.simplefilter("always")
        large_result = calibrate_and_save(
            model,
            large_calib,
            method="isotonic",
            artifact_dir=tmp_path / "iso_large",
            verbose=False,
        )
    assert large_result["report"]["n_calibration_fit"] >= 1000
    assert large_result["report"]["requested_method"] == "isotonic"
    assert large_result["report"]["effective_method"] == "isotonic"
    assert large_result["report"]["fell_back_to_sigmoid"] is False
    assert not any(
        issubclass(warning.category, UserWarning)
        and "Isotonic calibration requires" in str(warning.message)
        for warning in caught
    )


def test_recommend_thresholds_sweeps_metrics_and_costs():
    y = np.array([0, 0, 0, 0, 1, 1, 1, 1])
    probs = np.array([0.05, 0.2, 0.4, 0.7, 0.5, 0.8, 0.9, 0.95])
    result = recommend_thresholds(
        y, probs, cost_false_negative=5.0, cost_false_positive=1.0
    )

    assert isinstance(result, dict)
    rows = result["thresholds"]
    assert rows == result["candidates"] == result["sweep"]
    assert len(rows) == 101
    thresholds = [row["threshold"] for row in rows]
    assert thresholds == sorted(thresholds)
    assert thresholds[0] == 0.0 and thresholds[-1] == 1.0

    for row in rows:
        assert 0.0 <= row["precision"] <= 1.0
        assert 0.0 <= row["recall"] <= 1.0
        assert 0.0 <= row["alert_volume_rate"] <= 1.0
        assert row["alert_rate"] == pytest.approx(row["alert_volume_rate"])
        assert row["flagged_count"] == row["true_positives"] + row["false_positives"]
        expected_cost = 5.0 * row["false_negatives"] + 1.0 * row["false_positives"]
        assert row["expected_cost"] == pytest.approx(expected_cost)
        assert row["expected_cost_per_claim"] == pytest.approx(expected_cost / len(y))

    row_at_half = result["by_threshold"]["0.50"]
    assert row_at_half["threshold"] == 0.5
    assert row_at_half["precision"] == pytest.approx(4.0 / 5.0)
    assert row_at_half["recall"] == pytest.approx(1.0)
    assert row_at_half["alert_volume_rate"] == pytest.approx(5.0 / 8.0)
    assert row_at_half["expected_cost"] == pytest.approx(1.0)

    best_cost = min(row["expected_cost"] for row in rows)
    assert result["recommended"]["expected_cost"] == pytest.approx(best_cost)
    assert result["recommended_threshold"] == result["recommended"]["threshold"]
    assert result["cost_optimal_threshold"] == result["recommended_threshold"]
    assert 0.0 <= result["green_max_risk"] <= result["red_min_risk"] <= 1.0
    assert result["routing_recommendation"]["green_max_risk"] == result["green_max_risk"]
    assert result["routing_recommendation"]["red_min_risk"] == result["red_min_risk"]
    assert "IRDAI" in result["note"]

    with pytest.raises(ValueError):
        recommend_thresholds([0, 1], [0.2])
    with pytest.raises(ValueError):
        recommend_thresholds([0, 1], [0.2, 0.8], cost_false_negative=-1.0)


def test_shap_shape_normalization_handles_list_3d_and_2d():
    expected = np.array([[0.2, -1.5, 0.8, -0.3]])
    negative = np.full_like(expected, 0.1)

    from_list = _select_positive_shap_matrix([negative, expected], 1, 4)
    from_3d = _select_positive_shap_matrix(
        np.stack([negative, expected], axis=2), 1, 4
    )
    from_2d = _select_positive_shap_matrix(expected, 1, 4)
    assert np.allclose(from_list, expected)
    assert np.allclose(from_3d, expected)
    assert np.allclose(from_2d, expected)

    with pytest.raises(ValueError):
        _select_positive_shap_matrix(np.zeros((1, 3)), 1, 4)


def test_risk_explainer_nan_unseen_categories_and_schema(base_bundle, tmp_path):
    model = base_bundle["model"]
    calib_df = base_bundle["calib_df"]
    calibration = calibrate_and_save(
        model,
        calib_df,
        artifact_dir=tmp_path,
        verbose=False,
    )
    explainer = RiskExplainer(
        model, calibration["calibrator"], config.MODEL_VERSION
    )

    row = calib_df.iloc[[0]].copy().reset_index(drop=True)
    row.loc[0, "payer_id"] = "UNSEEN-PAYER"
    row.loc[0, "claim_type"] = "UNSEEN-TYPE"
    row.loc[0, "hospital_tier"] = "UNSEEN-TIER"
    row.loc[0, "ocr_chars_per_page"] = np.nan
    row.loc[0, "provider_oof_denial_rate"] = np.nan
    row.loc[0, "icd10_oof_amount_ratio"] = np.nan

    ml_risk = explainer.explain(row)
    assert isinstance(ml_risk, MlRiskOutput)
    assert ml_risk.model_version == config.MODEL_VERSION
    assert 0.0 <= ml_risk.calibrated_denial_risk <= 1.0
    assert ml_risk.calibrated_denial_risk == round(
        ml_risk.calibrated_denial_risk, 4
    )
    assert len(ml_risk.top_shap_drivers) == 3
    assert all(isinstance(driver, ShapDriver) for driver in ml_risk.top_shap_drivers)

    impacts = [abs(driver.log_odds_impact) for driver in ml_risk.top_shap_drivers]
    assert impacts == sorted(impacts, reverse=True)
    for driver in ml_risk.top_shap_drivers:
        assert driver.feature in ALL_FEATURES
        assert math.isfinite(driver.log_odds_impact)
        if driver.log_odds_impact >= 0:
            assert driver.direction == "increases_denial_risk"
        else:
            assert driver.direction == "lowers_denial_risk"
        if isinstance(driver.value, float):
            assert math.isfinite(driver.value)

    payload = ml_risk.model_dump()
    assert set(payload) == {
        "calibrated_denial_risk",
        "model_version",
        "top_shap_drivers",
    }
    assert set(payload["top_shap_drivers"][0]) == {
        "feature",
        "value",
        "log_odds_impact",
        "direction",
    }
    validated = MlRiskOutput.model_validate(payload)
    assert validated == ml_risk
    with pytest.raises(ValidationError):
        MlRiskOutput.model_validate({**payload, "unexpected_extra": True})
    with pytest.raises(ValidationError):
        MlRiskOutput.model_validate(
            {**payload, "calibrated_denial_risk": 1.5}
        )

    # Series input and raw claim mapping paths remain schema-compatible.
    series_risk = explainer.explain(row.iloc[0])
    assert isinstance(series_risk, MlRiskOutput)
    raw_claim = {
        "requested_amount": 120000.0,
        "sum_insured_remaining": 400000.0,
        "room_rent_claimed": 5000.0,
        "room_rent_cap": 6000.0,
        "days_since_inception": 120,
        "policy_waiting_period_days": 30,
        "icd10_code": "E11.9",
        "payer_id": "UNSEEN-PAYER",
        "claim_type": "OUTPATIENT",
        "hospital_tier": "TIER_9",
        "provider_id": "UNKNOWN-PROV",
    }
    raw_risk = explainer.explain_claim(raw_claim)
    assert isinstance(raw_risk, MlRiskOutput)
    assert len(raw_risk.top_shap_drivers) == 3

    formatted = format_shap_for_explainer_llm(ml_risk)
    assert isinstance(formatted, str)
    parsed = json.loads(formatted)
    assert parsed["model_version"] == config.MODEL_VERSION
    assert parsed["calibrated_denial_risk"] == ml_risk.calibrated_denial_risk
    assert len(parsed["top_shap_drivers"]) == 3
    assert [
        item["feature"] for item in parsed["top_shap_drivers"]
    ] == [driver.feature for driver in ml_risk.top_shap_drivers]
    assert [
        item["log_odds_impact"] for item in parsed["top_shap_drivers"]
    ] == [driver.log_odds_impact for driver in ml_risk.top_shap_drivers]
    assert "PENDING_HUMAN_APPROVAL" in parsed["grounding_note"]
