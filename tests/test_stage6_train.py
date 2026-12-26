"""Stage 6 verification tests for model training, OOF ensembling, and artifacts."""

from __future__ import annotations

import json
import math
import re
from datetime import datetime

import joblib
import numpy as np
import pandas as pd
import pytest
from sklearn.metrics import log_loss

import mediclaim_ml.config as config
import mediclaim_ml.train_risk_model as train_mod
from mediclaim_ml.features import (
    ALL_FEATURES,
    CATEGORICAL_FEATURES,
    NUMERIC_FEATURES,
    build_base_features,
)
from mediclaim_ml.train_risk_model import (
    ENSEMBLE_MODELS,
    ENSEMBLE_NOTE,
    ENCODING_STATE_FILENAME,
    LGBM_MODEL_FILENAME,
    METADATA_FILENAME,
    _prep_dtypes,
    compute_dataset_sha256,
    compute_scale_pos_weight,
    evaluate_predictions,
    run_training_pipeline,
    tune_lgbm_with_optuna,
)


def _synthetic_claims(n_rows: int = 300, n_patients: int = 60) -> pd.DataFrame:
    """300-row synthetic claims with repeated patients and ordered timestamps."""

    rng = np.random.default_rng(2026)
    dates = pd.date_range("2024-01-01", periods=n_rows, freq="D")
    patient_indices = np.arange(n_rows) % n_patients
    patient_ids = [f"PAT-{index:03d}" for index in patient_indices]
    provider_ids = [f"PROV-{index % 12:02d}" for index in range(n_rows)]
    payers = [f"PAY-{index % 6}" for index in patient_indices]
    claim_types = [
        "INPATIENT" if index % 3 == 0 else "OUTPATIENT"
        for index in patient_indices
    ]
    icd10_codes = [
        ["E11.9", "I10", "M17.9", "J18.9", "N18.9"][index % 5]
        for index in patient_indices
    ]
    hospital_tiers = [
        ["TIER_1", "TIER_2", "TIER_3"][index % 3] for index in patient_indices
    ]

    # A few missing categoricals exercise Stage 4's "UNK" fallback.
    payers[5] = None
    icd10_codes[7] = None
    hospital_tiers[11] = None

    requested_amount = rng.lognormal(mean=9.5, sigma=0.8, size=n_rows).round(2)
    sum_insured_remaining = rng.uniform(50_000.0, 500_000.0, size=n_rows).round(2)
    room_rent_claimed = rng.uniform(1_000.0, 7_500.0, size=n_rows).round(2)
    room_rent_cap = rng.uniform(2_000.0, 10_000.0, size=n_rows).round(2)
    room_rent_cap[13] = 0.0

    days_since_inception = rng.integers(5, 365, size=n_rows).astype("float64")
    missing_day_indices = [index for index in (9, 41, 99, 177, 251) if index < n_rows]
    days_since_inception[missing_day_indices] = np.nan
    waiting_period = rng.choice([0, 30, 90, 180], size=n_rows).astype("float64")

    targets = [1 if index < 18 else 0 for index in patient_indices]

    return pd.DataFrame(
        {
            "claim_id": [f"CLM-{index:04d}" for index in range(n_rows)],
            "patient_id": patient_ids,
            "provider_id": provider_ids,
            "payer_id": payers,
            "claim_type": claim_types,
            "icd10_code": icd10_codes,
            "hospital_tier": hospital_tiers,
            "submitted_at": dates,
            "requested_amount": requested_amount,
            "sum_insured_remaining": sum_insured_remaining,
            "room_rent_claimed": room_rent_claimed,
            "room_rent_cap": room_rent_cap,
            "days_since_inception": days_since_inception,
            "policy_waiting_period_days": waiting_period,
            "ocr_chars_per_page": rng.uniform(400.0, 1500.0, size=n_rows).round(2),
            "ocr_missing_prov_ratio": rng.uniform(0.0, 0.3, size=n_rows).round(3),
            "policy_top_dense_score": rng.uniform(0.55, 0.95, size=n_rows).round(4),
            "policy_top_sparse_score": rng.uniform(1.5, 5.0, size=n_rows).round(4),
            "policy_top1_rrf_margin": rng.uniform(0.0, 0.04, size=n_rows).round(4),
            "drug_severe_flag_count": rng.integers(0, 3, size=n_rows),
            "prior_preauth_count_episode": rng.integers(0, 3, size=n_rows),
            "is_denied_or_queried": targets,
        }
    )


def test_prep_dtypes_returns_model_ready_categories_and_float32():
    raw_df = _synthetic_claims(60)
    feature_df = build_base_features(raw_df)
    original = feature_df.copy(deep=True)

    prepared = _prep_dtypes(feature_df)
    pd.testing.assert_frame_equal(feature_df, original)
    for column in NUMERIC_FEATURES:
        assert prepared[column].dtype == np.float32, column
    for column in CATEGORICAL_FEATURES:
        assert isinstance(prepared[column].dtype, pd.CategoricalDtype), column
    assert list(prepared.columns) == ALL_FEATURES

    catboost_prepared = _prep_dtypes(feature_df, catboost=True)
    for column in CATEGORICAL_FEATURES:
        assert not isinstance(
            catboost_prepared[column].dtype, pd.CategoricalDtype
        ), column
        assert all(
            isinstance(value, str) for value in catboost_prepared[column].tolist()
        ), column
    for column in NUMERIC_FEATURES:
        assert catboost_prepared[column].dtype == np.float32, column


def test_scale_pos_weight_formula_and_evaluate_predictions(capsys):
    assert compute_scale_pos_weight([0, 0, 0, 1]) == pytest.approx(3.0)
    assert compute_scale_pos_weight([0, 1, 1]) == pytest.approx(0.5)
    assert compute_scale_pos_weight([1, 1]) == pytest.approx(0.0)
    assert compute_scale_pos_weight([0, 0]) == pytest.approx(2.0)

    y_true = np.array([0, 0, 1, 1])
    prob = np.array([0.0, 0.1, 0.9, 1.0])
    metrics = evaluate_predictions(y_true, prob, "unit-test")

    assert metrics["label"] == "unit-test"
    assert metrics["roc_auc"] == pytest.approx(1.0)
    assert metrics["pr_auc"] == pytest.approx(1.0)
    clipped = np.clip(prob, 1e-6, 1.0 - 1e-6)
    assert metrics["log_loss"] == pytest.approx(
        log_loss(y_true, clipped, labels=[0, 1])
    )
    assert metrics["brier_score"] == pytest.approx(
        float(np.mean((y_true - prob) ** 2))
    )
    output = capsys.readouterr().out
    assert "unit-test" in output
    assert "ROC-AUC" in output
    assert "PR-AUC" in output
    assert "LogLoss" in output
    assert "Brier" in output

    with pytest.raises(ValueError):
        evaluate_predictions([0, 1], [0.2], "bad-length")


def test_end_to_end_training_oof_ensemble_and_artifacts(tmp_path, capsys):
    df = _synthetic_claims(300)
    expected_sha = compute_dataset_sha256(df)

    result = run_training_pipeline(
        df,
        target_col="is_denied_or_queried",
        group_col="patient_id",
        date_col="submitted_at",
        test_fraction=0.2,
        n_splits=5,
        tune=False,
        n_estimators=20,
        artifact_dir=tmp_path,
        verbose=True,
    )

    cv_result = result["cv_result"]
    dev_df = result["dev_df"]
    calib_test_df = result["calib_test_df"]
    assert len(df) == 300
    assert len(dev_df) == 240
    assert len(calib_test_df) == 60
    assert len(result["splits"]) == 5
    assert len(cv_result["fold_results"]) == 5

    # Per-fold scale_pos_weight is computed from each fold's training labels.
    y_dev = dev_df["is_denied_or_queried"].to_numpy()
    global_spw = compute_scale_pos_weight(y_dev)
    fold_weights = []
    for fold_entry, (train_idx, val_idx) in zip(
        cv_result["fold_results"], result["splits"]
    ):
        y_train_fold = y_dev[train_idx]
        expected_spw = compute_scale_pos_weight(y_train_fold)
        actual_spw = fold_entry["train_scale_pos_weight"]
        assert actual_spw == pytest.approx(expected_spw)
        fold_weights.append(actual_spw)
        assert fold_entry["train_size"] == len(train_idx)
        assert fold_entry["val_size"] == len(val_idx)
        assert set(fold_entry["models"]) == {
            "lightgbm",
            "xgboost",
            "catboost",
            "hist_gradient_boosting",
        }
        for model_metrics in fold_entry["models"].values():
            assert model_metrics["best_iteration"] >= 1
            assert 0.0 <= model_metrics["pr_auc"] <= 1.0
            assert 0.0 <= model_metrics["roc_auc"] <= 1.0
            assert math.isfinite(model_metrics["log_loss"])
            assert model_metrics["elapsed_seconds"] >= 0.0
    assert any(
        not math.isclose(weight, global_spw, rel_tol=1e-9)
        for weight in fold_weights
    )

    # All four models produced full OOF vectors over dev_df.
    oof_probs = cv_result["oof_probs"]
    assert set(oof_probs) == {
        "lightgbm",
        "xgboost",
        "catboost",
        "hist_gradient_boosting",
    }
    for name, probs in oof_probs.items():
        assert probs.shape == (len(dev_df),), name
        assert np.all(np.isfinite(probs)), name
        assert np.all((probs >= 0.0) & (probs <= 1.0)), name
    assert set(cv_result["oof_metrics"]) == set(oof_probs)
    assert len(cv_result["lgbm_best_iterations"]) == 5
    assert cv_result["lgbm_median_best_iteration"] >= 1

    # OOF weighted ensemble across LightGBM, XGBoost, and CatBoost.
    ensemble = result["ensemble"]
    assert set(ensemble["weights"]) == set(ENSEMBLE_MODELS)
    assert sum(ensemble["weights"].values()) == pytest.approx(1.0, abs=1e-8)
    assert all(weight >= 0.0 for weight in ensemble["weights"].values())
    assert ensemble["blend_oof"].shape == (len(dev_df),)
    assert np.all((ensemble["blend_oof"] >= 0.0) & (ensemble["blend_oof"] <= 1.0))
    assert ensemble["best_single_model"] in set(ENSEMBLE_MODELS)
    assert ensemble["note"] == ENSEMBLE_NOTE
    assert "out-of-fold" in ensemble["note"].lower()
    assert "meta-learner" in ensemble["note"].lower()
    assert "in-sample" in ensemble["note"].lower()
    for metric_name in ("roc_auc", "pr_auc", "log_loss", "brier_score"):
        assert math.isfinite(ensemble["metrics"][metric_name])
        assert math.isfinite(ensemble["best_single_metrics"][metric_name])

    # Live fold progress was printed with the required fields.
    output = capsys.readouterr().out
    for display_name in ("LightGBM", "XGBoost", "CatBoost", "HistGradientBoosting"):
        assert display_name in output
    assert "Fold 1/5" in output
    assert "best_iteration=" in output
    assert "fold_pr_auc=" in output
    assert "elapsed_seconds=" in output
    assert "OOF weighted ensemble" in output

    # Artifacts exist and no temporary files remain.
    model_path = tmp_path / LGBM_MODEL_FILENAME
    state_path = tmp_path / ENCODING_STATE_FILENAME
    metadata_path = tmp_path / METADATA_FILENAME
    assert model_path.is_file() and model_path.stat().st_size > 0
    assert state_path.is_file() and state_path.stat().st_size > 0
    assert metadata_path.is_file() and metadata_path.stat().st_size > 0
    assert {path.name for path in tmp_path.iterdir()} == {
        LGBM_MODEL_FILENAME,
        ENCODING_STATE_FILENAME,
        METADATA_FILENAME,
    }

    loaded_model = joblib.load(model_path)
    loaded_state = joblib.load(state_path)
    assert hasattr(loaded_model, "predict_proba")
    assert isinstance(loaded_state, dict)
    assert "provider_stats" in loaded_state
    assert "chapter_amount_medians" in loaded_state

    calib_prob = loaded_model.predict_proba(
        result["final"]["calib_test_features"]
    )[:, 1]
    assert calib_prob.shape == (len(calib_test_df),)
    assert np.all(np.isfinite(calib_prob))
    assert result["final"]["calib_metrics"] is not None
    assert result["final"]["n_estimators"] == cv_result[
        "lgbm_median_best_iteration"
    ]

    metadata = json.loads(metadata_path.read_text(encoding="utf-8"))
    assert metadata["model_version"] == config.MODEL_VERSION
    assert metadata["feature_list"] == ALL_FEATURES
    assert metadata["features"] == ALL_FEATURES
    assert metadata["categoricals"] == CATEGORICAL_FEATURES
    assert metadata["categorical_features"] == CATEGORICAL_FEATURES
    assert metadata["numeric_features"] == NUMERIC_FEATURES
    assert metadata["dataset_sha256"] == expected_sha
    assert re.fullmatch(r"[0-9a-f]{64}", metadata["dataset_sha256"])
    assert metadata["row_count"] == 300
    assert metadata["dataset"] == {"sha256": expected_sha, "row_count": 300}
    assert metadata["dev_row_count"] == 240
    assert metadata["calib_test_row_count"] == 60
    assert isinstance(metadata["cv_results"], dict)
    assert len(metadata["cv_results"]["folds"]) == 5
    assert metadata["cv_results"]["lgbm_median_best_iteration"] == cv_result[
        "lgbm_median_best_iteration"
    ]
    assert isinstance(metadata["best_params"], dict)
    assert metadata["best_params"]["num_leaves"] == 23
    assert metadata["best_params"]["n_estimators"] == cv_result[
        "lgbm_median_best_iteration"
    ]
    assert set(metadata["ensemble_weights"]) == set(ENSEMBLE_MODELS)
    assert sum(metadata["ensemble_weights"].values()) == pytest.approx(
        1.0, abs=1e-8
    )
    assert metadata["ensemble_note"] == ENSEMBLE_NOTE
    assert metadata["calibration_metrics"] is not None
    assert isinstance(metadata["cv_results"]["summary"]["lightgbm"], dict)
    created_at = datetime.fromisoformat(metadata["created_at"].replace("Z", "+00:00"))
    assert created_at.tzinfo is not None
    assert created_at.utcoffset().total_seconds() == 0.0


def test_optional_optuna_tuning_returns_best_params():
    df = _synthetic_claims(300)
    from mediclaim_ml.cv_strategy import get_cv_splits, get_temporal_split

    dev_df, _ = get_temporal_split(df, test_fraction=0.2)
    splits = get_cv_splits(dev_df, n_splits=3)

    result = tune_lgbm_with_optuna(
        dev_df,
        splits,
        "is_denied_or_queried",
        n_trials=2,
        n_estimators=10,
        verbose=False,
    )
    assert set(result["best_params"]).issuperset(
        {
            "num_leaves",
            "min_child_samples",
            "subsample",
            "colsample_bytree",
            "reg_lambda",
            "learning_rate",
        }
    )
    assert math.isfinite(result["best_pr_auc"])
    assert 0.0 <= result["best_pr_auc"] <= 1.0
    assert result["n_trials"] == 2
