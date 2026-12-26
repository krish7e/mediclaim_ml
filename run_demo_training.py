"""Stage 10 reproducible demo training pipeline for MediClaim.

Running this module creates a deterministic synthetic prior-authorization
dataset (seed=42, 2,500 rows, ~800 patients, ~18% denied/queried, 12 months of
ordered timestamps), then executes the complete Stage 4 -> Stage 5 -> Stage 6
-> Stage 7 training flow:

1. ``build_base_features`` (Stage 4)
2. chronological holdout + StratifiedGroupKFold splits (Stage 5)
3. ``train_and_compare_models`` across LightGBM/XGBoost/CatBoost/HGB (Stage 6)
4. OOF weighted ensemble + final LightGBM artifact persistence (Stage 6)
5. ``calibrate_and_save`` (Stage 7)
6. ``recommend_thresholds`` (Stage 7)

The generated data is clearly tagged in ``metadata.json`` with
``data_source="SYNTHETIC_DEMO_DATA"`` and is NEVER clinical ground truth.

Use ``--input path/to/real_claims.csv`` to train on an external CSV that
follows the project's raw claim schema (e.g. a real hospital export, Synthea
extract, or a cleaned Kaggle Health Insurance Claims export).
"""

from __future__ import annotations

import argparse
import json
from collections.abc import Mapping, Sequence
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd

from mediclaim_ml import config
from mediclaim_ml.calibrate_explain import (
    DEFAULT_CALIBRATION_METHOD,
    VALID_CALIBRATION_METHODS,
    calibrate_and_save,
    recommend_thresholds,
)
from mediclaim_ml.cv_strategy import get_cv_splits, get_temporal_split
from mediclaim_ml.features import ALL_FEATURES, build_base_features
from mediclaim_ml.train_risk_model import (
    DEFAULT_LGBM_PARAMS,
    DEFAULT_SMOOTHING,
    EARLY_STOPPING_ROUNDS,
    ENSEMBLE_MODELS,
    MODEL_DISPLAY_NAMES,
    MODEL_NAMES,
    _atomic_json_dump,
    _json_safe,
    _merge_lgbm_params,
    build_metadata,
    build_oof_weighted_ensemble,
    retrain_final_lgbm,
    save_artifacts,
    train_and_compare_models,
    tune_lgbm_with_optuna,
)

# ---------------------------------------------------------------------------
# Public constants
# ---------------------------------------------------------------------------
DEMO_SEED = 42
DEMO_ROWS = 2500
DEMO_UNIQUE_PATIENTS = 800
DEMO_TARGET_POSITIVE_RATE = 0.18
DEMO_DATA_SOURCE = "SYNTHETIC_DEMO_DATA"
EXTERNAL_DATA_SOURCE = "EXTERNAL_CSV_DATA"
TARGET_COLUMN = "is_denied_or_queried"
DEFAULT_DEMO_N_ESTIMATORS = 300

REQUIRED_RAW_COLUMNS = (
    "patient_id",
    "provider_id",
    "payer_id",
    "claim_type",
    "icd10_code",
    "hospital_tier",
    "requested_amount",
    "sum_insured_remaining",
    "room_rent_claimed",
    "room_rent_cap",
    "days_since_inception",
    "policy_waiting_period_days",
)

_ICD10_POOL: list[tuple[str, float]] = [
    ("E11.9", 0.12),
    ("I10", 0.00),
    ("J06.9", -0.10),
    ("J18.9", 0.42),
    ("M17.9", -0.05),
    ("N18.9", 0.34),
    ("K35.80", 0.55),
    ("I21.4", 0.78),
    ("J44.1", 0.30),
    ("G43.909", -0.10),
    ("R07.9", -0.14),
    ("S72.001A", 0.45),
    ("I50.9", 0.62),
    ("E78.5", 0.02),
    ("F32.9", -0.18),
    ("O80", 0.05),
    ("A09", -0.12),
    ("L03.119", 0.10),
    ("D64.9", 0.16),
    ("H25.9", -0.20),
    ("M54.5", -0.15),
    ("Z00.00", -0.24),
    ("B18.2", 0.22),
    ("C34.90", 0.72),
]

_CPT_POOL = (
    "99213",
    "99214",
    "99223",
    "99291",
    "93000",
    "71046",
    "80053",
    "36415",
    "43239",
    "27447",
)

_MEDICATION_POOL = (
    "Metformin",
    "Lisinopril",
    "Atorvastatin",
    "Insulin glargine",
    "Warfarin",
    "Amoxicillin",
    "Albuterol",
    "Furosemide",
    "Omeprazole",
    "Aspirin",
)

_CLAIM_TYPES = ("OUTPATIENT", "INPATIENT", "DAY_CARE", "EMERGENCY")
_CLAIM_TYPE_EFFECTS = {
    "OUTPATIENT": -0.10,
    "INPATIENT": 0.32,
    "DAY_CARE": 0.00,
    "EMERGENCY": 0.50,
}
_CLAIM_TYPE_PROBS = (0.48, 0.25, 0.17, 0.10)
_HOSPITAL_TIERS = ("TIER_1", "TIER_2", "TIER_3")
_HOSPITAL_TIER_PROBS = (0.42, 0.36, 0.22)
_TIER_ROOM_CAP = {"TIER_1": 5000.0, "TIER_2": 8000.0, "TIER_3": 12000.0}


# ---------------------------------------------------------------------------
# Synthetic dataset generation
# ---------------------------------------------------------------------------
def _resolve_patient_count(n_rows: int, n_patients: int | None) -> int:
    if n_patients is not None:
        if isinstance(n_patients, bool) or not isinstance(n_patients, (int, np.integer)):
            raise ValueError("n_patients must be a positive integer or None.")
        resolved = int(n_patients)
        if resolved < 2:
            raise ValueError("n_patients must be >= 2.")
        return min(resolved, n_rows)
    if n_rows == DEMO_ROWS:
        return min(DEMO_UNIQUE_PATIENTS, n_rows)
    # Keep roughly three claims per patient for non-default sizes.
    return max(2, min(n_rows, int(round(n_rows / 3.125))))


def generate_synthetic_demo_data(
    n_rows: int = DEMO_ROWS,
    seed: int = DEMO_SEED,
    *,
    n_patients: int | None = None,
    target_positive_rate: float = DEMO_TARGET_POSITIVE_RATE,
) -> pd.DataFrame:
    """Generate a reproducible synthetic prior-authorization claims dataset.

    The output is intentionally synthetic demo data only and must never be
    presented as clinical ground truth.
    """

    if isinstance(n_rows, bool) or not isinstance(n_rows, (int, np.integer)):
        raise ValueError("n_rows must be an integer >= 20.")
    rows = int(n_rows)
    if rows < 20:
        raise ValueError("n_rows must be >= 20.")
    if isinstance(seed, bool) or not isinstance(seed, (int, np.integer)):
        raise ValueError("seed must be an integer.")
    seed_value = int(seed)
    try:
        positive_rate = float(target_positive_rate)
    except (TypeError, ValueError) as exc:
        raise ValueError("target_positive_rate must be numeric.") from exc
    if not np.isfinite(positive_rate) or not 0.0 < positive_rate < 1.0:
        raise ValueError("target_positive_rate must be strictly between 0 and 1.")

    rng = np.random.default_rng(seed_value)
    effective_patients = _resolve_patient_count(rows, n_patients)
    patient_ids = [f"PAT-{index:04d}" for index in range(effective_patients)]
    patient_effects = rng.normal(0.0, 0.35, size=effective_patients)

    # ~3 claims per patient: distribute the remainder across the first patients.
    counts = np.full(effective_patients, rows // effective_patients, dtype=int)
    remainder = rows - int(counts.sum())
    if remainder > 0:
        counts[:remainder] += 1
    patient_id_pool = np.repeat(np.asarray(patient_ids, dtype=object), counts)
    patient_effect_pool = np.repeat(patient_effects, counts)
    permutation = rng.permutation(rows)
    row_patient_ids = patient_id_pool[permutation]
    row_patient_effect = patient_effect_pool[permutation]

    # Payer is stable per patient; providers vary across claims.
    payer_ids = [f"PAY-{index + 1:03d}" for index in range(8)]
    payer_effects_map = {
        payer: float(rng.normal(0.0, 0.25)) for payer in payer_ids
    }
    patient_payer_map = {
        patient: payer_ids[int(rng.integers(0, len(payer_ids)))]
        for patient in patient_ids
    }
    row_payers = np.asarray(
        [patient_payer_map[str(patient)] for patient in row_patient_ids],
        dtype=object,
    )
    row_payer_effect = np.asarray(
        [payer_effects_map[str(payer)] for payer in row_payers],
        dtype="float64",
    )

    provider_ids = [f"PRV-{index + 1:03d}" for index in range(32)]
    provider_effects_map = {
        provider: float(rng.normal(0.0, 0.48)) for provider in provider_ids
    }
    provider_weights = rng.dirichlet(np.ones(len(provider_ids)) * 2.0)
    row_providers = rng.choice(provider_ids, size=rows, p=provider_weights)
    row_provider_effect = np.asarray(
        [provider_effects_map[str(provider)] for provider in row_providers],
        dtype="float64",
    )

    row_claim_types = rng.choice(
        _CLAIM_TYPES, size=rows, p=_CLAIM_TYPE_PROBS
    )
    row_tiers = rng.choice(
        _HOSPITAL_TIERS, size=rows, p=_HOSPITAL_TIER_PROBS
    )
    claim_type_effect = np.asarray(
        [_CLAIM_TYPE_EFFECTS[str(value)] for value in row_claim_types],
        dtype="float64",
    )

    icd_codes_pool = [code for code, _ in _ICD10_POOL]
    icd_effects_pool = np.asarray([effect for _, effect in _ICD10_POOL])
    icd_indices = rng.integers(0, len(icd_codes_pool), size=rows)
    row_icd_codes = np.asarray(
        [icd_codes_pool[index] for index in icd_indices], dtype=object
    )
    row_icd_effect = icd_effects_pool[icd_indices]
    row_cpt_codes = rng.choice(_CPT_POOL, size=rows)

    # Ordered timestamps spanning 12 months (~365 days).
    start = pd.Timestamp("2025-01-01 00:00:00")
    minute_offsets = np.sort(
        rng.integers(0, 365 * 24 * 60, size=rows)
    )
    full_timestamps = start + pd.to_timedelta(minute_offsets, unit="m")
    # Pin the endpoints to exactly one year apart for a clear 12-month span.
    full_timestamps = full_timestamps.to_numpy(copy=True)
    full_timestamps[0] = np.datetime64("2025-01-01T00:00:00")
    full_timestamps[-1] = np.datetime64("2026-01-01T00:00:00")
    row_timestamps = [
        pd.Timestamp(value).strftime("%Y-%m-%dT%H:%M:%S")
        for value in full_timestamps
    ]

    # Policy arithmetic correlated with outcome risk.
    waiting_period = rng.choice(
        np.asarray([0, 30, 60, 90, 180, 365], dtype=int),
        size=rows,
        p=(0.10, 0.35, 0.20, 0.20, 0.10, 0.05),
    )
    waiting_float = waiting_period.astype("float64")
    days_since_inception = np.empty(rows, dtype="float64")
    shortfall_mask = (waiting_float > 0.0) & (rng.random(rows) < 0.18)
    long_mask = ~shortfall_mask
    if np.any(shortfall_mask):
        max_shortfall = np.maximum(
            1, np.minimum(30, waiting_float[shortfall_mask].astype(int))
        )
        draws = np.asarray(
            [
                rng.integers(1, int(limit) + 1)
                for limit in max_shortfall
            ],
            dtype="float64",
        )
        days_since_inception[shortfall_mask] = np.maximum(
            0.0, waiting_float[shortfall_mask] - draws
        )
    if np.any(long_mask):
        days_since_inception[long_mask] = waiting_float[long_mask] + rng.gamma(
            2.0, 55.0, int(long_mask.sum())
        )
    days_since_inception = np.clip(days_since_inception, 0.0, 900.0)
    missing_inception_mask = rng.random(rows) < 0.025
    days_since_inception[missing_inception_mask] = np.nan

    tier_caps = np.asarray(
        [_TIER_ROOM_CAP[str(tier)] for tier in row_tiers], dtype="float64"
    )
    room_rent_cap = np.round(
        tier_caps * rng.uniform(0.80, 1.20, size=rows), 2
    )
    room_rent_cap = np.maximum(room_rent_cap, 100.0)
    room_ratio = np.where(
        rng.random(rows) < 0.16,
        rng.uniform(1.01, 1.55, size=rows),
        rng.uniform(0.28, 0.98, size=rows),
    )
    room_rent_claimed = np.round(room_rent_cap * room_ratio, 2)

    sum_insured_remaining = np.round(
        rng.uniform(50_000.0, 1_500_000.0, size=rows), 2
    )
    sum_ratio = np.where(
        rng.random(rows) < 0.07,
        rng.uniform(1.01, 1.50, size=rows),
        np.clip(rng.lognormal(mean=-1.55, sigma=0.60, size=rows), 0.01, 0.95),
    )
    requested_amount = np.round(
        np.clip(sum_insured_remaining * sum_ratio, 500.0, 2_000_000.0), 2
    )

    # OCR quality, retrieval, and drug signals correlated with query/denial risk.
    risk_noise = rng.normal(0.0, 1.0, size=rows)
    ocr_chars_per_page = np.clip(
        1100.0 - 260.0 * risk_noise + rng.normal(0.0, 120.0, size=rows),
        120.0,
        1900.0,
    )
    ocr_missing_prov_ratio = np.clip(
        0.09 + 0.065 * risk_noise + rng.normal(0.0, 0.03, size=rows),
        0.0,
        0.90,
    )
    policy_top_dense_score = np.clip(
        0.86 - 0.075 * risk_noise + rng.normal(0.0, 0.03, size=rows),
        0.40,
        0.99,
    )
    policy_top_sparse_score = np.clip(
        3.60 - 0.55 * risk_noise + rng.normal(0.0, 0.35, size=rows),
        0.60,
        5.80,
    )
    policy_top1_rrf_margin = np.clip(
        0.033 - 0.013 * risk_noise + rng.normal(0.0, 0.004, size=rows),
        0.0005,
        0.070,
    )
    drug_lambda = np.clip(0.14 + 0.22 * risk_noise, 0.01, 2.5)
    drug_severe_flag_count = np.clip(
        rng.poisson(lam=drug_lambda), 0, 5
    ).astype(int)
    preauth_lambda = np.clip(0.35 + 0.45 * risk_noise, 0.05, 5.0)
    prior_preauth_count_episode = np.clip(
        rng.poisson(lam=preauth_lambda), 0, 6
    ).astype(int)
    inferred_null_range_fields = (
        missing_inception_mask.astype(int)
        + (rng.random(rows) < 0.04).astype(int)
    )

    # Latent denial/query score with realistic correlated drivers.
    waiting_slack = days_since_inception - waiting_float
    filled_slack = np.nan_to_num(waiting_slack, nan=-15.0)
    score = (
        0.58 * (room_ratio - 0.80)
        + 1.30 * (sum_ratio - 0.28)
        - 0.012 * np.clip(filled_slack, -60.0, 180.0)
        + 0.85 * ((900.0 - ocr_chars_per_page) / 250.0)
        + 2.40 * (ocr_missing_prov_ratio - 0.10)
        + 8.00 * (0.025 - policy_top1_rrf_margin)
        + 0.35 * drug_severe_flag_count
        + 0.20 * (prior_preauth_count_episode - 0.4)
        + 0.35 * missing_inception_mask.astype("float64")
        + 0.35 * (room_ratio > 1.0).astype("float64")
        + 0.90 * (sum_ratio > 1.0).astype("float64")
        + 0.20 * ((500.0 - ocr_chars_per_page) / 500.0)
        + row_provider_effect
        + row_payer_effect
        + row_patient_effect
        + claim_type_effect
        + row_icd_effect
    )
    noisy_score = score + rng.logistic(0.0, 0.45, size=rows)
    n_positive = int(round(rows * positive_rate))
    n_positive = max(1, min(rows - 1, n_positive))
    positive_positions = np.argsort(noisy_score)[-n_positive:]
    labels = np.zeros(rows, dtype=int)
    labels[positive_positions] = 1

    # Simple realistic medication strings, not used by the tabular model.
    medication_strings: list[str] = []
    for index in range(rows):
        count = int(rng.integers(0, 3))
        if count == 0:
            medication_strings.append("")
        else:
            chosen = rng.choice(
                _MEDICATION_POOL, size=count, replace=False
            )
            medication_strings.append(";".join(str(item) for item in chosen))

    frame = pd.DataFrame(
        {
            "claim_id": [f"CLM-DEMO-{index + 1:05d}" for index in range(rows)],
            "patient_id": row_patient_ids,
            "provider_id": row_providers,
            "payer_id": row_payers,
            "claim_type": row_claim_types,
            "icd10_code": row_icd_codes,
            "cpt_code": row_cpt_codes,
            "medications": medication_strings,
            "hospital_tier": row_tiers,
            "submitted_at": row_timestamps,
            "requested_amount": requested_amount.astype("float64"),
            "sum_insured_remaining": sum_insured_remaining.astype("float64"),
            "room_rent_claimed": room_rent_claimed.astype("float64"),
            "room_rent_cap": room_rent_cap.astype("float64"),
            "days_since_inception": days_since_inception.astype("float64"),
            "policy_waiting_period_days": waiting_period.astype(int),
            "ocr_chars_per_page": np.round(ocr_chars_per_page, 2),
            "ocr_missing_prov_ratio": np.round(
                ocr_missing_prov_ratio, 4
            ),
            "policy_top_dense_score": np.round(
                policy_top_dense_score, 4
            ),
            "policy_top_sparse_score": np.round(
                policy_top_sparse_score, 4
            ),
            "policy_top1_rrf_margin": np.round(
                policy_top1_rrf_margin, 4
            ),
            "drug_severe_flag_count": drug_severe_flag_count,
            "prior_preauth_count_episode": prior_preauth_count_episode,
            "inferred_null_range_fields": inferred_null_range_fields,
            TARGET_COLUMN: labels,
        }
    )
    return frame


generate_synthetic_dataset = generate_synthetic_demo_data
generate_demo_dataset = generate_synthetic_demo_data
generate_demo_claims = generate_synthetic_demo_data


# ---------------------------------------------------------------------------
# Input loading/validation
# ---------------------------------------------------------------------------
def _validate_external_csv(
    df: pd.DataFrame,
    *,
    target_col: str,
    date_col: str,
    group_col: str,
) -> None:
    if not isinstance(df, pd.DataFrame) or df.empty:
        raise ValueError("Input CSV must contain at least one row.")
    missing_base = [
        column for column in REQUIRED_RAW_COLUMNS if column not in df.columns
    ]
    if missing_base:
        raise ValueError(
            "Input CSV is missing required raw claim columns: "
            f"{', '.join(missing_base)}. Required schema is the MediClaim raw "
            "claims contract (see mediclaim_ml/features.py build_base_features)."
        )
    for label, column in (
        ("target", target_col),
        ("date", date_col),
        ("group", group_col),
    ):
        if column not in df.columns:
            raise ValueError(
                f"Input CSV is missing the {label} column {column!r}."
            )
    target = pd.to_numeric(df[target_col], errors="coerce")
    if target.isna().any():
        raise ValueError(
            f"Target column {target_col!r} contains missing/non-numeric values."
        )
    unique_targets = set(target.astype(int).unique().tolist())
    if not unique_targets.issubset({0, 1}):
        raise ValueError(
            f"Target column {target_col!r} must contain binary 0/1 labels."
        )
    if len(unique_targets) < 2:
        raise ValueError(
            f"Target column {target_col!r} must contain both positive and negative labels."
        )
    parsed_dates = pd.to_datetime(df[date_col], errors="coerce")
    if parsed_dates.isna().any():
        raise ValueError(
            f"Date column {date_col!r} contains missing/unparseable timestamps."
        )
    if df[group_col].isna().any():
        raise ValueError(f"Group column {group_col!r} contains missing values.")


# ---------------------------------------------------------------------------
# Reporting helpers
# ---------------------------------------------------------------------------
def _print_training_summary(
    *,
    raw_df: pd.DataFrame,
    data_source: str,
    target_col: str,
    date_col: str,
    group_col: str,
    dev_df: pd.DataFrame,
    calib_test_df: pd.DataFrame,
    cv_result: Mapping[str, Any],
    ensemble: Mapping[str, Any],
    final_result: Mapping[str, Any],
    calibration_result: Mapping[str, Any],
    thresholds: Mapping[str, Any],
    artifact_paths: Mapping[str, Path],
) -> None:
    target_values = pd.to_numeric(raw_df[target_col], errors="coerce")
    positive_rate = float(target_values.mean()) if len(target_values) else 0.0
    cv_results = cv_result["cv_results"]
    print("=" * 78, flush=True)
    print("MediClaim Stage 10 Demo Training Summary", flush=True)
    print(
        f"[Data] source={data_source} | rows={len(raw_df)} | "
        f"patients={raw_df[group_col].nunique()} | "
        f"positives={int(target_values.sum())} | "
        f"positive_rate={positive_rate:.4f}",
        flush=True,
    )
    date_series = pd.to_datetime(raw_df[date_col], errors="coerce")
    print(
        f"[Data] date_range={date_series.min()} -> {date_series.max()} | "
        f"dev_rows={len(dev_df)} | calib_test_rows={len(calib_test_df)}",
        flush=True,
    )
    print(
        f"[CV] folds={cv_results['fold_count']} | "
        f"median_lgbm_best_iteration={cv_results['lgbm_median_best_iteration']}",
        flush=True,
    )
    summary = cv_results["summary"]
    oof_metrics = cv_results["oof_metrics"]
    for model_name in MODEL_NAMES:
        display = MODEL_DISPLAY_NAMES.get(model_name, model_name)
        model_summary = summary.get(model_name, {})
        oof = oof_metrics.get(model_name, {})
        print(
            f"[CV] {display}: "
            f"fold PR-AUC={model_summary.get('mean_pr_auc', 0.0):.4f}"
            f"+/-{model_summary.get('std_pr_auc', 0.0):.4f} | "
            f"fold ROC-AUC={model_summary.get('mean_roc_auc', 0.0):.4f} | "
            f"fold LogLoss={model_summary.get('mean_log_loss', 0.0):.4f} | "
            f"fold Brier={model_summary.get('mean_brier_score', 0.0):.4f} | "
            f"OOF PR-AUC={oof.get('pr_auc', 0.0):.4f} | "
            f"OOF ROC-AUC={oof.get('roc_auc', 0.0):.4f} | "
            f"OOF LogLoss={oof.get('log_loss', 0.0):.4f}",
            flush=True,
        )
    weights = ", ".join(
        f"{name}={float(weight):.4f}"
        for name, weight in ensemble.get("weights", {}).items()
    )
    ensemble_metrics = ensemble.get("metrics", {}) or {}
    print(
        f"[Ensemble] models={','.join(ensemble.get('model_names', []))} | "
        f"weights={weights} | "
        f"OOF PR-AUC={float(ensemble_metrics.get('pr_auc', 0.0)):.4f} | "
        f"OOF ROC-AUC={float(ensemble_metrics.get('roc_auc', 0.0)):.4f} | "
        f"OOF LogLoss={float(ensemble_metrics.get('log_loss', 0.0)):.4f}",
        flush=True,
    )
    raw_final = final_result.get("calib_metrics") or {}
    if raw_final:
        print(
            f"[Final LightGBM raw holdout] "
            f"ROC-AUC={float(raw_final.get('roc_auc', 0.0)):.4f} | "
            f"PR-AUC={float(raw_final.get('pr_auc', 0.0)):.4f} | "
            f"LogLoss={float(raw_final.get('log_loss', 0.0)):.4f} | "
            f"Brier={float(raw_final.get('brier_score', 0.0)):.4f}",
            flush=True,
        )

    report = calibration_result["calibration_report"]
    raw_metrics = report["raw_metrics"]
    calibrated_metrics = report["calibrated_metrics"]
    print(
        f"[Calibration] requested={report['requested_method']} | "
        f"effective={report['effective_method']} | "
        f"fell_back_to_sigmoid={report['fell_back_to_sigmoid']} | "
        f"n_calib_rows={report['n_calib_rows']} | "
        f"n_fit={report['n_calibration_fit']} | "
        f"n_test={report['n_calibration_test']}",
        flush=True,
    )
    print(
        f"[Calibration raw] "
        f"Brier={raw_metrics['brier_score']:.4f} | "
        f"LogLoss={raw_metrics['log_loss']:.4f} | "
        f"ECE={raw_metrics['ece']:.4f}",
        flush=True,
    )
    print(
        f"[Calibration calibrated] "
        f"Brier={calibrated_metrics['brier_score']:.4f} | "
        f"LogLoss={calibrated_metrics['log_loss']:.4f} | "
        f"ECE={calibrated_metrics['ece']:.4f}",
        flush=True,
    )
    print(
        f"[Thresholds] recommended_cost_optimal={thresholds['recommended_threshold']:.2f} | "
        f"green_max_risk={thresholds['green_max_risk']:.2f} | "
        f"red_min_risk={thresholds['red_min_risk']:.2f} | "
        f"precision={thresholds['precision']:.4f} | "
        f"recall={thresholds['recall']:.4f} | "
        f"alert_rate={thresholds['alert_volume_rate']:.4f} | "
        f"expected_cost_per_claim={thresholds['expected_cost_per_claim']:.4f} | "
        f"best_f1_threshold={thresholds['best_f1_threshold']:.2f} "
        f"(F1={thresholds['best_f1']['f1']:.4f})",
        flush=True,
    )
    print(
        "[Artifacts] "
        + " | ".join(
            f"{name}={path}" for name, path in artifact_paths.items()
        ),
        flush=True,
    )
    print("=" * 78, flush=True)


# ---------------------------------------------------------------------------
# Main Stage 10 pipeline
# ---------------------------------------------------------------------------
def run_demo_training(
    input_path: str | Path | None = None,
    *,
    artifact_dir: str | Path | None = None,
    seed: int = DEMO_SEED,
    n_rows: int = DEMO_ROWS,
    n_patients: int | None = None,
    target_col: str = TARGET_COLUMN,
    group_col: str = "patient_id",
    date_col: str = "submitted_at",
    n_splits: int = 5,
    test_fraction: float = 0.2,
    n_estimators: int = DEFAULT_DEMO_N_ESTIMATORS,
    tune: bool = False,
    n_trials: int = 25,
    smoothing: float = DEFAULT_SMOOTHING,
    calibration_method: str = DEFAULT_CALIBRATION_METHOD,
    cost_false_negative: float = 5.0,
    cost_false_positive: float = 1.0,
    verbose: bool = True,
) -> dict[str, Any]:
    """Run the full synthetic/external demo training, calibration, and thresholds."""

    resolved_artifact_dir = (
        Path(artifact_dir)
        if artifact_dir is not None
        else Path(config.ARTIFACT_DIR)
    )
    resolved_artifact_dir.mkdir(parents=True, exist_ok=True)

    if input_path is not None:
        source_path = Path(input_path)
        if not source_path.is_file():
            raise FileNotFoundError(f"Input CSV does not exist: {source_path}")
        raw_df = pd.read_csv(source_path)
        _validate_external_csv(
            raw_df,
            target_col=target_col,
            date_col=date_col,
            group_col=group_col,
        )
        data_source = EXTERNAL_DATA_SOURCE
        synthetic_info: dict[str, Any] | None = None
    else:
        raw_df = generate_synthetic_demo_data(
            n_rows=n_rows, seed=seed, n_patients=n_patients
        )
        data_source = DEMO_DATA_SOURCE
        target_values = pd.to_numeric(
            raw_df[target_col], errors="coerce"
        )
        synthetic_info = {
            "seed": int(seed),
            "requested_rows": int(n_rows),
            "rows": int(len(raw_df)),
            "unique_patients": int(raw_df[group_col].nunique()),
            "positive_count": int(target_values.sum()),
            "positive_rate": float(target_values.mean()),
            "date_start": str(raw_df[date_col].min()),
            "date_end": str(raw_df[date_col].max()),
            "warning": (
                "SYNTHETIC_DEMO_DATA ONLY - generated for pipeline demonstration; "
                "NOT clinical ground truth and NOT for real clinical decisions."
            ),
        }

    if verbose:
        print(
            f"[Demo] data_source={data_source} rows={len(raw_df)} "
            f"patients={raw_df[group_col].nunique()} "
            f"positive_rate={pd.to_numeric(raw_df[target_col], errors='coerce').mean():.4f}",
            flush=True,
        )

    # Stage 4: build the exact engineered feature frame from raw claims.
    feature_frame = build_base_features(raw_df)
    if feature_frame.shape != (len(raw_df), len(ALL_FEATURES)):
        raise RuntimeError(
            "build_base_features returned an unexpected shape: "
            f"{feature_frame.shape} vs {(len(raw_df), len(ALL_FEATURES))}."
        )
    if verbose:
        print(
            f"[Features] built {feature_frame.shape[1]} features for "
            f"{feature_frame.shape[0]} rows.",
            flush=True,
        )

    # Stage 5: chronological holdout and patient-grouped stratified CV folds.
    dev_df, calib_test_df = get_temporal_split(
        raw_df, date_col=date_col, test_fraction=test_fraction
    )
    splits = get_cv_splits(
        dev_df,
        target_col=target_col,
        group_col=group_col,
        n_splits=n_splits,
    )

    lgbm_params: dict[str, Any] = dict(DEFAULT_LGBM_PARAMS)
    tune_result: dict[str, Any] | None = None
    if tune:
        tune_result = tune_lgbm_with_optuna(
            dev_df,
            splits,
            target_col=target_col,
            n_trials=n_trials,
            n_estimators=n_estimators,
            early_stopping_rounds=EARLY_STOPPING_ROUNDS,
            random_state=seed,
            smoothing=smoothing,
            verbose=verbose,
        )
        lgbm_params.update(tune_result["best_params"])

    # Stage 6: compare boosters on the same folds, OOF ensemble, final LGBM.
    cv_result = train_and_compare_models(
        dev_df,
        splits,
        target_col=target_col,
        n_estimators=n_estimators,
        lgbm_params=lgbm_params,
        early_stopping_rounds=EARLY_STOPPING_ROUNDS,
        random_state=seed,
        smoothing=smoothing,
        verbose=verbose,
    )
    ensemble = build_oof_weighted_ensemble(
        cv_result["oof_probs"],
        cv_result["y_all"],
        model_names=ENSEMBLE_MODELS,
        random_state=seed,
    )
    median_best_iteration = int(cv_result["lgbm_median_best_iteration"])
    final_result = retrain_final_lgbm(
        dev_df,
        calib_test_df,
        target_col=target_col,
        best_iteration=median_best_iteration,
        lgbm_params=lgbm_params,
        random_state=seed,
        smoothing=smoothing,
    )
    best_params_payload = _merge_lgbm_params(lgbm_params)
    best_params_payload["n_estimators"] = int(median_best_iteration)
    metadata = build_metadata(
        dataset_df=raw_df,
        dev_df=dev_df,
        calib_test_df=calib_test_df,
        cv_results=cv_result["cv_results"],
        best_params=best_params_payload,
        ensemble=ensemble,
        lgbm_median_best_iteration=median_best_iteration,
        calibration_metrics=final_result["calib_metrics"],
        tune_result=tune_result,
    )
    metadata["data_source"] = data_source
    metadata["is_synthetic_demo_data"] = synthetic_info is not None
    metadata["synthetic_demo"] = synthetic_info
    metadata["target_column"] = target_col
    if synthetic_info is not None:
        metadata["demo_dataset_warning"] = synthetic_info["warning"]
    if input_path is not None:
        metadata["input_csv"] = str(Path(input_path))

    artifact_paths = save_artifacts(
        final_result["model"],
        final_result["encoding_state"],
        metadata,
        artifact_dir=resolved_artifact_dir,
    )

    # Stage 7: probability calibration on the untouched chronological holdout.
    calibration_result = calibrate_and_save(
        final_result["model"],
        calib_test_df,
        target_col=target_col,
        method=calibration_method,
        artifact_dir=resolved_artifact_dir,
        encoding_state=final_result["encoding_state"],
        date_col=date_col,
        verbose=verbose,
    )

    # Stage 7: threshold sweep / TPA capacity guidance on calibrated holdout.
    thresholds = recommend_thresholds(
        calibration_result["y_test"],
        calibration_result["calibrated_test_probs"],
        cost_false_negative=cost_false_negative,
        cost_false_positive=cost_false_positive,
    )

    # Preserve the Stage 6/7 metadata and attach explicit provenance + thresholds.
    metadata_path = resolved_artifact_dir / Path(
        artifact_paths["metadata_path"]
    ).name
    try:
        saved_metadata = json.loads(metadata_path.read_text(encoding="utf-8"))
        if not isinstance(saved_metadata, dict):
            saved_metadata = dict(metadata)
    except Exception:
        saved_metadata = dict(metadata)
    saved_metadata["data_source"] = data_source
    saved_metadata["is_synthetic_demo_data"] = synthetic_info is not None
    saved_metadata["synthetic_demo"] = synthetic_info
    if synthetic_info is not None:
        saved_metadata["demo_dataset_warning"] = synthetic_info["warning"]
    if input_path is not None:
        saved_metadata["input_csv"] = str(Path(input_path))
    saved_metadata["threshold_recommendations"] = _json_safe(thresholds)
    saved_metadata["operating_thresholds"] = {
        "green_max_risk": float(thresholds["green_max_risk"]),
        "red_min_risk": float(thresholds["red_min_risk"]),
        "recommended_threshold": float(thresholds["recommended_threshold"]),
        "best_f1_threshold": float(thresholds["best_f1_threshold"]),
        "routing_recommendation": _json_safe(
            thresholds["routing_recommendation"]
        ),
    }
    saved_metadata["artifact_filenames"] = {
        "model": Path(artifact_paths["model_path"]).name,
        "encoding_state": Path(artifact_paths["encoding_state_path"]).name,
        "metadata": metadata_path.name,
        "calibrator": calibration_result["calibrator_path"].name,
    }
    _atomic_json_dump(_json_safe(saved_metadata), metadata_path)

    all_artifact_paths = {
        "model_path": Path(artifact_paths["model_path"]),
        "encoding_state_path": Path(artifact_paths["encoding_state_path"]),
        "metadata_path": metadata_path,
        "calibrator_path": Path(calibration_result["calibrator_path"]),
    }
    if verbose:
        _print_training_summary(
            raw_df=raw_df,
            data_source=data_source,
            target_col=target_col,
            date_col=date_col,
            group_col=group_col,
            dev_df=dev_df,
            calib_test_df=calib_test_df,
            cv_result=cv_result,
            ensemble=ensemble,
            final_result=final_result,
            calibration_result=calibration_result,
            thresholds=thresholds,
            artifact_paths=all_artifact_paths,
        )

    return {
        "data_source": data_source,
        "synthetic_demo": synthetic_info,
        "dataset": raw_df,
        "features": feature_frame,
        "dev_df": dev_df,
        "calib_test_df": calib_test_df,
        "splits": splits,
        "cv_result": cv_result,
        "cv_results": cv_result["cv_results"],
        "ensemble": ensemble,
        "final": final_result,
        "model": final_result["model"],
        "encoding_state": final_result["encoding_state"],
        "metadata": saved_metadata,
        "calibration": calibration_result,
        "calibration_result": calibration_result,
        "thresholds": thresholds,
        "threshold_recommendations": thresholds,
        "artifact_paths": all_artifact_paths,
        "artifacts": all_artifact_paths,
    }


run_demo = run_demo_training
train_demo = run_demo_training


# ---------------------------------------------------------------------------
# CLI
# ---------------------------------------------------------------------------
def build_arg_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        description=(
            "Stage 10 MediClaim demo training: generate a reproducible synthetic "
            "prior-authorization dataset or train on a real CSV, compare boosters, "
            "calibrate, and recommend thresholds."
        )
    )
    parser.add_argument(
        "--input",
        default=None,
        help=(
            "Optional path to a real/external claims CSV matching the raw "
            "MediClaim schema. When omitted, a synthetic 2,500-row demo dataset "
            "(seed=42) is generated."
        ),
    )
    parser.add_argument(
        "--artifact-dir",
        default=None,
        help="Destination artifact directory (default: mediclaim_ml/artifacts).",
    )
    parser.add_argument("--seed", type=int, default=DEMO_SEED)
    parser.add_argument("--n-rows", type=int, default=DEMO_ROWS)
    parser.add_argument("--n-patients", type=int, default=None)
    parser.add_argument("--target-col", default=TARGET_COLUMN)
    parser.add_argument("--group-col", default="patient_id")
    parser.add_argument("--date-col", default="submitted_at")
    parser.add_argument("--n-splits", type=int, default=5)
    parser.add_argument("--test-fraction", type=float, default=0.2)
    parser.add_argument(
        "--n-estimators", type=int, default=DEFAULT_DEMO_N_ESTIMATORS
    )
    parser.add_argument("--tune", action="store_true")
    parser.add_argument("--n-trials", type=int, default=25)
    parser.add_argument("--smoothing", type=float, default=DEFAULT_SMOOTHING)
    parser.add_argument(
        "--calibration-method",
        default=DEFAULT_CALIBRATION_METHOD,
        choices=list(VALID_CALIBRATION_METHODS),
    )
    parser.add_argument("--cost-fn", type=float, default=5.0)
    parser.add_argument("--cost-fp", type=float, default=1.0)
    parser.add_argument(
        "--output-csv",
        default=None,
        help="Optional path to save the generated synthetic demo dataset as CSV.",
    )
    parser.add_argument("--quiet", action="store_true")
    return parser


def main(argv: Sequence[str] | None = None) -> int:
    parser = build_arg_parser()
    args = parser.parse_args(argv)
    result = run_demo_training(
        input_path=args.input,
        artifact_dir=args.artifact_dir,
        seed=args.seed,
        n_rows=args.n_rows,
        n_patients=args.n_patients,
        target_col=args.target_col,
        group_col=args.group_col,
        date_col=args.date_col,
        n_splits=args.n_splits,
        test_fraction=args.test_fraction,
        n_estimators=args.n_estimators,
        tune=bool(args.tune),
        n_trials=args.n_trials,
        smoothing=args.smoothing,
        calibration_method=args.calibration_method,
        cost_false_negative=args.cost_fn,
        cost_false_positive=args.cost_fp,
        verbose=not bool(args.quiet),
    )
    if args.output_csv:
        output_path = Path(args.output_csv)
        output_path.parent.mkdir(parents=True, exist_ok=True)
        result["dataset"].to_csv(output_path, index=False)
    metadata = result["metadata"]
    print(
        f"[Done] data_source={metadata.get('data_source')} "
        f"model_version={metadata.get('model_version')} "
        f"rows={metadata.get('row_count')} "
        f"sha256={metadata.get('dataset_sha256')}",
        flush=True,
    )
    return 0


if __name__ == "__main__":  # pragma: no cover
    raise SystemExit(main())


__all__ = [
    "DEFAULT_DEMO_N_ESTIMATORS",
    "DEMO_DATA_SOURCE",
    "DEMO_ROWS",
    "DEMO_SEED",
    "DEMO_TARGET_POSITIVE_RATE",
    "DEMO_UNIQUE_PATIENTS",
    "EXTERNAL_DATA_SOURCE",
    "REQUIRED_RAW_COLUMNS",
    "build_arg_parser",
    "generate_demo_claims",
    "generate_demo_dataset",
    "generate_synthetic_dataset",
    "generate_synthetic_demo_data",
    "main",
    "run_demo",
    "run_demo_training",
    "train_demo",
]
