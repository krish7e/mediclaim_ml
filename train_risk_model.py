"""Stage 6 denial-risk model training, comparison, ensembling, and persistence.

The training flow is intentionally leakage-safe:

1. Stage 5 temporal split creates ``dev_df`` (oldest rows) and an untouched
   ``calib_test_df`` (newest rows for calibration/final test).
2. Stage 5 ``StratifiedGroupKFold`` splits ``dev_df`` without patient overlap.
3. Every fold refits Stage 4 target encodings on its training portion only.
4. All four gradient-boosted models are compared on the exact same folds.
5. An OOF weighted ensemble is optimized strictly on out-of-fold predictions
   (never on in-sample training predictions and never with a meta-learner fit
   on in-sample predictions).
6. The deployment LightGBM model is retrained on all of ``dev_df`` with a fresh
   encoding state and persisted atomically with metadata.
"""

from __future__ import annotations

import argparse
import hashlib
import inspect
import json
import math
import os
import tempfile
import time
from collections.abc import Mapping, Sequence
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

import joblib
import lightgbm as lgb
import numpy as np
import pandas as pd
import xgboost as xgb
from catboost import CatBoostClassifier
from scipy.optimize import minimize
from sklearn.ensemble import HistGradientBoostingClassifier
from sklearn.metrics import average_precision_score, log_loss, roc_auc_score

from mediclaim_ml import config
from mediclaim_ml.cv_strategy import get_cv_splits, get_temporal_split
from mediclaim_ml.features import (
    ALL_FEATURES,
    CATEGORICAL_FEATURES,
    NUMERIC_FEATURES,
    fit_apply_fold_encodings,
)

# ---------------------------------------------------------------------------
# Public constants
# ---------------------------------------------------------------------------
LGBM_MODEL_FILENAME = "lgbm_risk_model.joblib"
ENCODING_STATE_FILENAME = "encoding_state.joblib"
METADATA_FILENAME = "metadata.json"

DEFAULT_N_ESTIMATORS = 1000
DEFAULT_MAX_ITER_HGB = 500
EARLY_STOPPING_ROUNDS = 50
DEFAULT_SMOOTHING = 20.0
DEFAULT_RANDOM_STATE = 42

MODEL_NAMES = ("lightgbm", "xgboost", "catboost", "hist_gradient_boosting")
ENSEMBLE_MODELS = ("lightgbm", "xgboost", "catboost")
MODEL_DISPLAY_NAMES = {
    "lightgbm": "LightGBM",
    "xgboost": "XGBoost",
    "catboost": "CatBoost",
    "hist_gradient_boosting": "HistGradientBoosting",
}

DEFAULT_LGBM_PARAMS: dict[str, Any] = {
    "objective": "binary",
    "num_leaves": 23,
    "min_child_samples": 30,
    "subsample": 0.8,
    "subsample_freq": 1,
    "colsample_bytree": 0.8,
    "reg_lambda": 2.0,
    "learning_rate": 0.03,
}

DEFAULT_XGB_PARAMS: dict[str, Any] = {
    "objective": "binary:logistic",
    "max_depth": 5,
    "min_child_weight": 5,
    "subsample": 0.8,
    "colsample_bytree": 0.8,
    "reg_lambda": 2.0,
    "learning_rate": 0.03,
    "enable_categorical": True,
    "eval_metric": "logloss",
}

DEFAULT_CATBOOST_PARAMS: dict[str, Any] = {
    "depth": 6,
    "l2_leaf_reg": 5.0,
    "auto_class_weights": "Balanced",
    "learning_rate": 0.04,
    "loss_function": "Logloss",
    "eval_metric": "Logloss",
}

DEFAULT_HGB_PARAMS: dict[str, Any] = {
    "learning_rate": 0.04,
    "max_depth": 6,
    "l2_regularization": 2.0,
    "class_weight": "balanced",
    "early_stopping": True,
    "n_iter_no_change": EARLY_STOPPING_ROUNDS,
    "validation_fraction": 0.1,
    "categorical_features": "from_dtype",
}

ENSEMBLE_NOTE = (
    "Ensemble weights were optimized strictly on out-of-fold predictions; "
    "no meta-learner was fit on in-sample predictions."
)


# ---------------------------------------------------------------------------
# Dtype preparation
# ---------------------------------------------------------------------------
def _prep_dtypes(df: pd.DataFrame, *, catboost: bool = False) -> pd.DataFrame:
    """Return a copy with float32 numerics and model-ready categorical dtypes.

    With ``catboost=False`` (default), categorical feature columns become
    pandas ``category`` dtype for LightGBM, XGBoost (``enable_categorical``),
    and HistGradientBoostingClassifier (``categorical_features="from_dtype"``).
    With ``catboost=True``, those columns are converted to string values for
    CatBoost ``cat_features``.
    """

    if not isinstance(df, pd.DataFrame):
        raise TypeError("df must be a pandas DataFrame.")

    out = df.copy()
    for column in NUMERIC_FEATURES:
        if column in out.columns:
            out[column] = pd.to_numeric(out[column], errors="coerce").astype(
                "float32"
            )

    for column in CATEGORICAL_FEATURES:
        if column not in out.columns:
            continue
        values = out[column].astype(object)
        values = values.where(values.notna(), "UNK")
        if catboost:
            out[column] = values.map(lambda value: str(value))
        else:
            out[column] = values.map(lambda value: str(value)).astype("category")
    return out


def _align_category_dtypes(
    train_features: pd.DataFrame,
    val_features: pd.DataFrame,
) -> tuple[pd.DataFrame, pd.DataFrame]:
    """Align validation categorical codes strictly to the training vocabulary.

    Validation-only categories are never added to ``train_out``; unseen
    validation/inference categories map to ``NaN`` for pandas ``category``
    consumers (LightGBM/XGBoost/HistGradientBoosting). CatBoost continues to
    receive string ``"UNK"`` values via ``_prep_dtypes(..., catboost=True)``.
    """

    train_out = train_features.copy()
    val_out = val_features.copy()
    for column in CATEGORICAL_FEATURES:
        if column not in train_out.columns or column not in val_out.columns:
            continue
        train_values = train_out[column].astype(object)
        val_values = val_out[column].astype(object)
        categories = {str(value) for value in train_values.tolist() if pd.notna(value)}
        ordered_categories = sorted(categories)
        category_set = set(ordered_categories)
        dtype = pd.CategoricalDtype(categories=ordered_categories, ordered=False)
        train_out[column] = train_values.map(
            lambda value: str(value) if pd.notna(value) else np.nan
        ).astype(dtype)
        val_mapped = val_values.map(
            lambda value: str(value)
            if (pd.notna(value) and str(value) in category_set)
            else np.nan
        )
        val_out[column] = val_mapped.astype(dtype)
    return train_out, val_out


# ---------------------------------------------------------------------------
# Metrics and fold weighting
# ---------------------------------------------------------------------------
def compute_scale_pos_weight(y_true: Sequence[Any] | np.ndarray) -> float:
    """Compute ``n_negative / max(n_positive, 1)`` for one training fold only."""

    values = np.asarray(y_true)
    n_positive = int(np.sum(values == 1))
    n_negative = int(np.sum(values == 0))
    return float(n_negative / max(n_positive, 1))


_compute_scale_pos_weight = compute_scale_pos_weight


def evaluate_predictions(
    y_true: Sequence[Any] | np.ndarray,
    prob: Sequence[float] | np.ndarray,
    label: str,
) -> dict[str, float | str | int]:
    """Compute/print ROC-AUC, PR-AUC, clipped LogLoss, and Brier score."""

    y = np.asarray(y_true, dtype="float64").reshape(-1)
    p = np.asarray(prob, dtype="float64").reshape(-1)
    if y.shape[0] != p.shape[0]:
        raise ValueError(
            "y_true and prob must have the same length for evaluate_predictions."
        )
    if y.size == 0:
        raise ValueError("evaluate_predictions requires at least one sample.")
    if not np.all(np.isfinite(p)):
        raise ValueError("prob contains non-finite values.")

    p_clipped = np.clip(p, 1e-6, 1.0 - 1e-6)
    roc_auc = float(roc_auc_score(y, p))
    pr_auc = float(average_precision_score(y, p))
    logloss_value = float(log_loss(y, p_clipped, labels=[0, 1]))
    brier_value = float(np.mean((y - p) ** 2))

    print(
        f"[{label}] ROC-AUC={roc_auc:.4f} | PR-AUC={pr_auc:.4f} | "
        f"LogLoss={logloss_value:.4f} | Brier={brier_value:.4f}",
        flush=True,
    )
    return {
        "label": label,
        "n_samples": int(y.size),
        "roc_auc": roc_auc,
        "pr_auc": pr_auc,
        "log_loss": logloss_value,
        "brier_score": brier_value,
    }


# ---------------------------------------------------------------------------
# Model parameter builders
# ---------------------------------------------------------------------------
def _merge_lgbm_params(overrides: Mapping[str, Any] | None) -> dict[str, Any]:
    params = dict(DEFAULT_LGBM_PARAMS)
    if overrides:
        params.update(dict(overrides))
    params.pop("scale_pos_weight", None)
    params.pop("n_estimators", None)
    return params


def _make_lgbm_classifier(
    *,
    scale_pos_weight: float,
    n_estimators: int,
    params: Mapping[str, Any] | None = None,
    random_state: int = DEFAULT_RANDOM_STATE,
) -> lgb.LGBMClassifier:
    resolved = _merge_lgbm_params(params)
    resolved.update(
        {
            "n_estimators": int(n_estimators),
            "scale_pos_weight": float(scale_pos_weight),
            "random_state": int(random_state),
            "n_jobs": 1,
            "verbosity": -1,
        }
    )
    return lgb.LGBMClassifier(**resolved)


def _build_fold_cache(
    dev_df: pd.DataFrame,
    splits: Sequence[tuple[Sequence[int], Sequence[int]]],
    target_col: str,
    *,
    smoothing: float = DEFAULT_SMOOTHING,
    include_catboost: bool = True,
) -> list[dict[str, Any]]:
    if target_col not in dev_df.columns:
        raise ValueError(f"dev_df is missing target column {target_col!r}.")

    folds: list[dict[str, Any]] = []
    for fold_index, (train_idx_raw, val_idx_raw) in enumerate(splits):
        train_idx = np.asarray(train_idx_raw, dtype=int)
        val_idx = np.asarray(val_idx_raw, dtype=int)
        train_raw = dev_df.iloc[train_idx].reset_index(drop=True)
        val_raw = dev_df.iloc[val_idx].reset_index(drop=True)

        y_train = pd.to_numeric(
            train_raw[target_col], errors="raise"
        ).astype("int64").to_numpy()
        y_val = pd.to_numeric(
            val_raw[target_col], errors="raise"
        ).astype("int64").to_numpy()

        train_encoded, val_encoded, encoding_state = fit_apply_fold_encodings(
            train_raw,
            val_raw,
            target_col=target_col,
            smoothing=smoothing,
        )
        train_features = _prep_dtypes(train_encoded.loc[:, ALL_FEATURES])
        val_features = _prep_dtypes(val_encoded.loc[:, ALL_FEATURES])
        train_features, val_features = _align_category_dtypes(
            train_features, val_features
        )

        fold: dict[str, Any] = {
            "fold": fold_index,
            "train_idx": train_idx,
            "val_idx": val_idx,
            "y_train": y_train,
            "y_val": y_val,
            "X_train": train_features,
            "X_val": val_features,
            "train_size": int(len(train_raw)),
            "val_size": int(len(val_raw)),
            "scale_pos_weight": compute_scale_pos_weight(y_train),
            "encoding_state": encoding_state,
        }
        if include_catboost:
            fold["X_train_catboost"] = _prep_dtypes(
                train_encoded.loc[:, ALL_FEATURES], catboost=True
            )
            fold["X_val_catboost"] = _prep_dtypes(
                val_encoded.loc[:, ALL_FEATURES], catboost=True
            )
        folds.append(fold)
    return folds


# ---------------------------------------------------------------------------
# Per-fold model fitting
# ---------------------------------------------------------------------------
def _fit_lgbm_fold(
    fold: Mapping[str, Any],
    *,
    n_estimators: int,
    lgbm_params: Mapping[str, Any] | None,
    early_stopping_rounds: int,
    random_state: int,
) -> tuple[np.ndarray, int, Any]:
    model = _make_lgbm_classifier(
        scale_pos_weight=float(fold["scale_pos_weight"]),
        n_estimators=n_estimators,
        params=lgbm_params,
        random_state=random_state,
    )
    callbacks = [
        lgb.early_stopping(int(early_stopping_rounds), verbose=False),
        lgb.log_evaluation(period=0),
    ]
    fit_params: dict[str, Any] = {
        "eval_metric": "binary_logloss",
        "callbacks": callbacks,
    }
    if "eval_X" in inspect.signature(model.fit).parameters:
        fit_params["eval_X"] = fold["X_val"]
        fit_params["eval_y"] = fold["y_val"]
    else:  # pragma: no cover - compatibility with older LightGBM releases
        fit_params["eval_set"] = [(fold["X_val"], fold["y_val"])]
    model.fit(fold["X_train"], fold["y_train"], **fit_params)
    best_iteration = int(getattr(model, "best_iteration_", 0) or 0)
    if best_iteration <= 0:
        best_iteration = int(getattr(model, "n_estimators", n_estimators))
    probs = np.asarray(model.predict_proba(fold["X_val"])[:, 1], dtype="float64")
    return probs, best_iteration, model


def _fit_xgb_fold(
    fold: Mapping[str, Any],
    *,
    n_estimators: int,
    early_stopping_rounds: int,
    random_state: int,
) -> tuple[np.ndarray, int, Any]:
    params = dict(DEFAULT_XGB_PARAMS)
    params.update(
        {
            "n_estimators": int(n_estimators),
            "early_stopping_rounds": int(early_stopping_rounds),
            "scale_pos_weight": float(fold["scale_pos_weight"]),
            "random_state": int(random_state),
            "tree_method": "hist",
            "n_jobs": 1,
            "verbosity": 0,
        }
    )
    model = xgb.XGBClassifier(**params)
    model.fit(
        fold["X_train"],
        fold["y_train"],
        eval_set=[(fold["X_val"], fold["y_val"])],
        verbose=False,
    )
    raw_best = getattr(model, "best_iteration", None)
    if raw_best is None:
        best_iteration = int(n_estimators)
    else:
        # XGBoost exposes a zero-based best iteration index.
        best_iteration = int(raw_best) + 1
    probs = np.asarray(model.predict_proba(fold["X_val"])[:, 1], dtype="float64")
    return probs, best_iteration, model


def _fit_catboost_fold(
    fold: Mapping[str, Any],
    *,
    n_estimators: int,
    early_stopping_rounds: int,
    random_state: int,
) -> tuple[np.ndarray, int, Any]:
    params = dict(DEFAULT_CATBOOST_PARAMS)
    params.update(
        {
            "iterations": int(n_estimators),
            "random_seed": int(random_state),
            "verbose": False,
            "allow_writing_files": False,
            "thread_count": 1,
        }
    )
    model = CatBoostClassifier(**params)
    model.fit(
        fold["X_train_catboost"],
        fold["y_train"],
        cat_features=list(CATEGORICAL_FEATURES),
        eval_set=(fold["X_val_catboost"], fold["y_val"]),
        use_best_model=True,
        early_stopping_rounds=int(early_stopping_rounds),
        verbose=False,
    )
    raw_best = model.get_best_iteration()
    best_iteration = int(raw_best) + 1 if raw_best is not None else int(n_estimators)
    probs = np.asarray(
        model.predict_proba(fold["X_val_catboost"])[:, 1], dtype="float64"
    )
    return probs, best_iteration, model


def _fit_hgb_fold(
    fold: Mapping[str, Any],
    *,
    max_iter: int,
    random_state: int,
) -> tuple[np.ndarray, int, Any]:
    params = dict(DEFAULT_HGB_PARAMS)
    params.update(
        {
            "max_iter": int(max_iter),
            "random_state": int(random_state),
        }
    )
    model = HistGradientBoostingClassifier(**params)
    model.fit(fold["X_train"], fold["y_train"])
    best_iteration = int(getattr(model, "n_iter_", max_iter))
    probs = np.asarray(model.predict_proba(fold["X_val"])[:, 1], dtype="float64")
    return probs, best_iteration, model


def _finite_float(value: Any, default: float = 0.0) -> float:
    try:
        number = float(value)
    except (TypeError, ValueError):
        return float(default)
    return number if math.isfinite(number) else float(default)


def _metric_summary(fold_rows: Sequence[Mapping[str, Any]], key: str) -> dict[str, float]:
    values = np.asarray(
        [_finite_float(row.get(key)) for row in fold_rows], dtype="float64"
    )
    if values.size == 0:
        return {"mean": 0.0, "std": 0.0}
    return {
        "mean": float(np.mean(values)),
        "std": float(np.std(values, ddof=0)),
    }


# ---------------------------------------------------------------------------
# CV model comparison
# ---------------------------------------------------------------------------
def train_and_compare_models(
    dev_df: pd.DataFrame,
    splits: Sequence[tuple[Sequence[int], Sequence[int]]],
    target_col: str = "is_denied_or_queried",
    *,
    n_estimators: int = DEFAULT_N_ESTIMATORS,
    hgb_max_iter: int | None = None,
    lgbm_params: Mapping[str, Any] | None = None,
    early_stopping_rounds: int = EARLY_STOPPING_ROUNDS,
    random_state: int = DEFAULT_RANDOM_STATE,
    smoothing: float = DEFAULT_SMOOTHING,
    verbose: bool = True,
) -> dict[str, Any]:
    """Train/compare LightGBM, XGBoost, CatBoost, and HGB on identical folds."""

    if not isinstance(dev_df, pd.DataFrame) or dev_df.empty:
        raise ValueError("dev_df must be a non-empty pandas DataFrame.")
    if target_col not in dev_df.columns:
        raise ValueError(f"dev_df is missing target column {target_col!r}.")
    split_list = list(splits)
    if not split_list:
        raise ValueError("splits must contain at least one (train_idx, val_idx) pair.")

    n_estimators = int(n_estimators)
    if n_estimators < 1:
        raise ValueError("n_estimators must be >= 1.")
    early_stopping_rounds = int(early_stopping_rounds)
    if early_stopping_rounds < 1:
        raise ValueError("early_stopping_rounds must be >= 1.")
    resolved_hgb_max_iter = (
        int(hgb_max_iter)
        if hgb_max_iter is not None
        else min(n_estimators, DEFAULT_MAX_ITER_HGB)
    )

    y_all = pd.to_numeric(dev_df[target_col], errors="raise").astype("int64").to_numpy()
    folds = _build_fold_cache(
        dev_df,
        split_list,
        target_col,
        smoothing=smoothing,
        include_catboost=True,
    )

    oof_probs: dict[str, np.ndarray] = {
        name: np.full(len(dev_df), np.nan, dtype="float64") for name in MODEL_NAMES
    }
    fold_results: list[dict[str, Any]] = []
    lgbm_best_iterations: list[int] = []
    fold_count = len(folds)

    for position, fold in enumerate(folds):
        fold_number = position + 1
        fold_index = int(fold["fold"])
        fold_results_entry: dict[str, Any] = {
            "fold": fold_index,
            "train_size": int(fold["train_size"]),
            "val_size": int(fold["val_size"]),
            "train_scale_pos_weight": float(fold["scale_pos_weight"]),
            "models": {},
        }
        val_idx = fold["val_idx"]
        y_val = fold["y_val"]

        runners: list[tuple[str, Any]] = [
            (
                "lightgbm",
                lambda: _fit_lgbm_fold(
                    fold,
                    n_estimators=n_estimators,
                    lgbm_params=lgbm_params,
                    early_stopping_rounds=early_stopping_rounds,
                    random_state=random_state,
                ),
            ),
            (
                "xgboost",
                lambda: _fit_xgb_fold(
                    fold,
                    n_estimators=n_estimators,
                    early_stopping_rounds=early_stopping_rounds,
                    random_state=random_state,
                ),
            ),
            (
                "catboost",
                lambda: _fit_catboost_fold(
                    fold,
                    n_estimators=n_estimators,
                    early_stopping_rounds=early_stopping_rounds,
                    random_state=random_state,
                ),
            ),
            (
                "hist_gradient_boosting",
                lambda: _fit_hgb_fold(
                    fold,
                    max_iter=resolved_hgb_max_iter,
                    random_state=random_state,
                ),
            ),
        ]

        for model_name, runner in runners:
            display_name = MODEL_DISPLAY_NAMES[model_name]
            start = time.perf_counter()
            probs, best_iteration, _ = runner()
            elapsed = time.perf_counter() - start
            metrics = evaluate_predictions(
                y_val,
                probs,
                label=f"{display_name} fold {fold_number}/{fold_count}",
            )
            oof_probs[model_name][val_idx] = probs
            if model_name == "lightgbm":
                lgbm_best_iterations.append(int(best_iteration))
            fold_results_entry["models"][model_name] = {
                "best_iteration": int(best_iteration),
                "roc_auc": float(metrics["roc_auc"]),
                "pr_auc": float(metrics["pr_auc"]),
                "log_loss": float(metrics["log_loss"]),
                "brier_score": float(metrics["brier_score"]),
                "elapsed_seconds": float(elapsed),
            }
            if verbose:
                print(
                    f"[{display_name}] Fold {fold_number}/{fold_count} | "
                    f"best_iteration={best_iteration} | "
                    f"fold_pr_auc={float(metrics['pr_auc']):.4f} | "
                    f"elapsed_seconds={elapsed:.2f}",
                    flush=True,
                )

        fold_results.append(fold_results_entry)

    for model_name in MODEL_NAMES:
        if np.isnan(oof_probs[model_name]).any():
            raise RuntimeError(
                f"OOF predictions for {model_name} are incomplete; "
                "CV splits must cover every row exactly once."
            )

    oof_metrics: dict[str, dict[str, Any]] = {}
    for model_name in MODEL_NAMES:
        oof_metrics[model_name] = evaluate_predictions(
            y_all,
            oof_probs[model_name],
            label=f"OOF {MODEL_DISPLAY_NAMES[model_name]}",
        )

    summary: dict[str, Any] = {}
    for model_name in MODEL_NAMES:
        model_rows = [
            fold_entry["models"][model_name] for fold_entry in fold_results
        ]
        pr_summary = _metric_summary(model_rows, "pr_auc")
        roc_summary = _metric_summary(model_rows, "roc_auc")
        ll_summary = _metric_summary(model_rows, "log_loss")
        brier_summary = _metric_summary(model_rows, "brier_score")
        elapsed_values = [_finite_float(row["elapsed_seconds"]) for row in model_rows]
        best_iterations = [int(row["best_iteration"]) for row in model_rows]
        summary[model_name] = {
            "mean_pr_auc": pr_summary["mean"],
            "std_pr_auc": pr_summary["std"],
            "mean_roc_auc": roc_summary["mean"],
            "std_roc_auc": roc_summary["std"],
            "mean_log_loss": ll_summary["mean"],
            "std_log_loss": ll_summary["std"],
            "mean_brier_score": brier_summary["mean"],
            "std_brier_score": brier_summary["std"],
            "mean_best_iteration": float(np.mean(best_iterations)),
            "total_elapsed_seconds": float(np.sum(elapsed_values)),
        }

    median_best_iteration = int(
        max(1, round(float(np.median(lgbm_best_iterations))))
    )
    cv_results: dict[str, Any] = {
        "fold_count": fold_count,
        "folds": fold_results,
        "summary": summary,
        "oof_metrics": {
            name: {
                "roc_auc": float(metrics["roc_auc"]),
                "pr_auc": float(metrics["pr_auc"]),
                "log_loss": float(metrics["log_loss"]),
                "brier_score": float(metrics["brier_score"]),
                "n_samples": int(metrics["n_samples"]),
            }
            for name, metrics in oof_metrics.items()
        },
        "lgbm_best_iterations": [int(value) for value in lgbm_best_iterations],
        "lgbm_median_best_iteration": int(median_best_iteration),
        "early_stopping_rounds": int(early_stopping_rounds),
        "n_estimators": int(n_estimators),
    }

    return {
        "fold_results": fold_results,
        "summary": summary,
        "oof_metrics": oof_metrics,
        "oof_probs": oof_probs,
        "cv_results": cv_results,
        "lgbm_best_iterations": [int(value) for value in lgbm_best_iterations],
        "lgbm_median_best_iteration": int(median_best_iteration),
        "folds": folds,
        "y_all": y_all,
    }


train_all_models = train_and_compare_models
train_compare_models = train_and_compare_models
compare_models = train_and_compare_models


# ---------------------------------------------------------------------------
# OOF weighted probability ensemble
# ---------------------------------------------------------------------------
def _quick_metrics(
    y_true: np.ndarray,
    prob: np.ndarray,
) -> dict[str, float]:
    y = np.asarray(y_true, dtype="float64").reshape(-1)
    p = np.asarray(prob, dtype="float64").reshape(-1)
    p_clipped = np.clip(p, 1e-6, 1.0 - 1e-6)
    return {
        "roc_auc": float(roc_auc_score(y, p)),
        "pr_auc": float(average_precision_score(y, p)),
        "log_loss": float(
            -np.mean(
                y * np.log(p_clipped) + (1.0 - y) * np.log(1.0 - p_clipped)
            )
        ),
        "brier_score": float(np.mean((y - p) ** 2)),
    }


def optimize_ensemble_weights(
    oof_probs: Mapping[str, Sequence[float] | np.ndarray],
    y_true: Sequence[Any] | np.ndarray,
    metric: str = "log_loss",
    *,
    random_state: int = DEFAULT_RANDOM_STATE,
) -> dict[str, float]:
    """Find non-negative simplex weights on OOF predictions via SLSQP.

    Multiple deterministic starts (uniform, one-hot, and seeded Dirichlet
    draws) are polished by SLSQP. No in-sample predictions are ever used.
    """

    keys = list(oof_probs.keys())
    if not keys:
        raise ValueError("oof_probs must contain at least one model.")
    y = np.asarray(y_true, dtype="float64").reshape(-1)
    if y.size == 0:
        raise ValueError("y_true must not be empty.")

    arrays: list[np.ndarray] = []
    for key in keys:
        values = np.asarray(oof_probs[key], dtype="float64").reshape(-1)
        if values.shape[0] != y.shape[0]:
            raise ValueError(
                f"OOF predictions for {key!r} have length {values.shape[0]}; "
                f"expected {y.shape[0]}."
            )
        if not np.all(np.isfinite(values)):
            raise ValueError(f"OOF predictions for {key!r} contain non-finite values.")
        arrays.append(np.clip(values, 1e-6, 1.0 - 1e-6))

    if len(keys) == 1:
        return {keys[0]: 1.0}

    matrix = np.vstack(arrays)
    metric_key = metric.strip().lower()
    if metric_key in {"log_loss", "logloss", "log-loss"}:
        metric_key = "log_loss"

    def objective(weights: np.ndarray) -> float:
        weights = np.clip(np.asarray(weights, dtype="float64"), 0.0, None)
        total = float(np.sum(weights))
        if total <= 0.0:
            return 1e9
        normalized = weights / total
        blend = np.clip(normalized @ matrix, 1e-6, 1.0 - 1e-6)
        if metric_key == "log_loss":
            return float(
                -np.mean(y * np.log(blend) + (1.0 - y) * np.log(1.0 - blend))
            )
        if metric_key in {"pr_auc", "prauc", "average_precision"}:
            return float(-average_precision_score(y, blend))
        if metric_key in {"roc_auc", "rocauc"}:
            return float(-roc_auc_score(y, blend))
        if metric_key == "brier_score":
            return float(np.mean((y - blend) ** 2))
        raise ValueError(
            f"Unsupported ensemble objective {metric!r}; expected log_loss, "
            "pr_auc, roc_auc, or brier_score."
        )

    model_count = len(keys)
    rng = np.random.default_rng(int(random_state))
    starts = [np.ones(model_count, dtype="float64") / model_count]
    for index in range(model_count):
        one_hot = np.zeros(model_count, dtype="float64")
        one_hot[index] = 1.0
        starts.append(one_hot)
    for draw in rng.dirichlet(np.ones(model_count), size=4):
        starts.append(np.asarray(draw, dtype="float64"))

    bounds = [(0.0, 1.0)] * model_count
    constraints = [
        {"type": "eq", "fun": lambda weights: float(np.sum(weights) - 1.0)}
    ]
    best_weights: np.ndarray | None = None
    best_value = float("inf")

    for start in starts:
        result = minimize(
            objective,
            x0=start,
            method="SLSQP",
            bounds=bounds,
            constraints=constraints,
            options={"maxiter": 300, "ftol": 1e-10, "disp": False},
        )
        candidate = np.asarray(result.x, dtype="float64")
        candidate = np.clip(candidate, 0.0, None)
        total = float(np.sum(candidate))
        if not math.isfinite(total) or total <= 0.0:
            continue
        candidate = candidate / total
        value = objective(candidate)
        if math.isfinite(value) and value < best_value:
            best_value = value
            best_weights = candidate

    if best_weights is None:
        best_weights = np.ones(model_count, dtype="float64") / model_count
    best_weights = np.clip(best_weights, 0.0, None)
    best_weights = best_weights / float(np.sum(best_weights))
    best_weights = np.where(best_weights < 1e-8, 0.0, best_weights)
    best_weights = best_weights / float(np.sum(best_weights))
    return {key: float(weight) for key, weight in zip(keys, best_weights)}


find_ensemble_weights = optimize_ensemble_weights


def build_oof_weighted_ensemble(
    oof_probs: Mapping[str, Sequence[float] | np.ndarray],
    y_true: Sequence[Any] | np.ndarray,
    *,
    model_names: Sequence[str] = ENSEMBLE_MODELS,
    random_state: int = DEFAULT_RANDOM_STATE,
) -> dict[str, Any]:
    """Build and verify the weighted OOF ensemble for LGBM/XGB/CatBoost.

    Weights are optimized strictly on OOF predictions. This is not a
    meta-learner trained on in-sample predictions.
    """

    keys = [name for name in model_names if name in oof_probs]
    if not keys:
        raise ValueError(
            "No ensemble model predictions were found; expected keys from "
            f"{list(model_names)}."
        )
    y = np.asarray(y_true, dtype="float64").reshape(-1)
    selected_probs = {}
    for key in keys:
        values = np.asarray(oof_probs[key], dtype="float64").reshape(-1)
        if values.shape[0] != y.shape[0]:
            raise ValueError(
                f"OOF predictions for {key!r} have length {values.shape[0]}; "
                f"expected {y.shape[0]}."
            )
        selected_probs[key] = values

    candidate_specs = []
    for metric in ("log_loss", "pr_auc"):
        weights = optimize_ensemble_weights(
            selected_probs, y, metric=metric, random_state=random_state
        )
        blend = np.zeros_like(y, dtype="float64")
        for key, weight in weights.items():
            blend += weight * selected_probs[key]
        blend = np.clip(blend, 0.0, 1.0)
        candidate_specs.append(
            {
                "metric": metric,
                "weights": weights,
                "blend": blend,
                "metrics": _quick_metrics(y, blend),
            }
        )

    # Pick the OOF candidate with the strongest PR-AUC, breaking ties by log loss.
    selected = max(
        candidate_specs,
        key=lambda item: (
            float(item["metrics"]["pr_auc"]),
            -float(item["metrics"]["log_loss"]),
        ),
    )
    blend_prob = np.asarray(selected["blend"], dtype="float64")
    ensemble_metrics = evaluate_predictions(
        y, blend_prob, label="OOF weighted ensemble"
    )
    single_model_metrics = {
        key: _quick_metrics(y, selected_probs[key]) for key in keys
    }
    best_single_model = max(
        keys,
        key=lambda key: (
            float(single_model_metrics[key]["pr_auc"]),
            -float(single_model_metrics[key]["log_loss"]),
        ),
    )
    best_single_metrics = single_model_metrics[best_single_model]
    beats_pr_auc = bool(
        float(ensemble_metrics["pr_auc"])
        > float(best_single_metrics["pr_auc"]) + 1e-12
    )
    beats_log_loss = bool(
        float(ensemble_metrics["log_loss"])
        <= float(best_single_metrics["log_loss"]) + 1e-12
    )
    print(
        f"[Ensemble] OOF PR-AUC={float(ensemble_metrics['pr_auc']):.4f} vs "
        f"best single ({best_single_model})="
        f"{float(best_single_metrics['pr_auc']):.4f}; "
        f"OOF LogLoss={float(ensemble_metrics['log_loss']):.4f} vs "
        f"{float(best_single_metrics['log_loss']):.4f}",
        flush=True,
    )
    print(f"[Ensemble] {ENSEMBLE_NOTE}", flush=True)

    return {
        "weights": dict(selected["weights"]),
        "model_names": list(keys),
        "optimization_metric": selected["metric"],
        "blend_oof": blend_prob,
        "metrics": {
            "roc_auc": float(ensemble_metrics["roc_auc"]),
            "pr_auc": float(ensemble_metrics["pr_auc"]),
            "log_loss": float(ensemble_metrics["log_loss"]),
            "brier_score": float(ensemble_metrics["brier_score"]),
            "n_samples": int(ensemble_metrics["n_samples"]),
        },
        "single_model_metrics": single_model_metrics,
        "best_single_model": best_single_model,
        "best_single_metrics": best_single_metrics,
        "beats_best_single": beats_pr_auc,
        "beats_best_single_pr_auc": beats_pr_auc,
        "beats_best_single_log_loss": beats_log_loss,
        "candidate_weights": {
            item["metric"]: dict(item["weights"]) for item in candidate_specs
        },
        "note": ENSEMBLE_NOTE,
    }


build_oof_ensemble = build_oof_weighted_ensemble
fit_oof_ensemble = build_oof_weighted_ensemble
build_weighted_oof_ensemble = build_oof_weighted_ensemble


# ---------------------------------------------------------------------------
# Optional Optuna tuning
# ---------------------------------------------------------------------------
def tune_lgbm_with_optuna(
    dev_df: pd.DataFrame,
    splits: Sequence[tuple[Sequence[int], Sequence[int]]],
    target_col: str = "is_denied_or_queried",
    n_trials: int = 25,
    *,
    n_estimators: int = DEFAULT_N_ESTIMATORS,
    early_stopping_rounds: int = EARLY_STOPPING_ROUNDS,
    random_state: int = DEFAULT_RANDOM_STATE,
    smoothing: float = DEFAULT_SMOOTHING,
    verbose: bool = True,
) -> dict[str, Any]:
    """Maximize OOF PR-AUC with Optuna; only invoked when ``--tune`` is set."""

    try:
        import optuna  # type: ignore[import-not-found]
    except Exception as exc:
        raise RuntimeError(
            "tune_lgbm_with_optuna requires the optional 'optuna' package."
        ) from exc

    split_list = list(splits)
    if not split_list:
        raise ValueError("splits must contain at least one fold.")
    if isinstance(n_trials, bool) or not isinstance(n_trials, int) or n_trials < 1:
        raise ValueError("n_trials must be a positive integer.")

    folds = _build_fold_cache(
        dev_df,
        split_list,
        target_col,
        smoothing=smoothing,
        include_catboost=False,
    )
    y_all = pd.to_numeric(dev_df[target_col], errors="raise").astype("int64").to_numpy()

    try:
        optuna.logging.set_verbosity(optuna.logging.WARNING)
    except Exception:
        pass

    def objective(trial: Any) -> float:
        suggested = {
            "num_leaves": int(trial.suggest_int("num_leaves", 15, 47)),
            "min_child_samples": int(
                trial.suggest_int("min_child_samples", 20, 60)
            ),
            "subsample": float(trial.suggest_float("subsample", 0.7, 1.0)),
            "subsample_freq": 1,
            "colsample_bytree": float(
                trial.suggest_float("colsample_bytree", 0.7, 1.0)
            ),
            "reg_lambda": float(
                trial.suggest_float("reg_lambda", 0.1, 10.0, log=True)
            ),
            "learning_rate": float(
                trial.suggest_float("learning_rate", 0.01, 0.08, log=True)
            ),
        }
        oof = np.full(len(y_all), np.nan, dtype="float64")
        for fold in folds:
            probs, _, _ = _fit_lgbm_fold(
                fold,
                n_estimators=n_estimators,
                lgbm_params=suggested,
                early_stopping_rounds=early_stopping_rounds,
                random_state=random_state,
            )
            oof[fold["val_idx"]] = probs
        if np.isnan(oof).any():
            return 0.0
        return float(average_precision_score(y_all, oof))

    sampler = optuna.samplers.TPESampler(seed=int(random_state))
    study = optuna.create_study(direction="maximize", sampler=sampler)
    study.optimize(objective, n_trials=int(n_trials), show_progress_bar=False)

    best_params = {str(key): value for key, value in study.best_params.items()}
    best_params["subsample_freq"] = 1
    result = {
        "best_params": best_params,
        "best_value": float(study.best_value),
        "best_pr_auc": float(study.best_value),
        "n_trials": int(n_trials),
        "study": study,
    }
    if verbose:
        print(
            f"[Optuna] best OOF PR-AUC={result['best_pr_auc']:.4f} "
            f"params={best_params}",
            flush=True,
        )
    return result


tune_lgbm = tune_lgbm_with_optuna


# ---------------------------------------------------------------------------
# Final LightGBM retraining on dev_df
# ---------------------------------------------------------------------------
def retrain_final_lgbm(
    dev_df: pd.DataFrame,
    calib_test_df: pd.DataFrame,
    target_col: str = "is_denied_or_queried",
    best_iteration: int = 100,
    *,
    lgbm_params: Mapping[str, Any] | None = None,
    random_state: int = DEFAULT_RANDOM_STATE,
    smoothing: float = DEFAULT_SMOOTHING,
) -> dict[str, Any]:
    """Retrain LightGBM on all dev rows with fresh dev->calib encodings."""

    if not isinstance(dev_df, pd.DataFrame) or dev_df.empty:
        raise ValueError("dev_df must be a non-empty pandas DataFrame.")
    if target_col not in dev_df.columns:
        raise ValueError(f"dev_df is missing target column {target_col!r}.")

    final_iterations = int(max(1, round(float(best_iteration))))
    dev_raw = dev_df.reset_index(drop=True)
    calib_raw = calib_test_df.reset_index(drop=True)

    dev_encoded, calib_encoded, encoding_state = fit_apply_fold_encodings(
        dev_raw,
        calib_raw,
        target_col=target_col,
        smoothing=smoothing,
    )
    dev_features = _prep_dtypes(dev_encoded.loc[:, ALL_FEATURES])
    calib_features = _prep_dtypes(calib_encoded.loc[:, ALL_FEATURES])
    dev_features, calib_features = _align_category_dtypes(
        dev_features, calib_features
    )

    y_dev = pd.to_numeric(dev_raw[target_col], errors="raise").astype("int64").to_numpy()
    scale_pos_weight = compute_scale_pos_weight(y_dev)
    model = _make_lgbm_classifier(
        scale_pos_weight=scale_pos_weight,
        n_estimators=final_iterations,
        params=lgbm_params,
        random_state=random_state,
    )
    model.fit(dev_features, y_dev)

    calib_predictions: np.ndarray | None = None
    calib_metrics: dict[str, Any] | None = None
    if target_col in calib_raw.columns:
        try:
            y_calib = (
                pd.to_numeric(calib_raw[target_col], errors="raise")
                .astype("int64")
                .to_numpy()
            )
        except Exception:
            y_calib = None
        if y_calib is not None and len(np.unique(y_calib)) >= 2:
            calib_predictions = np.asarray(
                model.predict_proba(calib_features)[:, 1], dtype="float64"
            )
            calib_metrics = evaluate_predictions(
                y_calib,
                calib_predictions,
                label="Final LightGBM calibration/test",
            )

    return {
        "model": model,
        "encoding_state": encoding_state,
        "dev_features": dev_features,
        "calib_test_features": calib_features,
        "calib_predictions": calib_predictions,
        "calib_metrics": calib_metrics,
        "n_estimators": final_iterations,
        "scale_pos_weight": float(scale_pos_weight),
    }


train_final_lgbm = retrain_final_lgbm
fit_final_lgbm = retrain_final_lgbm
retrain_final_model = retrain_final_lgbm


# ---------------------------------------------------------------------------
# Artifact persistence and metadata
# ---------------------------------------------------------------------------
def compute_dataset_sha256(df: pd.DataFrame) -> str:
    """Hash a canonical CSV representation of the dataset."""

    if not isinstance(df, pd.DataFrame):
        raise TypeError("df must be a pandas DataFrame.")
    payload = df.to_csv(index=False).encode("utf-8")
    return hashlib.sha256(payload).hexdigest()


def _utc_now_iso() -> str:
    return datetime.now(timezone.utc).isoformat().replace("+00:00", "Z")


def _json_safe(value: Any) -> Any:
    if isinstance(value, Mapping):
        return {str(key): _json_safe(item) for key, item in value.items()}
    if isinstance(value, (list, tuple)):
        return [_json_safe(item) for item in value]
    if isinstance(value, np.generic):
        value = value.item()
    if isinstance(value, float):
        return value if math.isfinite(value) else None
    if isinstance(value, Path):
        return str(value)
    if isinstance(value, (str, int, bool)) or value is None:
        return value
    return str(value)


def _atomic_joblib_dump(obj: Any, path: Path) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    fd, temp_name = tempfile.mkstemp(
        prefix=f".{path.name}.", suffix=".tmp", dir=str(path.parent)
    )
    os.close(fd)
    try:
        joblib.dump(obj, temp_name)
        os.replace(temp_name, path)
    except Exception:
        try:
            os.unlink(temp_name)
        except OSError:
            pass
        raise


def _atomic_json_dump(payload: Mapping[str, Any], path: Path) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    fd, temp_name = tempfile.mkstemp(
        prefix=f".{path.name}.", suffix=".tmp", dir=str(path.parent)
    )
    try:
        with os.fdopen(fd, "w", encoding="utf-8") as handle:
            json.dump(payload, handle, indent=2, ensure_ascii=False, allow_nan=False)
            handle.write("\n")
            handle.flush()
            os.fsync(handle.fileno())
        os.replace(temp_name, path)
    except Exception:
        try:
            os.unlink(temp_name)
        except OSError:
            pass
        raise


def save_artifacts(
    model: Any,
    encoding_state: Mapping[str, Any],
    metadata: Mapping[str, Any],
    artifact_dir: str | Path | None = None,
) -> dict[str, Path]:
    """Atomically persist model, encoding state, and metadata."""

    target_dir = (
        Path(artifact_dir)
        if artifact_dir is not None
        else Path(config.ARTIFACT_DIR)
    )
    target_dir.mkdir(parents=True, exist_ok=True)
    model_path = target_dir / LGBM_MODEL_FILENAME
    state_path = target_dir / ENCODING_STATE_FILENAME
    metadata_path = target_dir / METADATA_FILENAME

    _atomic_joblib_dump(model, model_path)
    _atomic_joblib_dump(dict(encoding_state), state_path)
    _atomic_json_dump(_json_safe(dict(metadata)), metadata_path)
    return {
        "model_path": model_path,
        "encoding_state_path": state_path,
        "metadata_path": metadata_path,
    }


persist_artifacts = save_artifacts


def build_metadata(
    *,
    dataset_df: pd.DataFrame,
    dev_df: pd.DataFrame,
    calib_test_df: pd.DataFrame,
    cv_results: Mapping[str, Any],
    best_params: Mapping[str, Any],
    ensemble: Mapping[str, Any],
    lgbm_median_best_iteration: int,
    calibration_metrics: Mapping[str, Any] | None = None,
    tune_result: Mapping[str, Any] | None = None,
    created_at: str | None = None,
) -> dict[str, Any]:
    dataset_sha = compute_dataset_sha256(dataset_df)
    row_count = int(len(dataset_df))
    metadata: dict[str, Any] = {
        "model_version": str(config.MODEL_VERSION),
        "feature_list": list(ALL_FEATURES),
        "features": list(ALL_FEATURES),
        "numeric_features": list(NUMERIC_FEATURES),
        "categoricals": list(CATEGORICAL_FEATURES),
        "categorical_features": list(CATEGORICAL_FEATURES),
        "dataset_sha256": dataset_sha,
        "row_count": row_count,
        "dataset": {
            "sha256": dataset_sha,
            "row_count": row_count,
        },
        "dev_row_count": int(len(dev_df)),
        "calib_test_row_count": int(len(calib_test_df)),
        "cv_results": dict(cv_results),
        "best_params": dict(best_params),
        "lgbm_median_best_iteration": int(lgbm_median_best_iteration),
        "ensemble_weights": dict(ensemble.get("weights", {})),
        "ensemble_optimization_metric": ensemble.get("optimization_metric"),
        "ensemble_metrics": ensemble.get("metrics"),
        "ensemble_best_single_model": ensemble.get("best_single_model"),
        "ensemble_best_single_metrics": ensemble.get("best_single_metrics"),
        "ensemble_beats_best_single": bool(ensemble.get("beats_best_single")),
        "ensemble_note": ENSEMBLE_NOTE,
        "calibration_metrics": (
            dict(calibration_metrics) if calibration_metrics is not None else None
        ),
        "tuned_with_optuna": tune_result is not None,
        "optuna_best_pr_auc": (
            float(tune_result["best_value"])
            if tune_result is not None and "best_value" in tune_result
            else None
        ),
        "created_at": created_at or _utc_now_iso(),
        "artifact_filenames": {
            "model": LGBM_MODEL_FILENAME,
            "encoding_state": ENCODING_STATE_FILENAME,
            "metadata": METADATA_FILENAME,
        },
    }
    return metadata


# ---------------------------------------------------------------------------
# End-to-end pipeline
# ---------------------------------------------------------------------------
def run_training_pipeline(
    df: pd.DataFrame,
    *,
    target_col: str = "is_denied_or_queried",
    group_col: str = "patient_id",
    date_col: str = "submitted_at",
    test_fraction: float = 0.2,
    n_splits: int = 5,
    tune: bool = False,
    n_trials: int = 25,
    n_estimators: int = DEFAULT_N_ESTIMATORS,
    artifact_dir: str | Path | None = None,
    random_state: int = DEFAULT_RANDOM_STATE,
    smoothing: float = DEFAULT_SMOOTHING,
    verbose: bool = True,
) -> dict[str, Any]:
    """Run temporal split, CV comparison, OOF ensemble, final fit, and save."""

    if not isinstance(df, pd.DataFrame) or df.empty:
        raise ValueError("df must be a non-empty pandas DataFrame.")
    for column in (target_col, group_col, date_col):
        if column not in df.columns:
            raise ValueError(f"df is missing required column {column!r}.")

    dev_df, calib_test_df = get_temporal_split(
        df, date_col=date_col, test_fraction=test_fraction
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
            random_state=random_state,
            smoothing=smoothing,
            verbose=verbose,
        )
        lgbm_params.update(tune_result["best_params"])

    cv_result = train_and_compare_models(
        dev_df,
        splits,
        target_col=target_col,
        n_estimators=n_estimators,
        lgbm_params=lgbm_params,
        early_stopping_rounds=EARLY_STOPPING_ROUNDS,
        random_state=random_state,
        smoothing=smoothing,
        verbose=verbose,
    )

    ensemble = build_oof_weighted_ensemble(
        cv_result["oof_probs"],
        cv_result["y_all"],
        model_names=ENSEMBLE_MODELS,
        random_state=random_state,
    )

    median_best_iteration = int(cv_result["lgbm_median_best_iteration"])
    final_result = retrain_final_lgbm(
        dev_df,
        calib_test_df,
        target_col=target_col,
        best_iteration=median_best_iteration,
        lgbm_params=lgbm_params,
        random_state=random_state,
        smoothing=smoothing,
    )

    best_params_payload = _merge_lgbm_params(lgbm_params)
    best_params_payload["n_estimators"] = int(median_best_iteration)
    metadata = build_metadata(
        dataset_df=df,
        dev_df=dev_df,
        calib_test_df=calib_test_df,
        cv_results=cv_result["cv_results"],
        best_params=best_params_payload,
        ensemble=ensemble,
        lgbm_median_best_iteration=median_best_iteration,
        calibration_metrics=final_result["calib_metrics"],
        tune_result=tune_result,
    )
    artifact_paths = save_artifacts(
        final_result["model"],
        final_result["encoding_state"],
        metadata,
        artifact_dir=artifact_dir,
    )
    if verbose:
        print(
            "[Artifacts] saved "
            f"model={artifact_paths['model_path']}, "
            f"encoding_state={artifact_paths['encoding_state_path']}, "
            f"metadata={artifact_paths['metadata_path']}",
            flush=True,
        )

    return {
        "model": final_result["model"],
        "encoding_state": final_result["encoding_state"],
        "metadata": metadata,
        "cv_result": cv_result,
        "cv_results": cv_result["cv_results"],
        "ensemble": ensemble,
        "final": final_result,
        "artifacts": artifact_paths,
        "artifact_paths": artifact_paths,
        "dev_df": dev_df,
        "calib_test_df": calib_test_df,
        "splits": splits,
        "tune_result": tune_result,
        "best_params": best_params_payload,
    }


train_risk_model = run_training_pipeline
train_pipeline = run_training_pipeline
run_pipeline = run_training_pipeline


# ---------------------------------------------------------------------------
# CLI
# ---------------------------------------------------------------------------
def build_arg_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        description=(
            "Train and compare MediClaim denial-risk boosters, build an OOF "
            "weighted ensemble, and persist the final LightGBM artifacts."
        )
    )
    parser.add_argument(
        "--data",
        required=True,
        help="Path to the input claims CSV containing raw features and target.",
    )
    parser.add_argument(
        "--tune",
        action="store_true",
        help="Run optional Optuna tuning for LightGBM before model comparison.",
    )
    parser.add_argument(
        "--n-trials",
        type=int,
        default=25,
        help="Number of Optuna trials when --tune is enabled (default: 25).",
    )
    parser.add_argument(
        "--artifact-dir",
        default=None,
        help="Destination artifact directory (default: mediclaim_ml/artifacts).",
    )
    parser.add_argument("--test-fraction", type=float, default=0.2)
    parser.add_argument("--n-splits", type=int, default=5)
    parser.add_argument("--n-estimators", type=int, default=DEFAULT_N_ESTIMATORS)
    parser.add_argument("--target-col", default="is_denied_or_queried")
    parser.add_argument("--group-col", default="patient_id")
    parser.add_argument("--date-col", default="submitted_at")
    parser.add_argument("--random-state", type=int, default=DEFAULT_RANDOM_STATE)
    parser.add_argument("--smoothing", type=float, default=DEFAULT_SMOOTHING)
    return parser


def main(argv: Sequence[str] | None = None) -> int:
    parser = build_arg_parser()
    args = parser.parse_args(argv)
    data_path = Path(args.data)
    if not data_path.exists():
        parser.error(f"Input data file does not exist: {data_path}")

    df = pd.read_csv(data_path)
    result = run_training_pipeline(
        df,
        target_col=args.target_col,
        group_col=args.group_col,
        date_col=args.date_col,
        test_fraction=args.test_fraction,
        n_splits=args.n_splits,
        tune=bool(args.tune),
        n_trials=args.n_trials,
        n_estimators=args.n_estimators,
        artifact_dir=args.artifact_dir,
        random_state=args.random_state,
        smoothing=args.smoothing,
    )
    metadata = result["metadata"]
    print(
        f"[Done] model_version={metadata['model_version']} "
        f"rows={metadata['row_count']} "
        f"sha256={metadata['dataset_sha256']}",
        flush=True,
    )
    return 0


if __name__ == "__main__":  # pragma: no cover
    raise SystemExit(main())


__all__ = [
    "DEFAULT_CATBOOST_PARAMS",
    "DEFAULT_HGB_PARAMS",
    "DEFAULT_LGBM_PARAMS",
    "DEFAULT_N_ESTIMATORS",
    "DEFAULT_XGB_PARAMS",
    "EARLY_STOPPING_ROUNDS",
    "ENCODING_STATE_FILENAME",
    "ENSEMBLE_MODELS",
    "ENSEMBLE_NOTE",
    "LGBM_MODEL_FILENAME",
    "METADATA_FILENAME",
    "MODEL_NAMES",
    "_align_category_dtypes",
    "_prep_dtypes",
    "build_arg_parser",
    "build_metadata",
    "build_oof_ensemble",
    "build_oof_weighted_ensemble",
    "build_weighted_oof_ensemble",
    "compare_models",
    "compute_dataset_sha256",
    "compute_scale_pos_weight",
    "evaluate_predictions",
    "find_ensemble_weights",
    "fit_final_lgbm",
    "fit_oof_ensemble",
    "main",
    "optimize_ensemble_weights",
    "persist_artifacts",
    "retrain_final_lgbm",
    "retrain_final_model",
    "run_pipeline",
    "run_training_pipeline",
    "save_artifacts",
    "train_all_models",
    "train_and_compare_models",
    "train_compare_models",
    "train_final_lgbm",
    "train_pipeline",
    "train_risk_model",
    "tune_lgbm",
    "tune_lgbm_with_optuna",
]
