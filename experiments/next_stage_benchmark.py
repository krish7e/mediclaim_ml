"""Next-Stage Upgrades #1-#3 benchmark for MediClaim ML.

Strictly read-only with respect to production modules and ``artifacts/``:
- Saves Optuna studies to ``experiments/optuna_studies.sqlite3``
- Saves temporary model serialization checks inside ``tempfile.TemporaryDirectory``
- Writes markdown report to ``experiments/next_stage_report.md``
"""

from __future__ import annotations

import argparse
import os
import tempfile
import time
import warnings
from pathlib import Path
from typing import Any

import joblib
import lightgbm as lgb
import numpy as np
import pandas as pd
import shap
import sklearn
import xgboost as xgb
from catboost import CatBoostClassifier
from sklearn.calibration import CalibratedClassifierCV
from sklearn.ensemble import HistGradientBoostingClassifier
from sklearn.frozen import FrozenEstimator
from sklearn.metrics import average_precision_score, log_loss, roc_auc_score

from mediclaim_ml.calibrate_explain import compute_ece
from mediclaim_ml.cv_strategy import (
    get_cv_splits,
    get_rolling_time_splits,
    get_temporal_split,
)
from mediclaim_ml.features import (
    ALL_FEATURES,
    CATEGORICAL_FEATURES,
    NUMERIC_FEATURES,
    fit_apply_fold_encodings,
)
from mediclaim_ml.run_demo_training import (
    DEMO_ROWS,
    TARGET_COLUMN,
    _validate_external_csv,
    generate_synthetic_demo_data,
)
from mediclaim_ml.train_risk_model import (
    DEFAULT_CATBOOST_PARAMS,
    DEFAULT_HGB_PARAMS,
    DEFAULT_LGBM_PARAMS,
    DEFAULT_SMOOTHING,
    DEFAULT_XGB_PARAMS,
    _align_category_dtypes,
    _build_fold_cache,
    _prep_dtypes,
    compute_scale_pos_weight,
)

SEEDS = (42, 101, 202, 303, 404)
REPORT_PATH = Path(__file__).resolve().parent / "next_stage_report.md"
OPTUNA_DB_PATH = Path(__file__).resolve().parent / "optuna_studies.sqlite3"

# Domain monotonic constraints:
# +1: higher value must not decrease denial risk
# -1: higher value must not increase denial risk
#  0: unconstrained
MONOTONE_MAP: dict[str, int] = {
    "amount_to_sum_insured_ratio": 1,
    "room_rent_to_cap_ratio": 1,
    "drug_severe_flag_count": 1,
    "missing_policy_inception_flag": 1,
    "waiting_period_slack_days": -1,
}
MONOTONE_VECTOR = [MONOTONE_MAP.get(feat, 0) for feat in ALL_FEATURES]


def _metrics(y_true: np.ndarray, probs: np.ndarray) -> dict[str, float]:
    y = np.asarray(y_true, dtype="float64").reshape(-1)
    p = np.clip(np.asarray(probs, dtype="float64").reshape(-1), 1e-6, 1.0 - 1e-6)
    return {
        "pr_auc": float(average_precision_score(y, p)),
        "roc_auc": float(roc_auc_score(y, p)),
        "log_loss": float(log_loss(y, p, labels=[0, 1])),
        "brier": float(np.mean((y - np.clip(probs, 0.0, 1.0)) ** 2)),
    }


def _single_row_latency_ms(model: Any, row_df: pd.DataFrame, repeats: int = 25) -> float:
    # Warm-up
    _ = model.predict_proba(row_df)
    t0 = time.perf_counter()
    for _ in range(repeats):
        _ = model.predict_proba(row_df)
    return ((time.perf_counter() - t0) / repeats) * 1000.0


def _artifact_size_mb(model: Any, suffix: str = ".joblib") -> float:
    with tempfile.TemporaryDirectory() as tmp:
        path = Path(tmp) / f"model{suffix}"
        if suffix == ".json":
            model.save_model(str(path))
        else:
            joblib.dump(model, path)
        return os.path.getsize(path) / (1024.0 * 1024.0)


def _fit_booster(
    name: str,
    fold: dict[str, Any],
    *,
    seed: int,
    n_estimators: int,
    early_stopping_rounds: int,
    extra_params: dict[str, Any] | None = None,
    thread_count: int = -1,
) -> tuple[Any, np.ndarray, float]:
    extra = dict(extra_params or {})
    t0 = time.perf_counter()
    if name == "lightgbm":
        params = dict(DEFAULT_LGBM_PARAMS)
        params.update(extra)
        params.update(
            {
                "n_estimators": int(n_estimators),
                "scale_pos_weight": float(fold["scale_pos_weight"]),
                "random_state": int(seed),
                "n_jobs": 1,
                "verbosity": -1,
            }
        )
        model = lgb.LGBMClassifier(**params)
        model.fit(
            fold["X_train"],
            fold["y_train"],
            eval_set=[(fold["X_val"], fold["y_val"])],
            eval_metric="binary_logloss",
            callbacks=[
                lgb.early_stopping(int(early_stopping_rounds), verbose=False),
                lgb.log_evaluation(period=0),
            ],
        )
        probs = np.asarray(model.predict_proba(fold["X_val"])[:, 1], dtype="float64")
    elif name == "xgboost":
        params = dict(DEFAULT_XGB_PARAMS)
        params.update(extra)
        params.update(
            {
                "n_estimators": int(n_estimators),
                "early_stopping_rounds": int(early_stopping_rounds),
                "scale_pos_weight": float(fold["scale_pos_weight"]),
                "random_state": int(seed),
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
        probs = np.asarray(model.predict_proba(fold["X_val"])[:, 1], dtype="float64")
    elif name == "catboost":
        params = dict(DEFAULT_CATBOOST_PARAMS)
        params.update(extra)
        params.update(
            {
                "iterations": int(n_estimators),
                "random_seed": int(seed),
                "verbose": False,
                "allow_writing_files": False,
                "thread_count": thread_count,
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
        probs = np.asarray(
            model.predict_proba(fold["X_val_catboost"])[:, 1], dtype="float64"
        )
    elif name == "hist_gradient_boosting":
        params = dict(DEFAULT_HGB_PARAMS)
        params.update(extra)
        params.update(
            {
                "max_iter": int(min(n_estimators, 300)),
                "random_state": int(seed),
            }
        )
        model = HistGradientBoostingClassifier(**params)
        model.fit(fold["X_train"], fold["y_train"])
        probs = np.asarray(model.predict_proba(fold["X_val"])[:, 1], dtype="float64")
    else:
        raise ValueError(f"Unknown booster: {name}")
    elapsed = time.perf_counter() - t0
    return model, probs, elapsed


def _predict_test(name: str, model: Any, X_std: pd.DataFrame, X_cb: pd.DataFrame) -> np.ndarray:
    if name == "catboost":
        return np.asarray(model.predict_proba(X_cb)[:, 1], dtype="float64")
    return np.asarray(model.predict_proba(X_std)[:, 1], dtype="float64")


def _check_bound_hits(params: dict[str, Any], bounds: dict[str, tuple[float, float]]) -> list[str]:
    hits: list[str] = []
    for k, (lo, hi) in bounds.items():
        if k not in params:
            continue
        v = float(params[k])
        if abs(v - lo) <= 1e-6 or (lo > 0 and v <= lo * 1.03):
            hits.append(f"{k}=MIN({v:.4g})")
        elif abs(v - hi) <= 1e-6 or (hi > 0 and v >= hi * 0.97):
            hits.append(f"{k}=MAX({v:.4g})")
    return hits


def _shap_direction_violations(model: Any, X: pd.DataFrame, feature_names: list[str]) -> dict[str, Any]:
    """Quick directional consistency check on numeric monotone features."""
    explainer = shap.TreeExplainer(model)
    sv = explainer.shap_values(X)
    if isinstance(sv, list):
        arr = np.asarray(sv[1], dtype="float64")
    else:
        arr = np.asarray(sv, dtype="float64")
        if arr.ndim == 3:
            arr = arr[:, :, 1]
    checks: dict[str, Any] = {}
    for feat, direction in MONOTONE_MAP.items():
        idx = feature_names.index(feat)
        x_vals = pd.to_numeric(X[feat], errors="coerce").to_numpy()
        s_vals = arr[:, idx]
        mask = np.isfinite(x_vals) & np.isfinite(s_vals)
        if mask.sum() < 10 or np.std(x_vals[mask]) < 1e-9 or np.std(s_vals[mask]) < 1e-9:
            checks[feat] = "const"
            continue
        corr = float(np.corrcoef(x_vals[mask], s_vals[mask])[0, 1])
        expected_ok = (direction > 0 and corr >= -0.05) or (direction < 0 and corr <= 0.05)
        checks[feat] = f"r={corr:+.2f}({'OK' if expected_ok else 'FLIP'})"
    return checks


def run_benchmark(
    *,
    input_path: str | None = None,
    fast: bool = False,
    n_trials: int = 30,
) -> str:
    if input_path:
        raw_df = pd.read_csv(input_path)
        _validate_external_csv(
            raw_df,
            target_col=TARGET_COLUMN,
            date_col="submitted_at",
            group_col="patient_id",
        )
        data_source = f"EXTERNAL_CSV ({Path(input_path).name})"
    else:
        raw_df = generate_synthetic_demo_data(n_rows=DEMO_ROWS, seed=42)
        data_source = f"SYNTHETIC_DEMO_DATA (n={len(raw_df)}, seed=42)"

    dev_df, calib_test_df = get_temporal_split(
        raw_df, date_col="submitted_at", test_fraction=0.2
    )
    splits = get_cv_splits(
        dev_df, target_col=TARGET_COLUMN, group_col="patient_id", n_splits=5
    )
    folds = _build_fold_cache(
        dev_df,
        splits,
        TARGET_COLUMN,
        smoothing=DEFAULT_SMOOTHING,
        include_catboost=True,
    )
    y_dev_all = dev_df[TARGET_COLUMN].astype("int64").to_numpy()

    mid = len(calib_test_df) // 2
    cal_df = calib_test_df.iloc[:mid].reset_index(drop=True)
    test_df = calib_test_df.iloc[mid:].reset_index(drop=True)

    dev_enc, cal_enc, _ = fit_apply_fold_encodings(
        dev_df.reset_index(drop=True), cal_df, target_col=TARGET_COLUMN, smoothing=DEFAULT_SMOOTHING
    )
    _, test_enc, _ = fit_apply_fold_encodings(
        dev_df.reset_index(drop=True), test_df, target_col=TARGET_COLUMN, smoothing=DEFAULT_SMOOTHING
    )
    X_dev_std = _prep_dtypes(dev_enc.loc[:, ALL_FEATURES])
    X_cal_std = _prep_dtypes(cal_enc.loc[:, ALL_FEATURES])
    X_test_std = _prep_dtypes(test_enc.loc[:, ALL_FEATURES])
    X_dev_std, X_cal_std = _align_category_dtypes(X_dev_std, X_cal_std)
    _, X_test_std = _align_category_dtypes(X_dev_std, X_test_std)

    X_dev_cb = _prep_dtypes(dev_enc.loc[:, ALL_FEATURES], catboost=True)
    X_cal_cb = _prep_dtypes(cal_enc.loc[:, ALL_FEATURES], catboost=True)
    X_test_cb = _prep_dtypes(test_enc.loc[:, ALL_FEATURES], catboost=True)
    y_dev = dev_df[TARGET_COLUMN].astype("int64").to_numpy()
    y_cal = cal_df[TARGET_COLUMN].astype("int64").to_numpy()
    y_test = test_df[TARGET_COLUMN].astype("int64").to_numpy()

    active_seeds = SEEDS[:2] if fast else SEEDS
    n_est = 150 if fast else 220
    es_rounds = 30 if fast else 40
    eff_trials = min(n_trials, 5) if fast else n_trials

    # =====================================================================
    # 1. Multi-seed stability check
    # =====================================================================
    model_names = ("catboost", "lightgbm", "xgboost", "hist_gradient_boosting")
    seed_rows: dict[str, list[dict[str, Any]]] = {m: [] for m in model_names}
    last_models: dict[str, Any] = {}
    latencies: dict[str, float] = {}
    sizes_mb: dict[str, float] = {}

    for m_name in model_names:
        for seed in active_seeds:
            oof = np.full(len(dev_df), np.nan, dtype="float64")
            total_fit = 0.0
            fold_model = None
            for fold in folds:
                fold_model, probs, elapsed = _fit_booster(
                    m_name,
                    fold,
                    seed=seed,
                    n_estimators=n_est,
                    early_stopping_rounds=es_rounds,
                )
                oof[fold["val_idx"]] = probs
                total_fit += elapsed
            m = _metrics(y_dev_all, oof)
            m["fit_sec"] = total_fit
            seed_rows[m_name].append(m)
            last_models[m_name] = fold_model

        sample_row = (
            X_test_cb.iloc[[0]] if m_name == "catboost" else X_test_std.iloc[[0]]
        )
        latencies[m_name] = _single_row_latency_ms(last_models[m_name], sample_row)
        sizes_mb[m_name] = _artifact_size_mb(last_models[m_name])

    cb_pr = np.array([r["pr_auc"] for r in seed_rows["catboost"]])
    lgb_pr = np.array([r["pr_auc"] for r in seed_rows["lightgbm"]])
    pr_gap = float(cb_pr.mean() - lgb_pr.mean())
    combined_std = float(np.sqrt(cb_pr.std() ** 2 + lgb_pr.std() ** 2))
    gap_exceeds_2std = bool(pr_gap > 2.0 * max(combined_std, 1e-9))

    # =====================================================================
    # 2. Optuna across all 4 boosters (resumable SQLite)
    # =====================================================================
    import optuna

    optuna.logging.set_verbosity(optuna.logging.WARNING)
    storage_url = f"sqlite:///{OPTUNA_DB_PATH.as_posix()}"
    optuna_summary: list[dict[str, Any]] = []

    search_bounds: dict[str, dict[str, tuple[float, float]]] = {
        "lightgbm": {
            "num_leaves": (15, 47),
            "min_child_samples": (15, 60),
            "learning_rate": (0.015, 0.08),
            "reg_lambda": (0.5, 10.0),
        },
        "xgboost": {
            "max_depth": (3, 7),
            "min_child_weight": (1, 15),
            "learning_rate": (0.015, 0.08),
            "reg_lambda": (0.5, 10.0),
        },
        "catboost": {
            "depth": (4, 7),
            "l2_leaf_reg": (1.0, 12.0),
            "learning_rate": (0.02, 0.08),
        },
        "hist_gradient_boosting": {
            "max_depth": (3, 8),
            "l2_regularization": (0.5, 10.0),
            "learning_rate": (0.02, 0.08),
        },
    }

    for m_name in model_names:
        study_name = f"mediclaim_{m_name}_{'fast' if fast else 'full'}"
        study = optuna.create_study(
            study_name=study_name,
            storage=storage_url,
            load_if_exists=True,
            direction="maximize",
            sampler=optuna.samplers.TPESampler(seed=42),
            pruner=optuna.pruners.MedianPruner(n_startup_trials=3),
        )

        def _objective(trial: optuna.Trial, booster_name: str = m_name) -> float:
            if booster_name == "lightgbm":
                p = {
                    "num_leaves": trial.suggest_int("num_leaves", 15, 47),
                    "min_child_samples": trial.suggest_int("min_child_samples", 15, 60),
                    "learning_rate": trial.suggest_float("learning_rate", 0.015, 0.08, log=True),
                    "reg_lambda": trial.suggest_float("reg_lambda", 0.5, 10.0, log=True),
                }
            elif booster_name == "xgboost":
                p = {
                    "max_depth": trial.suggest_int("max_depth", 3, 7),
                    "min_child_weight": trial.suggest_int("min_child_weight", 1, 15),
                    "learning_rate": trial.suggest_float("learning_rate", 0.015, 0.08, log=True),
                    "reg_lambda": trial.suggest_float("reg_lambda", 0.5, 10.0, log=True),
                }
            elif booster_name == "catboost":
                p = {
                    "depth": trial.suggest_int("depth", 4, 7),
                    "l2_leaf_reg": trial.suggest_float("l2_leaf_reg", 1.0, 12.0, log=True),
                    "learning_rate": trial.suggest_float("learning_rate", 0.02, 0.08, log=True),
                }
            else:
                p = {
                    "max_depth": trial.suggest_int("max_depth", 3, 8),
                    "l2_regularization": trial.suggest_float("l2_regularization", 0.5, 10.0, log=True),
                    "learning_rate": trial.suggest_float("learning_rate", 0.02, 0.08, log=True),
                }
            oof = np.full(len(dev_df), np.nan, dtype="float64")
            for f_idx, fold in enumerate(folds):
                _, probs, _ = _fit_booster(
                    booster_name,
                    fold,
                    seed=42,
                    n_estimators=160 if booster_name != "catboost" else 140,
                    early_stopping_rounds=25,
                    extra_params=p,
                )
                oof[fold["val_idx"]] = probs
                if f_idx >= 1:
                    partial_mask = ~np.isnan(oof)
                    partial_pr = float(
                        average_precision_score(y_dev_all[partial_mask], oof[partial_mask])
                    )
                    trial.report(partial_pr, step=f_idx)
                    if trial.should_prune():
                        raise optuna.TrialPruned()
            m = _metrics(y_dev_all, oof)
            trial.set_user_attr("log_loss", m["log_loss"])
            trial.set_user_attr("brier", m["brier"])
            return m["pr_auc"]

        remaining = max(0, eff_trials - len(study.trials))
        if remaining > 0:
            study.optimize(_objective, n_trials=remaining, show_progress_bar=False)
        best = study.best_trial
        hits = _check_bound_hits(best.params, search_bounds[m_name])
        optuna_summary.append(
            {
                "model": m_name,
                "trials": len(study.trials),
                "best_pr_auc": float(best.value),
                "log_loss": float(best.user_attrs.get("log_loss", float("nan"))),
                "brier": float(best.user_attrs.get("brier", float("nan"))),
                "params": best.params,
                "bound_hits": ", ".join(hits) if hits else "none",
            }
        )

    # XGBoost save_model(".json") vs joblib comparison
    xgb_model = last_models["xgboost"]
    with tempfile.TemporaryDirectory() as tmp:
        json_path = Path(tmp) / "xgb.json"
        jl_path = Path(tmp) / "xgb.joblib"
        xgb_model.save_model(str(json_path))
        joblib.dump(xgb_model, jl_path)
        xgb_json_mb = os.path.getsize(json_path) / (1024.0 * 1024.0)
        xgb_jl_mb = os.path.getsize(jl_path) / (1024.0 * 1024.0)
        xgb_reloaded = xgb.XGBClassifier()
        xgb_reloaded.load_model(str(json_path))
        p_orig = xgb_model.predict_proba(X_test_std)[:, 1]
        p_json = xgb_reloaded.predict_proba(X_test_std)[:, 1]
        p_jl = joblib.load(jl_path).predict_proba(X_test_std)[:, 1]
        xgb_json_diff = float(np.max(np.abs(p_orig - p_json)))
        xgb_jl_diff = float(np.max(np.abs(p_orig - p_jl)))

    # =====================================================================
    # 3. Monotonic constraints & EBM check
    # =====================================================================
    mono_results: list[dict[str, Any]] = []
    for m_name in ("lightgbm", "xgboost", "hist_gradient_boosting"):
        base_oof = np.full(len(dev_df), np.nan, dtype="float64")
        mono_oof = np.full(len(dev_df), np.nan, dtype="float64")
        last_mono = None
        for fold in folds:
            _, bp, _ = _fit_booster(
                m_name, fold, seed=42, n_estimators=n_est, early_stopping_rounds=es_rounds
            )
            base_oof[fold["val_idx"]] = bp
            mono_param: dict[str, Any]
            if m_name == "lightgbm":
                mono_param = {"monotone_constraints": MONOTONE_VECTOR}
            elif m_name == "xgboost":
                mono_param = {"monotone_constraints": tuple(MONOTONE_VECTOR)}
            else:
                mono_param = {"monotonic_cst": MONOTONE_VECTOR}
            last_mono, mp, _ = _fit_booster(
                m_name,
                fold,
                seed=42,
                n_estimators=n_est,
                early_stopping_rounds=es_rounds,
                extra_params=mono_param,
            )
            mono_oof[fold["val_idx"]] = mp
        bm = _metrics(y_dev_all, base_oof)
        mm = _metrics(y_dev_all, mono_oof)
        shap_dir = (
            _shap_direction_violations(last_mono, X_test_std, list(ALL_FEATURES))
            if m_name in ("lightgbm", "xgboost")
            else {"note": "TreeExplainer not used for HistGBM"}
        )
        mono_results.append(
            {
                "model": m_name,
                "base_pr": bm["pr_auc"],
                "mono_pr": mm["pr_auc"],
                "delta_pr": mm["pr_auc"] - bm["pr_auc"],
                "delta_ll": mm["log_loss"] - bm["log_loss"],
                "shap_checks": shap_dir,
            }
        )

    try:
        from interpret.glassbox import ExplainableBoostingClassifier  # type: ignore

        ebm_status = "INSTALLED"
        ebm = ExplainableBoostingClassifier(random_state=42)
        ebm.fit(X_dev_std, y_dev)
        ebm_probs = ebm.predict_proba(X_test_std)[:, 1]
        ebm_metrics = _metrics(y_test, ebm_probs)
        ebm_note = f"Test PR-AUC={ebm_metrics['pr_auc']:.4f}, Brier={ebm_metrics['brier']:.4f}; `predict_with_uncertainty` available={hasattr(ebm, 'predict_with_uncertainty')}"
    except ImportError:
        ebm_status = "NOT_INSTALLED"
        ebm_note = "`interpret` package not installed (`pip install interpret` to benchmark EBM glass-box GAM + `predict_with_uncertainty(X)` as an optional AMBER escalation signal)."

    # =====================================================================
    # 4. Rolling drift, calibration comparison & threshold sweep
    # =====================================================================
    ranked_models = sorted(
        model_names,
        key=lambda m: float(np.mean([r["pr_auc"] for r in seed_rows[m]])),
        reverse=True,
    )
    top2 = ranked_models[:2]

    # Rolling TimeSeriesSplit drift check on top 2 models
    rolling_splits = get_rolling_time_splits(dev_df, date_col="submitted_at", n_splits=4)
    rolling_rows: list[dict[str, Any]] = []
    rolling_folds = _build_fold_cache(
        dev_df, rolling_splits, TARGET_COLUMN, smoothing=DEFAULT_SMOOTHING, include_catboost=True
    )
    for m_name in top2:
        for idx, rf in enumerate(rolling_folds, start=1):
            _, probs, _ = _fit_booster(
                m_name, rf, seed=42, n_estimators=n_est, early_stopping_rounds=es_rounds
            )
            rm = _metrics(rf["y_val"], probs)
            rolling_rows.append(
                {
                    "model": m_name,
                    "split": f"T{idx}",
                    "n_train": rf["train_size"],
                    "n_val": rf["val_size"],
                    **rm,
                }
            )

    # Fit top 2 on full dev_df for calibration & untouched test evaluation
    dev_full_models: dict[str, Any] = {}
    dev_full_fold = {
        "X_train": X_dev_std,
        "y_train": y_dev,
        "X_val": X_cal_std,
        "y_val": y_cal,
        "X_train_catboost": X_dev_cb,
        "X_val_catboost": X_cal_cb,
        "scale_pos_weight": compute_scale_pos_weight(y_dev),
    }
    for m_name in top2:
        mdl, _, _ = _fit_booster(
            m_name, dev_full_fold, seed=42, n_estimators=n_est, early_stopping_rounds=es_rounds
        )
        dev_full_models[m_name] = mdl

    cal_methods = ["sigmoid", "isotonic"]
    sk_ver = tuple(int(p) for p in sklearn.__version__.split(".")[:2] if p.isdigit())
    if sk_ver >= (1, 8):
        cal_methods.insert(1, "temperature")

    cal_rows: list[dict[str, Any]] = []
    best_cal_probs: dict[str, np.ndarray] = {}
    for m_name in top2:
        mdl = dev_full_models[m_name]
        Xc = X_cal_cb if m_name == "catboost" else X_cal_std
        Xt = X_test_cb if m_name == "catboost" else X_test_std
        for method in cal_methods:
            note = ""
            if method == "isotonic" and len(cal_df) < 1000:
                note = f"WARN: n_cal={len(cal_df)} < 1000"
            try:
                with warnings.catch_warnings():
                    warnings.simplefilter("ignore")
                    cal = CalibratedClassifierCV(FrozenEstimator(mdl), method=method)
                    cal.fit(Xc, y_cal)
                    p_test = np.asarray(cal.predict_proba(Xt)[:, 1], dtype="float64")
                cm = _metrics(y_test, p_test)
                ece = float(compute_ece(y_test, np.clip(p_test, 0.0, 1.0), n_bins=10))
                cal_rows.append(
                    {"model": m_name, "method": method, **cm, "ece": ece, "note": note}
                )
                if method == "sigmoid":
                    best_cal_probs[m_name] = p_test
            except Exception as exc:
                cal_rows.append(
                    {
                        "model": m_name,
                        "method": method,
                        "pr_auc": float("nan"),
                        "roc_auc": float("nan"),
                        "log_loss": float("nan"),
                        "brier": float("nan"),
                        "ece": float("nan"),
                        "note": f"FAILED: {type(exc).__name__}",
                    }
                )

    # Blend check (50/50 of top 2 sigmoid-calibrated probabilities on untouched test)
    p1 = best_cal_probs[top2[0]]
    p2 = best_cal_probs[top2[1]]
    p_blend = 0.5 * p1 + 0.5 * p2
    blend_m = _metrics(y_test, p_blend)
    blend_ece = float(compute_ece(y_test, np.clip(p_blend, 0.0, 1.0), n_bins=10))

    # Threshold sweep under FN_cost=5.0, FP_cost=1.0
    sweep_rows: list[dict[str, Any]] = []
    ref_probs = best_cal_probs[top2[0]]
    for g_thr in (0.05, 0.10, 0.15, 0.20, 0.25):
        for r_thr in (0.45, 0.55, 0.65, 0.75):
            if g_thr >= r_thr:
                continue
            green_mask = ref_probs < g_thr
            red_mask = ref_probs >= r_thr
            amber_mask = (~green_mask) & (~red_mask)
            fn_green = int(np.sum(green_mask & (y_test == 1)))
            fp_red = int(np.sum(red_mask & (y_test == 0)))
            cost = 5.0 * fn_green + 1.0 * fp_red
            sweep_rows.append(
                {
                    "green": g_thr,
                    "red": r_thr,
                    "green_pct": 100.0 * float(np.mean(green_mask)),
                    "amber_pct": 100.0 * float(np.mean(amber_mask)),
                    "red_pct": 100.0 * float(np.mean(red_mask)),
                    "fn_green": fn_green,
                    "fp_red": fp_red,
                    "cost": cost,
                }
            )
    best_sweep = min(sweep_rows, key=lambda r: (r["cost"], r["red_pct"]))

    # =====================================================================
    # Write Markdown Report
    # =====================================================================
    lines: list[str] = [
        "# Next-Stage Upgrades #1–#3 Benchmark Report",
        "",
        f"- **Data source:** `{data_source}` *(NOT clinical ground truth)*",
        f"- **Environment:** `sklearn={sklearn.__version__}` | `seeds={list(active_seeds)}` | `optuna_trials={eff_trials}` | `fast={fast}`",
        f"- **Splits:** `dev={len(dev_df)}` | `calib={len(cal_df)}` | `test={len(test_df)}` (untouched chronological holdout)",
        "",
        "## 1. Multi-Seed Stability Check",
        "",
        "| Model | OOF PR-AUC (mean±std) | OOF ROC-AUC | OOF LogLoss | OOF Brier | Fit Sec (5-fold) | 1-Row Latency (ms) | Joblib Size (MB) |",
        "| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |",
    ]
    for m_name in model_names:
        rs = seed_rows[m_name]
        pr_m, pr_s = np.mean([r["pr_auc"] for r in rs]), np.std([r["pr_auc"] for r in rs])
        roc_m, roc_s = np.mean([r["roc_auc"] for r in rs]), np.std([r["roc_auc"] for r in rs])
        ll_m, ll_s = np.mean([r["log_loss"] for r in rs]), np.std([r["log_loss"] for r in rs])
        br_m, br_s = np.mean([r["brier"] for r in rs]), np.std([r["brier"] for r in rs])
        ft_m = np.mean([r["fit_sec"] for r in rs])
        lines.append(
            f"| {m_name} | {pr_m:.4f}±{pr_s:.4f} | {roc_m:.4f}±{roc_s:.4f} | {ll_m:.4f}±{ll_s:.4f} | {br_m:.4f}±{br_s:.4f} | {ft_m:.2f} | {latencies[m_name]:.2f} | {sizes_mb[m_name]:.3f} |"
        )
    lines.extend(
        [
            "",
            f"- **CatBoost vs LightGBM PR-AUC lead:** `{pr_gap:+.4f}` vs `2×combined_std = {2*combined_std:.4f}` → **exceeds 2×std: `{gap_exceeds_2std}`**",
            "",
            "## 2. Optuna Tuning Across All 4 Boosters (SQLite Resumable)",
            "",
            f"- Study DB: `{OPTUNA_DB_PATH}`",
            "",
            "| Model | Trials | Best OOF PR-AUC | LogLoss | Brier | Bound Hits | Best Params |",
            "| --- | ---: | ---: | ---: | ---: | --- | --- |",
        ]
    )
    for row in optuna_summary:
        lines.append(
            f"| {row['model']} | {row['trials']} | {row['best_pr_auc']:.4f} | {row['log_loss']:.4f} | {row['brier']:.4f} | {row['bound_hits']} | `{row['params']}` |"
        )
    lines.extend(
        [
            "",
            f"- **XGBoost serialization check:** `save_model('.json')` = `{xgb_json_mb:.3f} MB` (max prob diff `{xgb_json_diff:.2e}`) vs `joblib` = `{xgb_jl_mb:.3f} MB` (max prob diff `{xgb_jl_diff:.2e}`).",
            "",
            "## 3. Monotonic Constraints & EBM Challenger",
            "",
            "| Model | Base OOF PR-AUC | Mono OOF PR-AUC | Δ PR-AUC | Δ LogLoss | SHAP Directional Consistency |",
            "| --- | ---: | ---: | ---: | ---: | --- |",
        ]
    )
    for row in mono_results:
        lines.append(
            f"| {row['model']} | {row['base_pr']:.4f} | {row['mono_pr']:.4f} | {row['delta_pr']:+.4f} | {row['delta_ll']:+.4f} | `{row['shap_checks']}` |"
        )
    lines.extend(
        [
            "",
            f"- **EBM (`ExplainableBoostingClassifier`):** `{ebm_status}` — {ebm_note}",
            "",
            "## 4. Rolling Drift (`TimeSeriesSplit`), Calibration & Thresholds",
            "",
            "### Rolling Time-Series Drift (Top 2 Models)",
            "",
            "| Model | Split | n_train | n_val | PR-AUC | ROC-AUC | LogLoss | Brier |",
            "| --- | --- | ---: | ---: | ---: | ---: | ---: | ---: |",
        ]
    )
    for r in rolling_rows:
        lines.append(
            f"| {r['model']} | {r['split']} | {r['n_train']} | {r['n_val']} | {r['pr_auc']:.4f} | {r['roc_auc']:.4f} | {r['log_loss']:.4f} | {r['brier']:.4f} |"
        )
    lines.extend(
        [
            "",
            "### Calibration Comparison (Untouched Test Half)",
            "",
            "| Model | Method | Test PR-AUC | Test ROC-AUC | Test LogLoss | Test Brier | Test ECE | Notes |",
            "| --- | --- | ---: | ---: | ---: | ---: | ---: | --- |",
        ]
    )
    for r in cal_rows:
        lines.append(
            f"| {r['model']} | {r['method']} | {r['pr_auc']:.4f} | {r['roc_auc']:.4f} | {r['log_loss']:.4f} | {r['brier']:.4f} | {r['ece']:.4f} | {r['note'] or '—'} |"
        )
    lines.append(
        f"| 50/50 Blend ({top2[0]}+{top2[1]}) | sigmoid | {blend_m['pr_auc']:.4f} | {blend_m['roc_auc']:.4f} | {blend_m['log_loss']:.4f} | {blend_m['brier']:.4f} | {blend_ece:.4f} | Untouched test |"
    )
    lines.extend(
        [
            "",
            f"### `(GREEN_MAX_RISK, RED_MIN_RISK)` Sweep on `{top2[0]}` (`FN_cost=5.0, FP_cost=1.0`)",
            "",
            "| GREEN | RED | Green % | Amber % | Red % | FN (Green) | FP (Red) | Total Cost |",
            "| ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |",
        ]
    )
    for r in sorted(sweep_rows, key=lambda x: x["cost"])[:8]:
        lines.append(
            f"| {r['green']:.2f} | {r['red']:.2f} | {r['green_pct']:.1f}% | {r['amber_pct']:.1f}% | {r['red_pct']:.1f}% | {r['fn_green']} | {r['fp_red']} | {r['cost']:.1f} |"
        )
    lines.extend(
        [
            "",
            "## 5. Promotion Verdict (No Changes Applied)",
            "",
            f"- **Winner / Candidate:** `{top2[0]}` leads multi-seed OOF PR-AUC; gap vs LightGBM is `{pr_gap:+.4f}` (`exceeds_2std={gap_exceeds_2std}`). Compare `{top2[0]}` (`sigmoid` calibrated) against the 50/50 `{top2[0]}+{top2[1]}` blend (Test PR-AUC `{blend_m['pr_auc']:.4f}`, ECE `{blend_ece:.4f}`).",
            f"- **Calibration:** Prefer `sigmoid` (or `temperature` where lower ECE) — do **not** promote `isotonic` on `n_cal={len(cal_df)} < 1000`.",
            f"- **Recommended SLA Thresholds:** `GREEN_MAX_RISK={best_sweep['green']:.2f}`, `RED_MIN_RISK={best_sweep['red']:.2f}` (`Green {best_sweep['green_pct']:.1f}%`, `Amber {best_sweep['amber_pct']:.1f}%`, `Red {best_sweep['red_pct']:.1f}%`, cost `{best_sweep['cost']:.1f}`).",
            "- **Caveat:** Results are strictly on **`SYNTHETIC_DEMO_DATA`** (linear latent score + logistic noise). Do **not** promote any model for clinical/production use until re-validated on de-identified real claims in shadow mode.",
        ]
    )

    report = "\n".join(lines) + "\n"
    REPORT_PATH.parent.mkdir(parents=True, exist_ok=True)
    REPORT_PATH.write_text(report, encoding="utf-8")
    return report


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--input", default=None)
    parser.add_argument("--fast", action="store_true")
    parser.add_argument("--trials", type=int, default=30)
    args = parser.parse_args()
    report = run_benchmark(input_path=args.input, fast=args.fast, n_trials=args.trials)
    print(report)
    print(f"\n[Saved report to {REPORT_PATH}]")


if __name__ == "__main__":
    main()
