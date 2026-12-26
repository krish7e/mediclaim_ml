"""Quick Win #5: Regularized LogisticRegression baseline & error-slice report.

Read-only experiment: never modifies production modules or overwrites artifacts/.
"""

from __future__ import annotations

import argparse
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd
from sklearn.calibration import CalibratedClassifierCV
from sklearn.compose import ColumnTransformer
from sklearn.frozen import FrozenEstimator
from sklearn.impute import SimpleImputer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import average_precision_score, log_loss, roc_auc_score
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder, StandardScaler

from mediclaim_ml.calibrate_explain import compute_ece
from mediclaim_ml.cv_strategy import get_cv_splits, get_temporal_split
from mediclaim_ml.features import (
    ALL_FEATURES,
    CATEGORICAL_FEATURES,
    NUMERIC_FEATURES,
    fit_apply_fold_encodings,
)
from mediclaim_ml.run_demo_training import (
    DEMO_ROWS,
    DEMO_SEED,
    TARGET_COLUMN,
    _validate_external_csv,
    generate_synthetic_demo_data,
)
from mediclaim_ml.train_risk_model import (
    DEFAULT_LGBM_PARAMS,
    DEFAULT_SMOOTHING,
    EARLY_STOPPING_ROUNDS,
    _align_category_dtypes,
    _build_fold_cache,
    _fit_lgbm_fold,
    _make_lgbm_classifier,
    _prep_dtypes,
    compute_scale_pos_weight,
)

C_VALUES = (0.1, 1.0, 10.0)
ECE_BINS = 10
REPORT_PATH = Path(__file__).resolve().parent / "baseline_slice_report.md"


def _make_logreg_pipeline(c_value: float, random_state: int) -> Pipeline:
    preprocessor = ColumnTransformer(
        transformers=[
            (
                "num",
                Pipeline(
                    [
                        ("imputer", SimpleImputer(strategy="median")),
                        ("scaler", StandardScaler()),
                    ]
                ),
                list(NUMERIC_FEATURES),
            ),
            (
                "cat",
                Pipeline(
                    [
                        ("imputer", SimpleImputer(strategy="most_frequent")),
                        ("onehot", OneHotEncoder(handle_unknown="ignore")),
                    ]
                ),
                list(CATEGORICAL_FEATURES),
            ),
        ]
    )
    return Pipeline(
        [
            ("preprocess", preprocessor),
            (
                "clf",
                LogisticRegression(
                    C=float(c_value),
                    class_weight="balanced",
                    max_iter=2000,
                    random_state=int(random_state),
                ),
            ),
        ]
    )


def _overall_metrics(y_true: np.ndarray, probs: np.ndarray) -> dict[str, float]:
    y = np.asarray(y_true, dtype="float64").reshape(-1)
    p = np.clip(np.asarray(probs, dtype="float64").reshape(-1), 1e-6, 1.0 - 1e-6)
    return {
        "pr_auc": float(average_precision_score(y, p)),
        "roc_auc": float(roc_auc_score(y, p)),
        "log_loss": float(log_loss(y, p, labels=[0, 1])),
        "brier": float(np.mean((y - probs) ** 2)),
        "ece": float(compute_ece(y, np.clip(probs, 0.0, 1.0), n_bins=ECE_BINS)),
    }


def _slice_metrics(
    y_true: np.ndarray,
    probs: np.ndarray,
    *,
    overall_brier: float,
    overall_ece: float,
) -> dict[str, Any]:
    y = np.asarray(y_true, dtype="int64")
    p = np.clip(np.asarray(probs, dtype="float64"), 0.0, 1.0)
    n = int(y.size)
    pos_rate = float(np.mean(y)) if n else 0.0
    pr_auc: str | float = (
        float(average_precision_score(y, p))
        if len(np.unique(y)) >= 2
        else "N/A"
    )
    brier = float(np.mean((y - p) ** 2)) if n else 0.0
    ece = float(compute_ece(y, p, n_bins=ECE_BINS)) if n else 0.0
    fn_015 = int(np.sum((p < 0.15) & (y == 1)))
    fn_065 = int(np.sum((p < 0.65) & (y == 1)))
    high_err = n >= 20 and (
        brier > 1.5 * overall_brier or ece > 1.5 * overall_ece
    )
    return {
        "n": n,
        "pos_rate": pos_rate,
        "pr_auc": pr_auc,
        "brier": brier,
        "ece": ece,
        "fn_015": fn_015,
        "fn_065": fn_065,
        "high_err": high_err,
    }


def _fmt_pr(value: str | float) -> str:
    return value if isinstance(value, str) else f"{value:.4f}"


def _build_slice_rows(
    test_frame: pd.DataFrame,
    y_test: np.ndarray,
    lgbm_probs: np.ndarray,
    lr_probs: np.ndarray,
    overall_lgbm: dict[str, float],
    overall_lr: dict[str, float],
    slice_name: str,
    groups: pd.Series,
) -> list[dict[str, Any]]:
    rows: list[dict[str, Any]] = []
    for label in sorted(groups.dropna().unique().tolist(), key=lambda x: str(x)):
        mask = (groups == label).to_numpy()
        if int(mask.sum()) == 0:
            continue
        lg = _slice_metrics(
            y_test[mask],
            lgbm_probs[mask],
            overall_brier=overall_lgbm["brier"],
            overall_ece=overall_lgbm["ece"],
        )
        lr = _slice_metrics(
            y_test[mask],
            lr_probs[mask],
            overall_brier=overall_lr["brier"],
            overall_ece=overall_lr["ece"],
        )
        flags: list[str] = []
        if lg["high_err"]:
            flags.append("LGBM>1.5x")
        if lr["high_err"]:
            flags.append("LR>1.5x")
        if lg["n"] >= 20:
            lr_beats_brier = lr["brier"] <= lg["brier"] + 1e-12
            lr_beats_pr = (
                isinstance(lr["pr_auc"], float)
                and isinstance(lg["pr_auc"], float)
                and lr["pr_auc"] >= lg["pr_auc"] - 1e-12
            )
            if lr_beats_brier or lr_beats_pr:
                flags.append("LR>=LGBM")
        rows.append(
            {
                "slice_group": slice_name,
                "slice_value": str(label),
                "n": lg["n"],
                "pos_rate": lg["pos_rate"],
                "lgbm_pr_auc": lg["pr_auc"],
                "lr_pr_auc": lr["pr_auc"],
                "lgbm_brier": lg["brier"],
                "lr_brier": lr["brier"],
                "lgbm_ece": lg["ece"],
                "lr_ece": lr["ece"],
                "lgbm_fn_015": lg["fn_015"],
                "lgbm_fn_065": lg["fn_065"],
                "lr_fn_015": lr["fn_015"],
                "lr_fn_065": lr["fn_065"],
                "flags": ", ".join(flags) if flags else "—",
            }
        )
    return rows


def run_experiment(
    input_path: str | Path | None = None,
    *,
    seed: int = DEMO_SEED,
    n_rows: int = DEMO_ROWS,
) -> str:
    if input_path is not None:
        raw_df = pd.read_csv(input_path)
        _validate_external_csv(
            raw_df,
            target_col=TARGET_COLUMN,
            date_col="submitted_at",
            group_col="patient_id",
        )
        data_source = f"EXTERNAL_CSV ({Path(input_path).name})"
    else:
        raw_df = generate_synthetic_demo_data(n_rows=n_rows, seed=seed)
        data_source = f"SYNTHETIC_DEMO_DATA (n={len(raw_df)}, seed={seed})"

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
        include_catboost=False,
    )
    y_dev_all = (
        pd.to_numeric(dev_df[TARGET_COLUMN], errors="raise")
        .astype("int64")
        .to_numpy()
    )

    # 1. LogisticRegression C sweep on identical StratifiedGroupKFold folds
    lr_cv_results: list[dict[str, Any]] = []
    lr_oof_by_c: dict[float, np.ndarray] = {}
    for c_val in C_VALUES:
        oof = np.full(len(dev_df), np.nan, dtype="float64")
        for fold in folds:
            # Pass object-typed categoricals so SimpleImputer(most_frequent) + OneHotEncoder work cleanly
            X_tr = fold["X_train"].copy()
            X_va = fold["X_val"].copy()
            for col in CATEGORICAL_FEATURES:
                X_tr[col] = X_tr[col].astype(object)
                X_va[col] = X_va[col].astype(object)
            pipe = _make_logreg_pipeline(c_val, random_state=seed)
            pipe.fit(X_tr, fold["y_train"])
            oof[fold["val_idx"]] = pipe.predict_proba(X_va)[:, 1]
        metrics = _overall_metrics(y_dev_all, oof)
        lr_oof_by_c[c_val] = oof
        lr_cv_results.append({"C": c_val, **metrics})

    best_lr_entry = max(
        lr_cv_results, key=lambda r: (r["pr_auc"], -r["log_loss"])
    )
    best_c = float(best_lr_entry["C"])

    # 2. LightGBM on identical StratifiedGroupKFold folds
    lgbm_oof = np.full(len(dev_df), np.nan, dtype="float64")
    lgbm_best_iters: list[int] = []
    for fold in folds:
        probs, best_iter, _ = _fit_lgbm_fold(
            fold,
            n_estimators=300,
            lgbm_params=DEFAULT_LGBM_PARAMS,
            early_stopping_rounds=EARLY_STOPPING_ROUNDS,
            random_state=seed,
        )
        lgbm_oof[fold["val_idx"]] = probs
        lgbm_best_iters.append(best_iter)
    lgbm_cv_metrics = _overall_metrics(y_dev_all, lgbm_oof)
    median_best_iter = int(max(1, round(float(np.median(lgbm_best_iters)))))

    # 3. Retrain both on all dev_df -> calibrate on first half of calib_test_df -> eval second half
    mid = len(calib_test_df) // 2
    cal_df = calib_test_df.iloc[:mid].reset_index(drop=True)
    test_df = calib_test_df.iloc[mid:].reset_index(drop=True)

    dev_enc, cal_enc, enc_state = fit_apply_fold_encodings(
        dev_df.reset_index(drop=True),
        cal_df,
        target_col=TARGET_COLUMN,
        smoothing=DEFAULT_SMOOTHING,
    )
    _, test_enc, _ = fit_apply_fold_encodings(
        dev_df.reset_index(drop=True),
        test_df,
        target_col=TARGET_COLUMN,
        smoothing=DEFAULT_SMOOTHING,
    )
    X_dev_lgb = _prep_dtypes(dev_enc.loc[:, ALL_FEATURES])
    X_cal_lgb = _prep_dtypes(cal_enc.loc[:, ALL_FEATURES])
    X_test_lgb = _prep_dtypes(test_enc.loc[:, ALL_FEATURES])
    X_dev_lgb, X_cal_lgb = _align_category_dtypes(X_dev_lgb, X_cal_lgb)
    _, X_test_lgb = _align_category_dtypes(X_dev_lgb, X_test_lgb)

    y_dev = dev_df[TARGET_COLUMN].astype("int64").to_numpy()
    y_cal = cal_df[TARGET_COLUMN].astype("int64").to_numpy()
    y_test = test_df[TARGET_COLUMN].astype("int64").to_numpy()

    lgbm_model = _make_lgbm_classifier(
        scale_pos_weight=compute_scale_pos_weight(y_dev),
        n_estimators=median_best_iter,
        params=DEFAULT_LGBM_PARAMS,
        random_state=seed,
    )
    lgbm_model.fit(X_dev_lgb, y_dev)
    lgbm_cal = CalibratedClassifierCV(
        FrozenEstimator(lgbm_model), method="sigmoid"
    )
    lgbm_cal.fit(X_cal_lgb, y_cal)
    lgbm_test_probs = lgbm_cal.predict_proba(X_test_lgb)[:, 1]
    lgbm_test_metrics = _overall_metrics(y_test, lgbm_test_probs)

    X_dev_lr = dev_enc.loc[:, ALL_FEATURES].copy()
    X_cal_lr = cal_enc.loc[:, ALL_FEATURES].copy()
    X_test_lr = test_enc.loc[:, ALL_FEATURES].copy()
    for col in CATEGORICAL_FEATURES:
        X_dev_lr[col] = X_dev_lr[col].astype(object)
        X_cal_lr[col] = X_cal_lr[col].astype(object)
        X_test_lr[col] = X_test_lr[col].astype(object)

    lr_model = _make_logreg_pipeline(best_c, random_state=seed)
    lr_model.fit(X_dev_lr, y_dev)
    lr_cal = CalibratedClassifierCV(
        FrozenEstimator(lr_model), method="sigmoid"
    )
    lr_cal.fit(X_cal_lr, y_cal)
    lr_test_probs = lr_cal.predict_proba(X_test_lr)[:, 1]
    lr_test_metrics = _overall_metrics(y_test, lr_test_probs)

    # 4. Slice error analysis on untouched chronological test set
    ocr_quartiles = pd.qcut(
        test_enc["ocr_chars_per_page"], q=4, labels=["Q1", "Q2", "Q3", "Q4"], duplicates="drop"
    )
    missing_flag = test_enc["missing_policy_inception_flag"].fillna(0).astype(int).astype(str)

    all_slice_rows: list[dict[str, Any]] = []
    all_slice_rows.extend(
        _build_slice_rows(
            test_enc, y_test, lgbm_test_probs, lr_test_probs, lgbm_test_metrics, lr_test_metrics,
            "payer_id", test_df["payer_id"].astype(str),
        )
    )
    all_slice_rows.extend(
        _build_slice_rows(
            test_enc, y_test, lgbm_test_probs, lr_test_probs, lgbm_test_metrics, lr_test_metrics,
            "hospital_tier", test_df["hospital_tier"].astype(str),
        )
    )
    all_slice_rows.extend(
        _build_slice_rows(
            test_enc, y_test, lgbm_test_probs, lr_test_probs, lgbm_test_metrics, lr_test_metrics,
            "ocr_chars_per_page_quartile", ocr_quartiles.astype(str),
        )
    )
    all_slice_rows.extend(
        _build_slice_rows(
            test_enc, y_test, lgbm_test_probs, lr_test_probs, lgbm_test_metrics, lr_test_metrics,
            "missing_policy_inception_flag", missing_flag,
        )
    )

    lines: list[str] = [
        "# Quick Win #5 — Baseline & Error-Slice Report",
        "",
        f"- **Data source:** `{data_source}`",
        f"- **Splits:** `dev={len(dev_df)}` (5-fold `StratifiedGroupKFold`) | `calib={len(cal_df)}` | `test={len(test_df)}` (untouched chronological holdout)",
        f"- **LightGBM median best iteration:** `{median_best_iter}`",
        f"- **Selected LogisticRegression C:** `{best_c}`",
        f"- **Calibration:** `CalibratedClassifierCV(FrozenEstimator(model), method='sigmoid')`",
        "",
        "## 1. LogisticRegression `C` Sweep (OOF on `dev_df`)",
        "",
        "| C | OOF PR-AUC | OOF ROC-AUC | OOF LogLoss | OOF Brier | OOF ECE (10-bin) |",
        "| --- | ---: | ---: | ---: | ---: | ---: |",
    ]
    for r in lr_cv_results:
        lines.append(
            f"| {r['C']} | {r['pr_auc']:.4f} | {r['roc_auc']:.4f} | {r['log_loss']:.4f} | {r['brier']:.4f} | {r['ece']:.4f} |"
        )

    lines.extend(
        [
            "",
            "## 2. Overall Model Comparison (OOF CV vs Calibrated Test Holdout)",
            "",
            "| Model | Split | PR-AUC | ROC-AUC | LogLoss | Brier | ECE (10-bin) |",
            "| --- | --- | ---: | ---: | ---: | ---: | ---: |",
            f"| LogisticRegression (C={best_c}) | OOF CV | {best_lr_entry['pr_auc']:.4f} | {best_lr_entry['roc_auc']:.4f} | {best_lr_entry['log_loss']:.4f} | {best_lr_entry['brier']:.4f} | {best_lr_entry['ece']:.4f} |",
            f"| LightGBM (n={median_best_iter}) | OOF CV | {lgbm_cv_metrics['pr_auc']:.4f} | {lgbm_cv_metrics['roc_auc']:.4f} | {lgbm_cv_metrics['log_loss']:.4f} | {lgbm_cv_metrics['brier']:.4f} | {lgbm_cv_metrics['ece']:.4f} |",
            f"| LogisticRegression (C={best_c}) | Calibrated Test | {lr_test_metrics['pr_auc']:.4f} | {lr_test_metrics['roc_auc']:.4f} | {lr_test_metrics['log_loss']:.4f} | {lr_test_metrics['brier']:.4f} | {lr_test_metrics['ece']:.4f} |",
            f"| LightGBM (n={median_best_iter}) | Calibrated Test | {lgbm_test_metrics['pr_auc']:.4f} | {lgbm_test_metrics['roc_auc']:.4f} | {lgbm_test_metrics['log_loss']:.4f} | {lgbm_test_metrics['brier']:.4f} | {lgbm_test_metrics['ece']:.4f} |",
            "",
            "## 3. Error Slicing on Untouched Chronological Test Set",
            "",
            "| Slice Group | Value | n | Pos Rate | LGBM PR-AUC | LR PR-AUC | LGBM Brier | LR Brier | LGBM ECE | LR ECE | LGBM FN@0.15/0.65 | LR FN@0.15/0.65 | Flags |",
            "| --- | --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | --- |",
        ]
    )
    for row in all_slice_rows:
        lines.append(
            f"| {row['slice_group']} | {row['slice_value']} | {row['n']} | {row['pos_rate']:.3f} | "
            f"{_fmt_pr(row['lgbm_pr_auc'])} | {_fmt_pr(row['lr_pr_auc'])} | "
            f"{row['lgbm_brier']:.4f} | {row['lr_brier']:.4f} | "
            f"{row['lgbm_ece']:.4f} | {row['lr_ece']:.4f} | "
            f"{row['lgbm_fn_015']}/{row['lgbm_fn_065']} | {row['lr_fn_015']}/{row['lr_fn_065']} | "
            f"{row['flags']} |"
        )

    flagged = [r for r in all_slice_rows if r["flags"] != "—"]
    lines.extend(
        [
            "",
            f"## 4. Flagged Slices Summary ({len(flagged)} flagged)",
            "",
            "- Threshold rule (`n >= 20`): `LGBM>1.5x` / `LR>1.5x` if slice Brier or ECE exceeds `1.5x` overall test metric; `LR>=LGBM` if LogisticRegression matches or beats LightGBM on Brier or PR-AUC.",
            "",
        ]
    )
    for r in flagged:
        lines.append(
            f"- **{r['slice_group']} = {r['slice_value']}** (`n={r['n']}`): `{r['flags']}`"
        )
    if not flagged:
        lines.append("- None.")

    report = "\n".join(lines) + "\n"
    REPORT_PATH.parent.mkdir(parents=True, exist_ok=True)
    REPORT_PATH.write_text(report, encoding="utf-8")
    return report


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--input", default=None, help="Optional raw claims CSV path.")
    parser.add_argument("--seed", type=int, default=DEMO_SEED)
    parser.add_argument("--n-rows", type=int, default=DEMO_ROWS)
    args = parser.parse_args()
    report = run_experiment(args.input, seed=args.seed, n_rows=args.n_rows)
    print(report)
    print(f"\n[Saved report to {REPORT_PATH}]")


if __name__ == "__main__":
    main()
