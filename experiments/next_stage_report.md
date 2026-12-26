# Next-Stage Upgrades #1–#3 Benchmark Report

- **Data source:** `SYNTHETIC_DEMO_DATA (n=2500, seed=42)` *(NOT clinical ground truth)*
- **Environment:** `sklearn=1.10.0` | `seeds=[42, 101]` | `optuna_trials=5` | `fast=True`
- **Splits:** `dev=2000` | `calib=250` | `test=250` (untouched chronological holdout)

## 1. Multi-Seed Stability Check

| Model | OOF PR-AUC (mean±std) | OOF ROC-AUC | OOF LogLoss | OOF Brier | Fit Sec (5-fold) | 1-Row Latency (ms) | Joblib Size (MB) |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| catboost | 0.7606±0.0019 | 0.9333±0.0002 | 0.3255±0.0004 | 0.1001±0.0002 | 34.43 | 1.94 | 0.161 |
| lightgbm | 0.7187±0.0033 | 0.9249±0.0009 | 0.2727±0.0007 | 0.0848±0.0004 | 1.32 | 4.38 | 0.310 |
| xgboost | 0.7474±0.0018 | 0.9306±0.0007 | 0.2910±0.0013 | 0.0904±0.0005 | 4.06 | 5.29 | 0.276 |
| hist_gradient_boosting | 0.7129±0.0011 | 0.9194±0.0008 | 0.2765±0.0014 | 0.0860±0.0004 | 3.46 | 11.23 | 0.432 |

- **CatBoost vs LightGBM PR-AUC lead:** `+0.0419` vs `2×combined_std = 0.0075` → **exceeds 2×std: `True`**

## 2. Optuna Tuning Across All 4 Boosters (SQLite Resumable)

- Study DB: `C:\mediclaim_ml\experiments\optuna_studies.sqlite3`

| Model | Trials | Best OOF PR-AUC | LogLoss | Brier | Bound Hits | Best Params |
| --- | ---: | ---: | ---: | ---: | --- | --- |
| catboost | 5 | 0.7651 | 0.3008 | 0.0934 | none | `{'depth': 6, 'l2_leaf_reg': 1.0524813290090214, 'learning_rate': 0.07673153969583452}` |
| lightgbm | 5 | 0.7479 | 0.2634 | 0.0830 | none | `{'num_leaves': 27, 'min_child_samples': 58, 'learning_rate': 0.05107988650278712, 'reg_lambda': 3.0049873591901566}` |
| xgboost | 5 | 0.7611 | 0.2770 | 0.0864 | min_child_weight=MAX(15) | `{'max_depth': 4, 'min_child_weight': 15, 'learning_rate': 0.05107988650278712, 'reg_lambda': 3.0049873591901566}` |
| hist_gradient_boosting | 5 | 0.7422 | 0.2913 | 0.0904 | max_depth=MIN(3) | `{'max_depth': 3, 'l2_regularization': 6.697167353375242, 'learning_rate': 0.04601901242650019}` |

- **XGBoost serialization check:** `save_model('.json')` = `0.340 MB` (max prob diff `0.00e+00`) vs `joblib` = `0.276 MB` (max prob diff `0.00e+00`).

## 3. Monotonic Constraints & EBM Challenger

| Model | Base OOF PR-AUC | Mono OOF PR-AUC | Δ PR-AUC | Δ LogLoss | SHAP Directional Consistency |
| --- | ---: | ---: | ---: | ---: | --- |
| lightgbm | 0.7155 | 0.7065 | -0.0090 | +0.0119 | `{'amount_to_sum_insured_ratio': 'r=+0.97(OK)', 'room_rent_to_cap_ratio': 'r=+0.88(OK)', 'drug_severe_flag_count': 'r=+0.88(OK)', 'missing_policy_inception_flag': 'const', 'waiting_period_slack_days': 'r=-0.88(OK)'}` |
| xgboost | 0.7457 | 0.7391 | -0.0065 | +0.0108 | `{'amount_to_sum_insured_ratio': 'r=+0.97(OK)', 'room_rent_to_cap_ratio': 'r=+0.90(OK)', 'drug_severe_flag_count': 'r=+0.87(OK)', 'missing_policy_inception_flag': 'r=+0.76(OK)', 'waiting_period_slack_days': 'r=-0.87(OK)'}` |
| hist_gradient_boosting | 0.7140 | 0.7011 | -0.0130 | +0.0108 | `{'note': 'TreeExplainer not used for HistGBM'}` |

- **EBM (`ExplainableBoostingClassifier`):** `NOT_INSTALLED` — `interpret` package not installed (`pip install interpret` to benchmark EBM glass-box GAM + `predict_with_uncertainty(X)` as an optional AMBER escalation signal).

## 4. Rolling Drift (`TimeSeriesSplit`), Calibration & Thresholds

### Rolling Time-Series Drift (Top 2 Models)

| Model | Split | n_train | n_val | PR-AUC | ROC-AUC | LogLoss | Brier |
| --- | --- | ---: | ---: | ---: | ---: | ---: | ---: |
| catboost | T1 | 400 | 400 | 0.6722 | 0.8984 | 0.3891 | 0.1197 |
| catboost | T2 | 800 | 400 | 0.7536 | 0.9244 | 0.3652 | 0.1143 |
| catboost | T3 | 1200 | 400 | 0.7831 | 0.9458 | 0.3311 | 0.1015 |
| catboost | T4 | 1600 | 400 | 0.7678 | 0.9450 | 0.3253 | 0.0967 |
| xgboost | T1 | 400 | 400 | 0.6756 | 0.8953 | 0.3257 | 0.1033 |
| xgboost | T2 | 800 | 400 | 0.7162 | 0.9246 | 0.3153 | 0.0995 |
| xgboost | T3 | 1200 | 400 | 0.7286 | 0.9392 | 0.3055 | 0.0926 |
| xgboost | T4 | 1600 | 400 | 0.7713 | 0.9426 | 0.2622 | 0.0784 |

### Calibration Comparison (Untouched Test Half)

| Model | Method | Test PR-AUC | Test ROC-AUC | Test LogLoss | Test Brier | Test ECE | Notes |
| --- | --- | ---: | ---: | ---: | ---: | ---: | --- |
| catboost | sigmoid | 0.8005 | 0.9257 | 0.2702 | 0.0851 | 0.0413 | — |
| catboost | temperature | 0.8005 | 0.9257 | 0.3402 | 0.1127 | 0.1110 | — |
| catboost | isotonic | 0.7572 | 0.9194 | 0.2803 | 0.0892 | 0.0586 | WARN: n_cal=250 < 1000 |
| xgboost | sigmoid | 0.7521 | 0.9174 | 0.2890 | 0.0905 | 0.0626 | — |
| xgboost | temperature | 0.7521 | 0.9174 | 0.3294 | 0.1065 | 0.0767 | — |
| xgboost | isotonic | 0.7119 | 0.9084 | 0.3867 | 0.0955 | 0.0666 | WARN: n_cal=250 < 1000 |
| 50/50 Blend (catboost+xgboost) | sigmoid | 0.7949 | 0.9242 | 0.2724 | 0.0861 | 0.0513 | Untouched test |

### `(GREEN_MAX_RISK, RED_MIN_RISK)` Sweep on `catboost` (`FN_cost=5.0, FP_cost=1.0`)

| GREEN | RED | Green % | Amber % | Red % | FN (Green) | FP (Red) | Total Cost |
| ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| 0.05 | 0.75 | 54.0% | 37.6% | 8.4% | 2 | 1 | 11.0 |
| 0.05 | 0.65 | 54.0% | 34.8% | 11.2% | 2 | 3 | 13.0 |
| 0.05 | 0.55 | 54.0% | 30.8% | 15.2% | 2 | 10 | 20.0 |
| 0.05 | 0.45 | 54.0% | 25.2% | 20.8% | 2 | 17 | 27.0 |
| 0.10 | 0.75 | 62.4% | 29.2% | 8.4% | 6 | 1 | 31.0 |
| 0.10 | 0.65 | 62.4% | 26.4% | 11.2% | 6 | 3 | 33.0 |
| 0.15 | 0.75 | 67.6% | 24.0% | 8.4% | 7 | 1 | 36.0 |
| 0.15 | 0.65 | 67.6% | 21.2% | 11.2% | 7 | 3 | 38.0 |

## 5. Promotion Verdict (No Changes Applied)

- **Winner / Candidate:** `catboost` leads multi-seed OOF PR-AUC; gap vs LightGBM is `+0.0419` (`exceeds_2std=True`). Compare `catboost` (`sigmoid` calibrated) against the 50/50 `catboost+xgboost` blend (Test PR-AUC `0.7949`, ECE `0.0513`).
- **Calibration:** Prefer `sigmoid` (or `temperature` where lower ECE) — do **not** promote `isotonic` on `n_cal=250 < 1000`.
- **Recommended SLA Thresholds:** `GREEN_MAX_RISK=0.05`, `RED_MIN_RISK=0.75` (`Green 54.0%`, `Amber 37.6%`, `Red 8.4%`, cost `11.0`).
- **Caveat:** Results are strictly on **`SYNTHETIC_DEMO_DATA`** (linear latent score + logistic noise). Do **not** promote any model for clinical/production use until re-validated on de-identified real claims in shadow mode.
