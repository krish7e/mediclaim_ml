# Quick Win #5 — Baseline & Error-Slice Report

- **Data source:** `SYNTHETIC_DEMO_DATA (n=2500, seed=42)`
- **Splits:** `dev=2000` (5-fold `StratifiedGroupKFold`) | `calib=250` | `test=250` (untouched chronological holdout)
- **LightGBM median best iteration:** `154`
- **Selected LogisticRegression C:** `0.1`
- **Calibration:** `CalibratedClassifierCV(FrozenEstimator(model), method='sigmoid')`

## 1. LogisticRegression `C` Sweep (OOF on `dev_df`)

| C | OOF PR-AUC | OOF ROC-AUC | OOF LogLoss | OOF Brier | OOF ECE (10-bin) |
| --- | ---: | ---: | ---: | ---: | ---: |
| 0.1 | 0.8274 | 0.9469 | 0.2893 | 0.0911 | 0.1151 |
| 1.0 | 0.8204 | 0.9439 | 0.2917 | 0.0913 | 0.0986 |
| 10.0 | 0.8157 | 0.9421 | 0.2997 | 0.0929 | 0.0951 |

## 2. Overall Model Comparison (OOF CV vs Calibrated Test Holdout)

| Model | Split | PR-AUC | ROC-AUC | LogLoss | Brier | ECE (10-bin) |
| --- | --- | ---: | ---: | ---: | ---: | ---: |
| LogisticRegression (C=0.1) | OOF CV | 0.8274 | 0.9469 | 0.2893 | 0.0911 | 0.1151 |
| LightGBM (n=154) | OOF CV | 0.7149 | 0.9232 | 0.2711 | 0.0844 | 0.0450 |
| LogisticRegression (C=0.1) | Calibrated Test | 0.8055 | 0.9275 | 0.2574 | 0.0818 | 0.0365 |
| LightGBM (n=154) | Calibrated Test | 0.7511 | 0.9156 | 0.2942 | 0.0939 | 0.0709 |

## 3. Error Slicing on Untouched Chronological Test Set

| Slice Group | Value | n | Pos Rate | LGBM PR-AUC | LR PR-AUC | LGBM Brier | LR Brier | LGBM ECE | LR ECE | LGBM FN@0.15/0.65 | LR FN@0.15/0.65 | Flags |
| --- | --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | --- |
| payer_id | PAY-001 | 25 | 0.160 | 0.9500 | 0.9500 | 0.0389 | 0.0350 | 0.0811 | 0.0734 | 0/0 | 0/1 | LR>1.5x, LR>=LGBM |
| payer_id | PAY-002 | 42 | 0.262 | 0.7848 | 0.7817 | 0.1353 | 0.1193 | 0.1512 | 0.1158 | 3/6 | 2/6 | LGBM>1.5x, LR>1.5x, LR>=LGBM |
| payer_id | PAY-003 | 24 | 0.167 | 0.9167 | 0.8875 | 0.0729 | 0.0669 | 0.1453 | 0.1286 | 0/1 | 0/1 | LGBM>1.5x, LR>1.5x, LR>=LGBM |
| payer_id | PAY-004 | 41 | 0.220 | 0.7022 | 0.8125 | 0.1287 | 0.0948 | 0.1813 | 0.1516 | 3/5 | 0/5 | LGBM>1.5x, LR>1.5x, LR>=LGBM |
| payer_id | PAY-005 | 37 | 0.270 | 0.6554 | 0.8201 | 0.1501 | 0.1091 | 0.1156 | 0.1215 | 2/5 | 1/6 | LGBM>1.5x, LR>1.5x, LR>=LGBM |
| payer_id | PAY-006 | 22 | 0.091 | 1.0000 | 1.0000 | 0.0155 | 0.0058 | 0.0610 | 0.0428 | 0/1 | 0/0 | LR>=LGBM |
| payer_id | PAY-007 | 34 | 0.088 | 1.0000 | 0.6667 | 0.0366 | 0.0541 | 0.1059 | 0.1039 | 0/2 | 0/2 | LR>1.5x |
| payer_id | PAY-008 | 25 | 0.280 | 0.8839 | 0.9238 | 0.1068 | 0.1233 | 0.1337 | 0.1195 | 2/4 | 2/5 | LGBM>1.5x, LR>1.5x, LR>=LGBM |
| hospital_tier | TIER_1 | 91 | 0.209 | 0.7922 | 0.8042 | 0.1008 | 0.0907 | 0.1021 | 0.0969 | 4/9 | 2/8 | LR>1.5x, LR>=LGBM |
| hospital_tier | TIER_2 | 100 | 0.150 | 0.6387 | 0.6964 | 0.1006 | 0.0832 | 0.0921 | 0.0755 | 4/9 | 3/9 | LR>1.5x, LR>=LGBM |
| hospital_tier | TIER_3 | 59 | 0.271 | 0.8720 | 0.9542 | 0.0722 | 0.0658 | 0.0926 | 0.1120 | 2/6 | 0/9 | LR>1.5x, LR>=LGBM |
| ocr_chars_per_page_quartile | Q1 | 63 | 0.508 | 0.8484 | 0.9137 | 0.1705 | 0.1380 | 0.1594 | 0.0975 | 4/13 | 1/15 | LGBM>1.5x, LR>1.5x, LR>=LGBM |
| ocr_chars_per_page_quartile | Q2 | 62 | 0.210 | 0.6733 | 0.6823 | 0.1186 | 0.1179 | 0.0994 | 0.0770 | 2/7 | 3/7 | LR>1.5x, LR>=LGBM |
| ocr_chars_per_page_quartile | Q3 | 62 | 0.081 | 0.4104 | 0.5044 | 0.0745 | 0.0622 | 0.0873 | 0.1021 | 4/4 | 1/4 | LR>1.5x, LR>=LGBM |
| ocr_chars_per_page_quartile | Q4 | 63 | 0.000 | N/A | N/A | 0.0123 | 0.0096 | 0.0256 | 0.0235 | 0/0 | 0/0 | LR>=LGBM |
| missing_policy_inception_flag | 0 | 244 | 0.201 | 0.7567 | 0.8176 | 0.0933 | 0.0792 | 0.0674 | 0.0360 | 10/23 | 5/25 | LR>=LGBM |
| missing_policy_inception_flag | 1 | 6 | 0.167 | 1.0000 | 0.2500 | 0.1190 | 0.1909 | 0.3072 | 0.2171 | 0/1 | 0/1 | — |

## 4. Flagged Slices Summary (16 flagged)

- Threshold rule (`n >= 20`): `LGBM>1.5x` / `LR>1.5x` if slice Brier or ECE exceeds `1.5x` overall test metric; `LR>=LGBM` if LogisticRegression matches or beats LightGBM on Brier or PR-AUC.

- **payer_id = PAY-001** (`n=25`): `LR>1.5x, LR>=LGBM`
- **payer_id = PAY-002** (`n=42`): `LGBM>1.5x, LR>1.5x, LR>=LGBM`
- **payer_id = PAY-003** (`n=24`): `LGBM>1.5x, LR>1.5x, LR>=LGBM`
- **payer_id = PAY-004** (`n=41`): `LGBM>1.5x, LR>1.5x, LR>=LGBM`
- **payer_id = PAY-005** (`n=37`): `LGBM>1.5x, LR>1.5x, LR>=LGBM`
- **payer_id = PAY-006** (`n=22`): `LR>=LGBM`
- **payer_id = PAY-007** (`n=34`): `LR>1.5x`
- **payer_id = PAY-008** (`n=25`): `LGBM>1.5x, LR>1.5x, LR>=LGBM`
- **hospital_tier = TIER_1** (`n=91`): `LR>1.5x, LR>=LGBM`
- **hospital_tier = TIER_2** (`n=100`): `LR>1.5x, LR>=LGBM`
- **hospital_tier = TIER_3** (`n=59`): `LR>1.5x, LR>=LGBM`
- **ocr_chars_per_page_quartile = Q1** (`n=63`): `LGBM>1.5x, LR>1.5x, LR>=LGBM`
- **ocr_chars_per_page_quartile = Q2** (`n=62`): `LR>1.5x, LR>=LGBM`
- **ocr_chars_per_page_quartile = Q3** (`n=62`): `LR>1.5x, LR>=LGBM`
- **ocr_chars_per_page_quartile = Q4** (`n=63`): `LR>=LGBM`
- **missing_policy_inception_flag = 0** (`n=244`): `LR>=LGBM`
