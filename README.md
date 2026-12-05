# IntelliRisk AI — Intelligent Credit Risk & Fraud Detection Platform

**IntelliRisk AI** is an end-to-end, 100% locally executable fintech machine learning and Explainable AI (XAI) platform built with **Python, Scikit-learn, LightGBM, XGBoost, SHAP, Plotly, and Streamlit**.

It addresses two core financial risk problems through two completely independent machine learning pipelines unified inside one interactive light-theme Streamlit application—loading serialized **Joblib** models directly in Python with zero external APIs, zero cloud services, and zero backend servers:

1. **Credit Default Prediction** — Estimates the probability that a credit card customer will default on next month's payment.
2. **Credit Card Fraud Detection** — Screens card transactions for potential fraud under severe `577.9 : 1` class imbalance.

---

## Key Features

- **Executive Overview:** Real dataset statistics (`30,000` credit accounts; `284,807` transactions), live screening counts on the untouched 20% test splits (`6,000` credit accounts; `56,962` transactions), model KPIs, and risk distributions.
- **Credit Default Risk Assessment:** Interactive 23-feature customer risk form with domain validation, real test-record loader, `Low / Medium / High` risk classification anchored to the out-of-fold (OOF) decision threshold (`0.2846`), and local **SHAP** explanations.
- **Credit Card Fraud Detection:** Batch CSV transaction screening (`Time`, `V1`–`V28`, `Amount`), automatic exclusion of `Class` if present, probability histograms, top 25 highest-risk alerts, downloadable predictions CSV, and optional single-transaction SHAP inspection.
- **Model Performance Analytics:** Dynamic 5-algorithm comparison (**Logistic Regression, Decision Tree, Random Forest, XGBoost, LightGBM**) loaded directly from saved evaluation CSVs, interactive ROC and Precision-Recall curves, confusion matrices, threshold sensitivity sweeps, and class-weighting vs. SMOTE experiments.
- **Explainable AI (SHAP):** Cached `shap.TreeExplainer` global feature importance, interactive Plotly beeswarm summary plots, and local per-prediction driver breakdowns.

---

## System Architecture

```text
Raw Datasets (Untracked, Unmodified)
  ├── default+of+credit+card+clients/default of credit card clients.xls
  └── archive/creditcard.csv
         │
         ▼  src/data/data_loader.py (Schema & Quality Validation)
         │
    ┌────┴───────────────────────────────────┐
    ▼                                        ▼
Pipeline A: Credit Default            Pipeline B: Fraud Detection
src/preprocessing/                    src/preprocessing/
  credit_preprocessing.py               fraud_preprocessing.py
    │ (Stratified Split + Row Ratios      │ (Stratified Split + RobustScaler;
    │  + OneHot + StandardScaler)         │  Training-Fold-Only SMOTE vs Weights)
    ▼                                     ▼
src/models/train_credit_default.py    src/models/train_fraud_detection.py
    │                                     │
    ▼                                     ▼
models/credit_default/*.joblib        models/fraud_detection/*.joblib
reports/model_evaluation/results/     reports/model_evaluation/results/
    └────────────────┬────────────────────┘
                     ▼
   src/explainability/shap_explainer.py (Local TreeExplainer)
                     ▼
   app.py + dashboard/ (5-Page Light-Theme Streamlit Platform)
```

---

## Technology Stack

- **Data Processing:** Python 3.12, Pandas, NumPy, `xlrd`
- **Machine Learning:** Scikit-learn, LightGBM, XGBoost, imbalanced-learn (SMOTE)
- **Explainable AI:** SHAP (`TreeExplainer`)
- **Frontend & Visualization:** Streamlit, Plotly, Matplotlib, Seaborn
- **Serialization & Testing:** Joblib, `unittest`, `streamlit.testing.v1.AppTest`

---

## Dataset Descriptions & Sources

Raw dataset files are kept out of Git tracking via `.gitignore`:

1. **UCI Default of Credit Card Clients Dataset**
   - **Location:** `default+of+credit+card+clients/default of credit card clients.xls`
   - **Dimensions:** `30,000` rows × `25` columns (`ID`, 23 features, `default payment next month`)
   - **Target Distribution:** `23,364` Non-Default (`77.88%`), `6,636` Default (`22.12%`)
2. **Kaggle Credit Card Fraud Detection Dataset (ULB)**
   - **Location:** `archive/creditcard.csv`
   - **Dimensions:** `284,807` rows × `31` columns (`Time`, anonymized PCA `V1`–`V28`, `Amount`, `Class`)
   - **Target Distribution:** `284,315` Genuine (`99.827%`), `492` Fraudulent (`0.173%`)

---

## Model Performance Results (Untouched Test Sets)

All metrics below come directly from saved evaluation reports in `reports/model_evaluation/results/` evaluated on the untouched 20% stratified test splits.

### Credit Default Prediction (`6,000` Test Customers)

| Model | Accuracy | Precision | Recall | F1 | ROC-AUC | PR-AUC | Threshold |
|---|---|---|---|---|---|---|---|
| **LightGBM (Selected)** | **78.83%** | **51.96%** | **56.97%** | **54.35%** | **0.7826** | **0.5628** | 0.2846 |
| XGBoost | 79.30% | 53.11% | 54.71% | 53.90% | 0.7821 | 0.5644 | 0.2983 |
| Random Forest | 79.45% | 53.47% | 54.56% | 54.01% | 0.7787 | 0.5578 | 0.3178 |
| Decision Tree | 78.88% | 52.21% | 53.35% | 52.78% | 0.7679 | 0.5429 | 0.3083 |
| Logistic Regression | 77.60% | 49.42% | 54.71% | 51.93% | 0.7514 | 0.5024 | 0.6015 |

### Credit Card Fraud Detection (`56,962` Test Transactions)

| Model (Best Variant) | Accuracy | Precision | Recall | F1 | ROC-AUC | PR-AUC | Threshold |
|---|---|---|---|---|---|---|---|
| **LightGBM (`class_weighted`, Selected)** | **99.95%** | **89.01%** | **82.65%** | **85.71%** | **0.9767** | **0.8785** | 0.2911 |
| XGBoost (`class_weighted`) | 99.95% | 90.80% | 80.61% | 85.41% | 0.9811 | 0.8677 | 0.9500 |
| Random Forest (`smote_0.1`) | 99.94% | 85.11% | 81.63% | 83.33% | 0.9768 | 0.8674 | 0.8025 |
| Logistic Regression (`smote_0.1`) | 99.92% | 72.17% | 84.69% | 77.93% | 0.9679 | 0.7474 | 0.9500 |
| Decision Tree (`smote_0.1`) | 99.95% | 89.66% | 79.59% | 84.32% | 0.9425 | 0.7254 | 0.9500 |

> *Note:* Under `577.9 : 1` fraud class imbalance, predicting every transaction as genuine yields `99.83%` accuracy with `0%` recall. Model selection therefore prioritizes **PR-AUC**, **Recall**, **Precision**, **F1**, and **False Positive Rate**.

---

## Application Showcase

### Dashboard Screenshots

1. **Executive Overview** — Portfolio dataset metrics, live untouched test-split risk screening counts, and selected LightGBM performance KPIs:
   ![Executive Risk & Fraud Intelligence Overview](<screenshots/Executive Risk & Fraud Intelligence Overview.png>)

2. **Credit Default Risk Assessment** — Interactive 23-feature customer profile and repayment history evaluation form:
   ![Credit Default Risk Assessment](<screenshots/Credit Default Risk Assessment.png>)

3. **Credit Card Fraud Detection & Transaction Monitoring** — Batch CSV upload, anonymized PCA schema guidance, and test-split transaction screening:
   ![Credit Card Fraud Detection & Transaction Monitoring](<screenshots/Credit Card Fraud Detection & Transaction Monitoring.png>)

4. **Model Performance & Comparative Evaluation** — Five-algorithm test-set comparisons loaded from saved CSV reports:
   ![Model Performance & Comparative Evaluation](<screenshots/Model Performance & Comparative Evaluation.png>)

5. **Explainable AI (SHAP)** — Global feature importance and interactive SHAP beeswarm summary plots:
   ![Explainable AI (SHAP) — Global & Local Interpretability](<screenshots/Explainable AI (SHAP) — Global & Local Interpretability.png>)

### Explainable AI — Local Prediction

Individual credit default predictions are explained using `shap.TreeExplainer` in log-odds space (`Base Log-Odds + Sum(SHAP)`), surfacing the exact risk-increasing and risk-decreasing features for each customer record:

![Local Prediction Explanation — Credit Default (Test Sample #134, 86.74% Predicted Default Probability)](screenshots/06_credit_default_local_shap.png)
*Local SHAP explanation for untouched Credit Default test sample `#134` (actual label: `1`, predicted default probability: `86.74%` vs. threshold `28.46%`), highlighting `NUM_DELAYED_MONTHS` (`+0.804`), `PAY_0` (`+0.736`), and `MAX_REPAYMENT_DELAY` (`+0.624`) as the top risk-increasing drivers.*

Static evaluation plots generated during Phase 2 are also available under `reports/model_evaluation/plots/`.

---

## Folder Structure

```text
CreditCardFraudDetection/
├── .streamlit/config.toml              # Light theme configuration
├── app.py                              # Main Streamlit entry point
├── dashboard/
│   ├── __init__.py
│   ├── components.py                   # Light theme CSS, KPI cards, cached loaders
│   ├── overview.py                     # Page 1: Executive Overview
│   ├── credit_risk.py                  # Page 2: Credit Default Risk Assessment
│   ├── fraud_detection.py              # Page 3: Fraud CSV Monitoring
│   ├── model_performance.py            # Page 4: Model Comparison & Curves
│   └── explainability.py               # Page 5: Global & Local SHAP
├── notebooks/
│   ├── credit_default_eda.ipynb        # Executed Credit Default EDA
│   └── fraud_eda.ipynb                 # Executed Fraud Detection EDA
├── src/
│   ├── config.py                       # Centralized workspace paths & constants
│   ├── data/data_loader.py             # CSV/XLS loaders & quality validation
│   ├── preprocessing/
│   │   ├── credit_preprocessing.py     # Leakage-safe Credit Default prep
│   │   └── fraud_preprocessing.py      # Leakage-safe Fraud prep
│   ├── models/
│   │   ├── credit_default_models.py    # 5 Credit Default model specs
│   │   ├── fraud_detection_models.py   # 5 Fraud model specs (weighted & SMOTE)
│   │   ├── train_credit_default.py     # Credit training & Joblib serialization
│   │   └── train_fraud_detection.py    # Fraud training & Joblib serialization
│   ├── evaluation/
│   │   ├── metrics.py                  # Mandatory metrics & OOF threshold tuning
│   │   ├── model_comparison.py         # Selection logic & CSV/JSON export
│   │   └── visualization.py            # Matplotlib/Seaborn report plots
│   └── explainability/
│       └── shap_explainer.py           # Cached SHAP TreeExplainer utilities
├── models/
│   ├── credit_default/                 # Serialized Credit Default .joblib & metadata
│   └── fraud_detection/                # Serialized Fraud .joblib & metadata
├── reports/model_evaluation/
│   ├── results/                        # Saved comparison & threshold CSVs/JSONs
│   └── plots/                          # Saved evaluation PNG charts
├── screenshots/                        # Dashboard UI screenshots
├── tests/                              # Phase 1, 2, and 3 unittest suites
├── requirements.txt
└── .gitignore
```

---

## Installation & Local Execution (Windows PowerShell)

```powershell
# 1. Create and activate a virtual environment (recommended)
python -m venv .venv
.\.venv\Scripts\Activate.ps1

# 2. Install dependencies
pip install -r requirements.txt

# 3. Launch the interactive Streamlit dashboard
streamlit run app.py
```

### Verification & Retraining Commands

```powershell
# Validate raw datasets (requires raw files in archive/ and default+of+credit+card+clients/)
python -m src.data.data_loader

# Run complete Phase 1–3 automated test suite
python -m unittest discover -s tests -v

# Optional: retrain pipelines from scratch
python -m src.models.train_credit_default
python -m src.models.train_fraud_detection
```

---

## Project Limitations

- **Anonymized Fraud Features (`V1`–`V28`):** The Kaggle/ULB fraud dataset provides PCA-transformed components rather than raw merchant, card-present, or geographic attributes, limiting semantic business naming in fraud SHAP plots.
- **Historical Data Snapshots:** Models are trained on static historical datasets (2005 Taiwan credit records and 2013 European card transactions) and do not incorporate live streaming drift monitoring or automated retraining.
- **No Raw Datasets in Git:** Raw `.xls` and `.csv` datasets are excluded via `.gitignore`; pages that compute test-split summaries or run EDA notebooks require the original datasets locally.

---

## Future Improvements

- **Probability Calibration & Cost-Sensitive Thresholding:** Add Platt scaling / isotonic calibration and domain-specific expected financial loss curves for credit and fraud cutoffs.
- **Data & Concept Drift Monitoring:** Track Population Stability Index (PSI) and feature distribution shifts over incoming batch uploads.
- **Automated CI & Container Packaging:** Add GitHub Actions test workflows (for schema/model/dashboard unit tests) and a lightweight Dockerfile for reproducible local deployment.
