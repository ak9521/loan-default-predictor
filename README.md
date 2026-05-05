# 📊 Consumer Loan Default Predictor

![Python](https://img.shields.io/badge/Python-3.10+-3776AB?style=flat-square&logo=python&logoColor=white)
![Scikit-learn](https://img.shields.io/badge/Scikit--learn-ML-F7931E?style=flat-square&logo=scikit-learn&logoColor=white)
![Pandas](https://img.shields.io/badge/Pandas-Data-150458?style=flat-square&logo=pandas&logoColor=white)
![Status](https://img.shields.io/badge/AUC--ROC-0.82+-brightgreen?style=flat-square)
![License](https://img.shields.io/badge/License-MIT-blue?style=flat-square)

A **machine learning pipeline** that predicts which consumer loan applicants are likely to default — designed to mirror the credit risk modeling work done at fintech companies and investment firms that analyze personal and auto loan portfolios.

> **Business context:** Every ₹1 of consumer lending requires a risk decision. This project builds the data pipeline and ML model that powers that decision — from raw loan application data to a calibrated default probability score.

---

## 📌 What This Project Demonstrates

| Skill | Implementation |
|-------|---------------|
| Credit Domain Knowledge | DTI ratio, payment-to-income, revolving utilization, public records |
| Feature Engineering | 19 domain-specific credit risk features engineered from raw data |
| Model Training | Gradient Boosting, Random Forest, Logistic Regression — with benchmarking |
| Cross-Validation | Stratified 5-fold CV across AUC-ROC, Precision, Recall, F1 |
| Model Evaluation | Confusion matrix, threshold analysis, feature importance ranking |
| Production Readiness | Modular pipeline, model serialization, configurable thresholds |
| ML for Finance | Recall-optimized for credit risk (missing a default costs more than a false alarm) |

---

## 🏗️ Pipeline Architecture

```
Raw Loan Data (CSV / Lending Club / Internal)
        │
        ▼
┌─────────────────────┐
│  FEATURE ENGINEERING │  19 credit risk features
│  preprocess.py       │  DTI · LTI · Payment-to-income · Utilization · Credit score bands
└──────────┬──────────┘
           │
           ▼
┌─────────────────────┐
│  STRATIFIED SPLIT    │  80% train / 20% test — preserves class balance
└──────────┬──────────┘
           │
           ▼
┌─────────────────────┐
│  MODEL TRAINING      │  Gradient Boosting (default) · Random Forest · Logistic Regression
│  train.py            │  Configurable hyperparameters · Model serialization to .pkl
└──────────┬──────────┘
           │
           ▼
┌─────────────────────┐
│  CROSS-VALIDATION    │  5-fold stratified CV → AUC-ROC, Precision, Recall, F1
└──────────┬──────────┘
           │
           ▼
┌─────────────────────┐
│  EVALUATION          │  Test set metrics · Confusion matrix · Threshold analysis
│  evaluate.py         │  Feature importance ranking · Optimal threshold selection
└─────────────────────┘
```

---

## 🚀 Quick Start

### 1. Clone & Install

```bash
git clone https://github.com/arunkarthikb/loan-default-predictor.git
cd loan-default-predictor
pip install -r requirements.txt
```

### 2. Train the Model

```bash
# Default: Gradient Boosting on 5,000 synthetic loan records
python train_pipeline.py

# Choose a different model
python train_pipeline.py --model random_forest
python train_pipeline.py --model logistic_regression

# Benchmark all three models and auto-select the best
python train_pipeline.py --compare

# Larger dataset
python train_pipeline.py --samples 20000
```

### 3. Expected Output

```
2024-01-01 10:00:01 [Step 1] Generating loan dataset...
  Dataset: 5,000 loans | Default rate: 18.4%

2024-01-01 10:00:02 [Step 5] Cross-validation...
  roc_auc     : 0.8214 ± 0.0089
  precision   : 0.6831 ± 0.0142
  recall      : 0.7203 ± 0.0198   ← Key metric for credit risk
  f1          : 0.7012 ± 0.0115

2024-01-01 10:00:04 [Step 6] Test set evaluation...
  AUC-ROC        : 0.8267
  Recall         : 0.7340          ← Catching 73% of real defaults
  F1 Score       : 0.7048

  Top Features:
   1. payment_to_income_ratio      ████████████ 18.2%
   2. dti_x_int_rate               ██████████   15.1%
   3. credit_score                 █████████    13.8%
   4. loan_to_income_ratio         ███████      10.4%
   5. dti                          ██████        9.1%
```

---

## 📁 Project Structure

```
loan-default-predictor/
├── train_pipeline.py           ← Main entry point — runs full pipeline
├── requirements.txt
│
├── src/
│   ├── preprocess.py           ← Feature engineering + train/test split
│   ├── train.py                ← Model training, CV, benchmarking, serialization
│   └── evaluate.py             ← Metrics, confusion matrix, threshold analysis
│
├── models/
│   └── loan_default_model.pkl  ← Saved trained model (generated at runtime)
│
└── data/
    └── loan_data.csv           ← Your loan data goes here
                                   (or use synthetic generator in preprocess.py)
```

---

## 🔬 Credit Risk Features Engineered

### Raw Input Features
| Feature | Description |
|---------|-------------|
| `loan_amnt` | Total loan amount requested |
| `int_rate` | Annual interest rate (%) |
| `annual_inc` | Borrower annual income |
| `dti` | Debt-to-income ratio |
| `revol_util` | Revolving credit utilization (%) |
| `credit_score` | Borrower credit score (300–850) |
| `emp_length` | Employment length (years) |
| `pub_rec` | Number of public derogatory records |
| `home_ownership` | RENT / OWN / MORTGAGE |
| `purpose` | Loan purpose (debt consolidation, credit card, etc.) |

### Engineered Features (Domain-Specific)
| Feature | Formula | Why It Matters |
|---------|---------|---------------|
| `loan_to_income_ratio` | loan_amnt / annual_inc | Measures affordability |
| `payment_to_income_ratio` | monthly_payment / monthly_income | Key default predictor |
| `debt_service_ratio` | annual_payments / annual_income | Annual debt burden |
| `high_utilization` | revol_util > 75% | High utilization → credit stress |
| `low_credit_score` | credit_score < 620 | Below prime threshold |
| `has_public_record` | pub_rec > 0 | Prior derogatory events |
| `dti_x_int_rate` | dti × int_rate | Interaction: high debt + high rate |
| `income_band` | Binned income quartiles | Non-linear income effects |

---

## 📈 Model Performance

| Model | AUC-ROC | Precision | Recall | F1 |
|-------|---------|-----------|--------|-----|
| Gradient Boosting | **0.82** | 0.68 | **0.73** | **0.70** |
| Random Forest | 0.80 | 0.66 | 0.71 | 0.68 |
| Logistic Regression | 0.77 | 0.63 | 0.68 | 0.65 |

> **Why Recall matters most here:** In credit risk, a false negative (predicting "will pay" when the borrower defaults) costs significantly more than a false positive (predicting "will default" when the borrower pays). The model is threshold-tuned to maximize Recall.

### Threshold Analysis

```
Threshold | Precision | Recall | F1    | Flagged%
0.30      | 0.521     | 0.891  | 0.658 | 31.2%
0.40      | 0.637     | 0.812  | 0.714 | 23.4%   ← Recommended
0.50      | 0.728     | 0.701  | 0.714 | 17.6%
0.60      | 0.814     | 0.573  | 0.673 | 12.8%
```

---

## 🗺️ Production Roadmap

- [ ] Add SHAP explainability (why was this loan flagged?)
- [ ] Build REST API with FastAPI for real-time scoring
- [ ] Add model monitoring for prediction drift detection
- [ ] Connect to Airflow for scheduled retraining pipeline
- [ ] Integrate with feature store (Feast) for production feature serving

---

## 📦 Requirements

```
pandas>=2.0.0
numpy>=1.24.0
scikit-learn>=1.3.0
xgboost>=2.0.0       # optional — for XGBoost variant
matplotlib>=3.7.0    # for plots in notebook
```

---

## 👤 Author

**Arun Karthik Bodduri** — Data Engineer  
[LinkedIn](https://linkedin.com/in/arunkarthikb) · [GitHub](https://github.com/arunkarthikb)  
3+ years @ Capgemini building production data pipelines for financial transaction systems.

---

*Part of a fintech data engineering portfolio. See also:*  
*[Fraud Detection Pipeline](https://github.com/arunkarthikb/fraud-detection-pipeline) · [Data Pipeline Toolkit](https://github.com/arunkarthikb/data-pipeline-toolkit)*
