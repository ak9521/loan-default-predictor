"""
Data Preprocessing & Feature Engineering
Prepares raw loan data for ML model training.
Dataset: Lending Club public loan data (or synthetic equivalent)
"""

import pandas as pd
import numpy as np
import logging
from sklearn.preprocessing import LabelEncoder, StandardScaler
from sklearn.model_selection import train_test_split
from typing import Tuple, List

logger = logging.getLogger(__name__)


def generate_synthetic_loan_data(n: int = 5000, seed: int = 42) -> pd.DataFrame:
    """
    Generate synthetic loan data matching Lending Club schema.
    In production: replace with actual Lending Club CSV or internal loan data.
    """
    np.random.seed(seed)

    n_borrowers = n
    annual_income = np.random.lognormal(10.8, 0.7, n_borrowers).clip(20000, 500000)
    loan_amount = np.random.uniform(2000, 40000, n_borrowers).round(-2)
    dti = np.random.uniform(0, 40, n_borrowers).round(2)
    credit_score = np.random.normal(680, 80, n_borrowers).clip(300, 850).round(0)
    emp_length = np.random.randint(0, 11, n_borrowers)
    home_ownership = np.random.choice(["RENT", "OWN", "MORTGAGE"], n_borrowers, p=[0.45, 0.15, 0.40])
    purpose = np.random.choice(
        ["debt_consolidation", "credit_card", "home_improvement", "other", "major_purchase"],
        n_borrowers, p=[0.45, 0.25, 0.10, 0.12, 0.08]
    )
    int_rate = (22 - (credit_score - 300) / 50 + np.random.normal(0, 1, n_borrowers)).clip(5, 30).round(2)
    installment = (loan_amount * (int_rate / 100 / 12) / (1 - (1 + int_rate / 100 / 12) ** -36)).round(2)
    revol_util = np.random.uniform(0, 100, n_borrowers).round(1)
    open_acc = np.random.randint(2, 25, n_borrowers)
    pub_rec = np.random.choice([0, 1, 2], n_borrowers, p=[0.85, 0.10, 0.05])

    # Fraud probability: higher DTI, lower credit score, high revolving utilization → more defaults
    default_prob = (
        0.05
        + 0.003 * dti
        + 0.001 * (750 - credit_score).clip(0)
        + 0.002 * (revol_util - 50).clip(0)
        + 0.05 * pub_rec
        + 0.02 * (loan_amount / annual_income)
    ).clip(0.02, 0.45)

    loan_status = np.array([
        "Charged Off" if np.random.random() < p else "Fully Paid"
        for p in default_prob
    ])

    df = pd.DataFrame({
        "loan_amnt": loan_amount,
        "int_rate": int_rate,
        "installment": installment,
        "annual_inc": annual_income,
        "dti": dti,
        "revol_util": revol_util,
        "open_acc": open_acc,
        "pub_rec": pub_rec,
        "emp_length": emp_length,
        "home_ownership": home_ownership,
        "purpose": purpose,
        "credit_score": credit_score,
        "loan_status": loan_status,
    })
    return df


def engineer_credit_features(df: pd.DataFrame) -> pd.DataFrame:
    """
    Create domain-specific credit risk features.
    These ratios are standard metrics used by credit analysts and rating agencies.
    """
    df = df.copy()

    # ── Core credit risk ratios ────────────────────────────────────
    df["loan_to_income_ratio"] = (df["loan_amnt"] / df["annual_inc"]).round(4)
    df["payment_to_income_ratio"] = (df["installment"] / (df["annual_inc"] / 12)).round(4)
    df["debt_service_ratio"] = (df["installment"] * 12 / df["annual_inc"]).round(4)

    # ── Credit utilization signals ─────────────────────────────────
    df["high_utilization"] = (df["revol_util"] > 75).astype(int)
    df["low_credit_score"] = (df["credit_score"] < 620).astype(int)

    # ── Public records risk ────────────────────────────────────────
    df["has_public_record"] = (df["pub_rec"] > 0).astype(int)

    # ── Interaction features ───────────────────────────────────────
    df["dti_x_int_rate"] = df["dti"] * df["int_rate"]
    df["income_band"] = pd.cut(
        df["annual_inc"],
        bins=[0, 40000, 75000, 120000, 999999],
        labels=["low", "medium", "high", "premium"]
    ).astype(str)

    logger.info(f"✓ Engineered {len(df.columns)} features")
    return df


def encode_categoricals(df: pd.DataFrame, fit: bool = True, encoders: dict = None) -> Tuple[pd.DataFrame, dict]:
    """Label-encode categorical columns."""
    categorical_cols = ["home_ownership", "purpose", "income_band"]
    encoders = encoders or {}

    for col in categorical_cols:
        if col not in df.columns:
            continue
        le = encoders.get(col, LabelEncoder())
        if fit:
            df[col] = le.fit_transform(df[col].astype(str))
            encoders[col] = le
        else:
            df[col] = le.transform(df[col].astype(str))

    return df, encoders


def prepare_features(df: pd.DataFrame) -> Tuple[pd.DataFrame, pd.Series, List[str]]:
    """Full feature preparation pipeline."""
    df = engineer_credit_features(df)
    df, _ = encode_categoricals(df)

    # Target: 1 = default, 0 = paid
    target = (df["loan_status"] == "Charged Off").astype(int)

    feature_cols = [
        "loan_amnt", "int_rate", "installment", "annual_inc", "dti",
        "revol_util", "open_acc", "pub_rec", "emp_length", "credit_score",
        "home_ownership", "purpose",
        "loan_to_income_ratio", "payment_to_income_ratio", "debt_service_ratio",
        "high_utilization", "low_credit_score", "has_public_record", "dti_x_int_rate",
    ]
    feature_cols = [c for c in feature_cols if c in df.columns]

    X = df[feature_cols]
    y = target

    default_rate = y.mean()
    logger.info(f"✓ Dataset: {len(X):,} loans | Default rate: {default_rate:.1%}")
    return X, y, feature_cols


def split_data(X: pd.DataFrame, y: pd.Series, test_size: float = 0.2):
    """Stratified train/test split to preserve class balance."""
    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=test_size, random_state=42, stratify=y
    )
    logger.info(f"✓ Split: {len(X_train):,} train | {len(X_test):,} test")
    return X_train, X_test, y_train, y_test
