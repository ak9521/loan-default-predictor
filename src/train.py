"""
Model Training Module
Trains, cross-validates, and saves a gradient-boosted classifier
for consumer loan default prediction.
"""

import numpy as np
import pandas as pd
import pickle
import logging
from pathlib import Path
from sklearn.ensemble import GradientBoostingClassifier, RandomForestClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.model_selection import cross_val_score, StratifiedKFold
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler
from typing import Tuple, Dict

logger = logging.getLogger(__name__)

MODEL_PATH = "models/loan_default_model.pkl"


def train_model(
    X_train: pd.DataFrame,
    y_train: pd.Series,
    model_type: str = "gradient_boosting"
) -> object:
    """
    Train selected classifier on loan data.
    
    Args:
        X_train: Feature matrix
        y_train: Binary target (1=default, 0=paid)
        model_type: One of 'gradient_boosting', 'random_forest', 'logistic_regression'
    
    Returns:
        Fitted sklearn model
    """
    models = {
        "gradient_boosting": GradientBoostingClassifier(
            n_estimators=200,
            max_depth=4,
            learning_rate=0.05,
            subsample=0.8,
            min_samples_split=20,
            random_state=42
        ),
        "random_forest": RandomForestClassifier(
            n_estimators=200,
            max_depth=6,
            min_samples_split=20,
            class_weight="balanced",
            random_state=42,
            n_jobs=-1
        ),
        "logistic_regression": Pipeline([
            ("scaler", StandardScaler()),
            ("clf", LogisticRegression(
                max_iter=1000,
                class_weight="balanced",
                C=0.1,
                random_state=42
            ))
        ])
    }

    if model_type not in models:
        raise ValueError(f"Unknown model type: {model_type}. Choose from {list(models.keys())}")

    model = models[model_type]
    logger.info(f"Training {model_type} on {len(X_train):,} samples...")
    model.fit(X_train, y_train)
    logger.info("✓ Training complete")
    return model


def cross_validate_model(model, X_train: pd.DataFrame, y_train: pd.Series, cv: int = 5) -> Dict:
    """
    Stratified K-Fold cross-validation across multiple metrics.
    Gives a realistic estimate of production performance.
    """
    logger.info(f"Running {cv}-fold cross-validation...")
    skf = StratifiedKFold(n_splits=cv, shuffle=True, random_state=42)

    metrics = {}
    for metric in ["roc_auc", "precision", "recall", "f1"]:
        scores = cross_val_score(model, X_train, y_train, cv=skf, scoring=metric, n_jobs=-1)
        metrics[metric] = {
            "mean": round(scores.mean(), 4),
            "std": round(scores.std(), 4),
            "scores": scores.round(4).tolist()
        }
        logger.info(f"  {metric:<12}: {scores.mean():.4f} ± {scores.std():.4f}")

    return metrics


def compare_models(X_train, y_train) -> str:
    """
    Quick benchmark across all model types.
    Returns the best model type by AUC-ROC.
    """
    logger.info("Benchmarking model candidates...")
    results = {}
    for model_type in ["gradient_boosting", "random_forest", "logistic_regression"]:
        model = train_model(X_train, y_train, model_type)
        skf = StratifiedKFold(n_splits=3, shuffle=True, random_state=42)
        auc = cross_val_score(model, X_train, y_train, cv=skf, scoring="roc_auc").mean()
        results[model_type] = round(auc, 4)
        logger.info(f"  {model_type:<25} AUC-ROC: {auc:.4f}")

    best = max(results, key=results.get)
    logger.info(f"✓ Best model: {best} (AUC: {results[best]:.4f})")
    return best


def save_model(model, path: str = MODEL_PATH) -> None:
    """Serialize and save trained model."""
    Path(path).parent.mkdir(parents=True, exist_ok=True)
    with open(path, "wb") as f:
        pickle.dump(model, f)
    logger.info(f"✓ Model saved to {path}")


def load_model(path: str = MODEL_PATH):
    """Load serialized model from disk."""
    if not Path(path).exists():
        raise FileNotFoundError(f"Model not found at {path}. Run train.py first.")
    with open(path, "rb") as f:
        model = pickle.load(f)
    logger.info(f"✓ Model loaded from {path}")
    return model
