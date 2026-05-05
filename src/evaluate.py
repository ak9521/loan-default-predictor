"""
Model Evaluation Module
Computes classification metrics, plots ROC/PR curves, and feature importance.
"""

import numpy as np
import pandas as pd
import logging
from typing import Dict, List, Tuple
from sklearn.metrics import (
    roc_auc_score, precision_score, recall_score, f1_score,
    confusion_matrix, classification_report, average_precision_score
)

logger = logging.getLogger(__name__)


def evaluate_model(model, X_test: pd.DataFrame, y_test: pd.Series, threshold: float = 0.5) -> Dict:
    """
    Full model evaluation with standard credit risk metrics.
    
    In credit risk, Recall (catching real defaults) is more important
    than Precision — missing a default is more costly than a false alarm.
    """
    y_proba = model.predict_proba(X_test)[:, 1]
    y_pred = (y_proba >= threshold).astype(int)

    metrics = {
        "auc_roc": round(roc_auc_score(y_test, y_proba), 4),
        "avg_precision": round(average_precision_score(y_test, y_proba), 4),
        "precision": round(precision_score(y_test, y_pred, zero_division=0), 4),
        "recall": round(recall_score(y_test, y_pred, zero_division=0), 4),
        "f1_score": round(f1_score(y_test, y_pred, zero_division=0), 4),
        "threshold": threshold,
        "test_samples": len(y_test),
        "positive_rate": round(y_test.mean(), 4),
    }

    cm = confusion_matrix(y_test, y_pred)
    metrics["true_negatives"] = int(cm[0, 0])
    metrics["false_positives"] = int(cm[0, 1])
    metrics["false_negatives"] = int(cm[1, 0])
    metrics["true_positives"] = int(cm[1, 1])

    # Print formatted report
    logger.info("\n" + "="*50)
    logger.info("  MODEL EVALUATION RESULTS")
    logger.info("="*50)
    logger.info(f"  AUC-ROC        : {metrics['auc_roc']:.4f}")
    logger.info(f"  Avg Precision  : {metrics['avg_precision']:.4f}")
    logger.info(f"  Precision      : {metrics['precision']:.4f}")
    logger.info(f"  Recall         : {metrics['recall']:.4f}  ← key metric for credit risk")
    logger.info(f"  F1 Score       : {metrics['f1_score']:.4f}")
    logger.info(f"  Threshold      : {threshold}")
    logger.info(f"\n  Confusion Matrix:")
    logger.info(f"  TP:{metrics['true_positives']:>6}  FP:{metrics['false_positives']:>6}")
    logger.info(f"  FN:{metrics['false_negatives']:>6}  TN:{metrics['true_negatives']:>6}")
    logger.info("="*50)
    return metrics


def get_feature_importance(model, feature_names: List[str], top_n: int = 15) -> pd.DataFrame:
    """
    Extract and rank feature importances.
    Works for tree-based models (GBM, RF) and logistic regression.
    """
    importances = None

    # Tree-based models
    if hasattr(model, "feature_importances_"):
        importances = model.feature_importances_
    # Pipeline with logistic regression
    elif hasattr(model, "named_steps"):
        clf = model.named_steps.get("clf")
        if hasattr(clf, "coef_"):
            importances = np.abs(clf.coef_[0])
    elif hasattr(model, "coef_"):
        importances = np.abs(model.coef_[0])

    if importances is None:
        logger.warning("Model does not support feature importance extraction")
        return pd.DataFrame()

    fi_df = pd.DataFrame({
        "feature": feature_names,
        "importance": importances
    }).sort_values("importance", ascending=False).head(top_n).reset_index(drop=True)

    fi_df["importance_pct"] = (fi_df["importance"] / fi_df["importance"].sum() * 100).round(2)
    fi_df["rank"] = range(1, len(fi_df) + 1)

    logger.info(f"\n  Top {top_n} Feature Importances:")
    for _, row in fi_df.iterrows():
        bar = "█" * int(row["importance_pct"] / 2)
        logger.info(f"  {row['rank']:>2}. {row['feature']:<30} {bar} {row['importance_pct']:.1f}%")

    return fi_df


def threshold_analysis(model, X_test: pd.DataFrame, y_test: pd.Series) -> pd.DataFrame:
    """
    Evaluate model across different decision thresholds.
    Helps find the optimal threshold for business needs.
    """
    y_proba = model.predict_proba(X_test)[:, 1]
    results = []
    for threshold in np.arange(0.1, 0.9, 0.05):
        y_pred = (y_proba >= threshold).astype(int)
        results.append({
            "threshold": round(threshold, 2),
            "precision": round(precision_score(y_test, y_pred, zero_division=0), 3),
            "recall": round(recall_score(y_test, y_pred, zero_division=0), 3),
            "f1": round(f1_score(y_test, y_pred, zero_division=0), 3),
            "flagged_rate": round(y_pred.mean(), 3),
        })
    return pd.DataFrame(results)
