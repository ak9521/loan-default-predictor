"""
Main Training Script — Loan Default Predictor
Runs full pipeline: data generation → preprocessing → training → evaluation

Usage:
    python train_pipeline.py                    # Run with defaults
    python train_pipeline.py --model rf         # Use random forest
    python train_pipeline.py --compare          # Benchmark all models
    python train_pipeline.py --samples 10000    # Larger dataset
"""

import argparse
import logging
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).parent))

from src.preprocess import generate_synthetic_loan_data, prepare_features, split_data
from src.train import train_model, cross_validate_model, compare_models, save_model
from src.evaluate import evaluate_model, get_feature_importance, threshold_analysis

logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s [%(levelname)s] %(message)s",
    datefmt="%Y-%m-%d %H:%M:%S"
)
logger = logging.getLogger(__name__)


def run_training_pipeline(model_type: str = "gradient_boosting", n_samples: int = 5000):
    logger.info("=" * 55)
    logger.info("  LOAN DEFAULT PREDICTOR — TRAINING PIPELINE")
    logger.info("=" * 55)

    # 1. Generate / Load data
    logger.info("\n[Step 1] Generating loan dataset...")
    df = generate_synthetic_loan_data(n=n_samples)
    logger.info(f"  Dataset: {len(df):,} loans | Default rate: {(df['loan_status']=='Charged Off').mean():.1%}")

    # 2. Feature Engineering
    logger.info("\n[Step 2] Preparing features...")
    X, y, feature_cols = prepare_features(df)

    # 3. Split
    logger.info("\n[Step 3] Train/test split...")
    X_train, X_test, y_train, y_test = split_data(X, y, test_size=0.2)

    # 4. Train
    logger.info(f"\n[Step 4] Training model ({model_type})...")
    model = train_model(X_train, y_train, model_type=model_type)

    # 5. Cross-validate
    logger.info("\n[Step 5] Cross-validation...")
    cv_results = cross_validate_model(model, X_train, y_train)

    # 6. Evaluate on held-out test set
    logger.info("\n[Step 6] Test set evaluation...")
    test_metrics = evaluate_model(model, X_test, y_test, threshold=0.4)

    # 7. Feature importance
    logger.info("\n[Step 7] Feature importance analysis...")
    fi_df = get_feature_importance(model, feature_cols)

    # 8. Threshold analysis
    logger.info("\n[Step 8] Threshold analysis...")
    threshold_df = threshold_analysis(model, X_test, y_test)
    logger.info(f"\n  Threshold | Precision | Recall | F1    | Flagged%")
    logger.info(f"  {'-'*52}")
    for _, row in threshold_df.iterrows():
        logger.info(
            f"  {row['threshold']:<9} | {row['precision']:<9} | {row['recall']:<6} "
            f"| {row['f1']:<5} | {row['flagged_rate']:.1%}"
        )

    # 9. Save model
    logger.info("\n[Step 9] Saving model...")
    save_model(model)

    logger.info("\n✓ Pipeline complete.")
    logger.info(f"  Final AUC-ROC : {test_metrics['auc_roc']:.4f}")
    logger.info(f"  Final Recall  : {test_metrics['recall']:.4f}")
    logger.info(f"  Final F1      : {test_metrics['f1_score']:.4f}")

    return model, test_metrics, feature_cols


def main():
    parser = argparse.ArgumentParser(description="Loan Default Prediction Pipeline")
    parser.add_argument("--model", default="gradient_boosting",
                        choices=["gradient_boosting", "random_forest", "logistic_regression"],
                        help="Model type to train")
    parser.add_argument("--samples", type=int, default=5000, help="Number of synthetic loan records")
    parser.add_argument("--compare", action="store_true", help="Benchmark all model types")
    args = parser.parse_args()

    if args.compare:
        logger.info("Running model comparison benchmark...")
        df = generate_synthetic_loan_data(n=args.samples)
        X, y, _ = prepare_features(df)
        X_train, _, y_train, _ = split_data(X, y)
        best_model = compare_models(X_train, y_train)
        logger.info(f"\nBest model: {best_model}. Re-running full pipeline with it...")
        args.model = best_model

    run_training_pipeline(model_type=args.model, n_samples=args.samples)


if __name__ == "__main__":
    main()
