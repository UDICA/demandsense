#!/usr/bin/env python3
"""Train an initial forecasting model on sample data and register it in MLflow.

Runs the full training pipeline against sample-data/demand_history.csv, logs
the resulting model and metrics to the MLflow tracking server, registers it
in the model registry, and promotes it to the Production stage.

Usage:
    python scripts/seed-mlflow.py
    python scripts/seed-mlflow.py --mlflow-uri http://mlflow:5000
    python scripts/seed-mlflow.py --data-path ./sample-data/demand_history.csv
    python scripts/seed-mlflow.py --model-type prophet --n-trials 10
    python scripts/seed-mlflow.py --help
"""

from __future__ import annotations

import argparse
import os
import sys

# Ensure the backend package is importable when running from the project root,
# from inside the scripts/ directory, or from within a Docker container where
# the layout is /app/src/ instead of /app/backend/src/.
SCRIPT_DIR = os.path.dirname(os.path.abspath(__file__))
PROJECT_DIR = os.path.dirname(SCRIPT_DIR)
BACKEND_DIR = os.path.join(PROJECT_DIR, "backend")

for candidate in [BACKEND_DIR, PROJECT_DIR]:
    if candidate not in sys.path:
        sys.path.insert(0, candidate)


def parse_args() -> argparse.Namespace:
    """Parse command-line arguments."""
    parser = argparse.ArgumentParser(
        description="Train and register the initial DemandSense forecasting model.",
    )
    parser.add_argument(
        "--data-path",
        default=os.path.join(PROJECT_DIR, "sample-data", "demand_history.csv"),
        help="Path to the demand history CSV (default: sample-data/demand_history.csv).",
    )
    parser.add_argument(
        "--mlflow-uri",
        default=os.environ.get("MLFLOW_TRACKING_URI", "http://localhost:5000"),
        help="MLflow tracking server URI (default: $MLFLOW_TRACKING_URI or http://localhost:5000).",
    )
    parser.add_argument(
        "--model-type",
        choices=["lightgbm", "prophet"],
        default="lightgbm",
        help="Forecasting model to train (default: lightgbm).",
    )
    parser.add_argument(
        "--n-trials",
        type=int,
        default=20,
        help="Number of Optuna hyperparameter optimization trials (default: 20).",
    )
    parser.add_argument(
        "--product-id",
        default=None,
        help="Train on a single product only. If omitted, trains on all products.",
    )
    parser.add_argument(
        "--model-name",
        default="demandsense-forecaster",
        help="Registered model name in MLflow (default: demandsense-forecaster).",
    )
    return parser.parse_args()


def main() -> int:
    """Run the seed workflow: train, log, register, promote."""
    args = parse_args()

    import pandas as pd

    from src.config import Settings
    from src.training.pipeline import TrainingPipeline
    from src.training.registry import ModelRegistry

    # Load sample data.
    print(f"Loading data from {args.data_path}")
    if not os.path.isfile(args.data_path):
        print(f"ERROR: Data file not found: {args.data_path}", file=sys.stderr)
        return 1

    df = pd.read_csv(args.data_path, parse_dates=["date"])
    print(f"  Loaded {len(df)} rows, {df['product_id'].nunique()} products")

    # Override settings for this run.
    settings = Settings(
        mlflow_tracking_uri=args.mlflow_uri,
        forecast_model_type=args.model_type,
    )

    # Train the model.
    print(f"Training {args.model_type} model ({args.n_trials} optimization trials)...")
    pipeline = TrainingPipeline(settings=settings)
    result = pipeline.run(
        df,
        product_id=args.product_id,
        model_type=args.model_type,
        n_trials=args.n_trials,
    )

    print(f"  Model saved to: {result.model_path}")
    print(f"  Test metrics: {result.validation_metrics}")
    print(f"  Data hash:    {result.data_hash}")

    # Log to MLflow.
    print(f"Logging run to MLflow at {args.mlflow_uri}")
    registry = ModelRegistry(
        tracking_uri=args.mlflow_uri,
        experiment_name="demandsense",
    )
    run_id = registry.log_training_run(
        training_result=result.training_result,
        model_path=result.model_path,
        training_data_hash=result.data_hash,
    )
    print(f"  MLflow run ID: {run_id}")

    # Register and promote.
    version = registry.register_model(run_id, model_name=args.model_name)
    if version is not None:
        print(f"  Registered model version: {version}")
        registry.promote_to_production(args.model_name, version)
        print(f"  Promoted {args.model_name} v{version} to Production stage.")
    else:
        print("  Model registration skipped (file-based backend).")

    print("Seed complete.")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
