"""End-to-end model training pipeline.

Orchestrates the full workflow from raw demand data to a validated, serialised
model: data validation, feature engineering, temporal train/validation/test
split, Optuna hyperparameter optimization, final model training, held-out
evaluation, and artifact persistence.

The pipeline is model-agnostic — it delegates to whichever forecaster is
selected in the application settings (LightGBM or Prophet) while the
surrounding lifecycle remains identical.
"""

from __future__ import annotations

import os
from dataclasses import dataclass
from datetime import datetime

import pandas as pd

from src.config import Settings
from src.forecasting.base import TrainingResult
from src.forecasting.evaluation import evaluate_forecast
from src.forecasting.features import FeatureEngineer
from src.forecasting.lightgbm_forecaster import LightGBMForecaster
from src.forecasting.prophet_forecaster import ProphetForecaster
from src.training.optimization import HyperparameterOptimizer
from src.training.registry import ModelRegistry
from src.training.validation import DataValidator
from src.utils.logging import get_logger

logger = get_logger(__name__)


@dataclass
class PipelineResult:
    """Full outcome of a training pipeline run.

    Attributes:
        training_result: Metrics, hyperparameters, and metadata from the
            final model training step.
        model_path: Filesystem path where the serialised model was saved.
        validation_metrics: Evaluation metrics computed on the held-out
            temporal test set (not seen during training or optimization).
        data_hash: Truncated SHA-256 hash of the input data for lineage
            tracking and reproducibility.
    """

    training_result: TrainingResult
    model_path: str
    validation_metrics: dict[str, float]
    data_hash: str


class TrainingPipeline:
    """Orchestrates the full model training workflow.

    Steps:
        1. Validate input data quality.
        2. Engineer features from raw demand data.
        3. Split into train / validation / test sets (temporal, no leakage).
        4. Optimize hyperparameters via Optuna on train + validation data.
        5. Train final model on train + validation with best parameters.
        6. Evaluate on the held-out test set.
        7. Serialise the trained model to disk.

    Args:
        settings: Application settings.  When ``None``, the default settings
            are loaded from the environment.
    """

    def __init__(self, settings: Settings | None = None) -> None:
        if settings is None:
            from src.config import get_settings

            settings = get_settings()
        self.settings = settings
        self.feature_engineer = FeatureEngineer(
            lag_windows=settings.lag_windows,
            rolling_windows=settings.rolling_windows,
        )
        self.validator = DataValidator()

    def run(
        self,
        df: pd.DataFrame,
        product_id: str | None = None,
        model_type: str | None = None,
        n_trials: int = 20,
        output_dir: str = "/tmp/demandsense_models",
    ) -> PipelineResult:
        """Execute the full training pipeline.

        Args:
            df: Raw demand data with at least ``date``, ``product_id``, and
                ``demand`` columns.
            product_id: If provided, train on a single product only.
            model_type: Override ``settings.forecast_model_type``.
            n_trials: Number of Optuna hyperparameter optimization trials.
            output_dir: Directory for the serialised model artifact.

        Returns:
            A :class:`PipelineResult` containing the trained model path,
            training metrics, held-out test metrics, and data hash.

        Raises:
            ValueError: If data validation fails.
        """
        model_type = model_type or self.settings.forecast_model_type

        # 1. Filter to product if requested.
        data = df[df["product_id"] == product_id].copy() if product_id else df.copy()

        # 2. Validate.
        logger.info("Validating input data...")
        validation = self.validator.validate(data)
        if not validation.is_valid:
            raise ValueError(f"Data validation failed: {validation.errors}")
        for w in validation.warnings:
            logger.warning("Data validation warning: %s", w)

        # 3. Featurise.
        logger.info("Engineering features...")
        feature_df = self.feature_engineer.create_features(data, product_id=product_id)
        feature_names = self.feature_engineer.get_feature_names()
        target = self.feature_engineer.get_target_column()

        # 4. Temporal split: 70 % train, 15 % validation, 15 % test.
        n = len(feature_df)
        train_end = int(n * 0.70)
        val_end = int(n * 0.85)

        train_df = feature_df.iloc[:train_end]
        val_df = feature_df.iloc[train_end:val_end]
        test_df = feature_df.iloc[val_end:]

        logger.info(
            "Split: train=%d, val=%d, test=%d",
            len(train_df),
            len(val_df),
            len(test_df),
        )

        # 5. Optimize hyperparameters on train + val via temporal CV.
        logger.info("Optimizing hyperparameters (%d trials)...", n_trials)
        optimizer = HyperparameterOptimizer(self.feature_engineer)

        # Build a raw-data subset matching the train+val feature rows so the
        # optimizer can re-featurise from scratch (its internal contract).
        train_val_dates = set(pd.concat([train_df, val_df])["date"].tolist())
        opt_data = data[data["date"].isin(train_val_dates)]
        best_params = optimizer.optimize(
            opt_data,
            model_type=model_type,
            n_trials=n_trials,
        )
        logger.info("Best params: %s", best_params)

        # 6. Train final model on train + val with best params.
        train_val_df = feature_df.iloc[:val_end]
        if model_type == "lightgbm":
            forecaster = LightGBMForecaster(**best_params)
        else:
            forecaster = ProphetForecaster(**best_params)

        training_result = forecaster.train(train_val_df, feature_names, target)

        # 7. Evaluate on held-out test set.
        test_pred = forecaster.predict(test_df, feature_names)
        test_metrics = evaluate_forecast(
            test_df[target].values,
            test_pred.predicted,
            test_pred.lower_bound,
            test_pred.upper_bound,
        )
        logger.info("Test metrics: %s", test_metrics)

        # 8. Save model artifact.
        os.makedirs(output_dir, exist_ok=True)
        timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")
        model_path = os.path.join(output_dir, f"{model_type}_{timestamp}.joblib")
        forecaster.save(model_path)
        logger.info("Model saved to %s", model_path)

        # 9. Compute data hash for reproducibility tracking.
        data_hash = ModelRegistry.compute_data_hash(data)

        return PipelineResult(
            training_result=training_result,
            model_path=model_path,
            validation_metrics=test_metrics,
            data_hash=data_hash,
        )
