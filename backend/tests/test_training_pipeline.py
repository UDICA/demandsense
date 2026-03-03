"""Tests for the training pipeline, Optuna optimizer, and MLflow registry.

Covers the full training workflow (validation -> featurisation -> optimisation
-> training -> evaluation -> save), the hyperparameter optimizer with temporal
cross-validation, and the MLflow registry wrapper (logging, history, data
hashing).
"""

from __future__ import annotations

import os

import pandas as pd
import pytest

from src.forecasting.features import FeatureEngineer
from src.training.optimization import HyperparameterOptimizer
from src.training.pipeline import PipelineResult, TrainingPipeline
from src.training.registry import ModelRegistry

# ── Pipeline integration tests ───────────────────────────────────────────────


def test_pipeline_runs_lightgbm(
    sample_demand_df: pd.DataFrame,
    sample_config: object,
    tmp_path: object,
) -> None:
    """Full pipeline with LightGBM produces a valid PipelineResult."""
    pipeline = TrainingPipeline(settings=sample_config)  # type: ignore[arg-type]
    result = pipeline.run(
        sample_demand_df,
        product_id="SKU_001",
        model_type="lightgbm",
        n_trials=2,
        output_dir=str(tmp_path),
    )

    assert isinstance(result, PipelineResult)
    assert os.path.exists(result.model_path)
    assert "mae" in result.validation_metrics
    assert "mape" in result.validation_metrics
    assert "rmse" in result.validation_metrics
    assert result.training_result.model_type == "lightgbm"
    # MAPE should be reasonable on synthetic data with clear patterns.
    assert result.validation_metrics["mape"] < 50.0


def test_pipeline_temporal_split(
    sample_demand_df: pd.DataFrame,
    sample_config: object,
    tmp_path: object,
) -> None:
    """Test set dates must all come after train set dates (no temporal leakage)."""
    pipeline = TrainingPipeline(settings=sample_config)  # type: ignore[arg-type]
    data = sample_demand_df[sample_demand_df["product_id"] == "SKU_001"].copy()

    fe = pipeline.feature_engineer
    feature_df = fe.create_features(data, product_id="SKU_001")

    n = len(feature_df)
    train_end = int(n * 0.70)
    val_end = int(n * 0.85)

    train_df = feature_df.iloc[:train_end]
    test_df = feature_df.iloc[val_end:]

    train_max_date = pd.to_datetime(train_df["date"]).max()
    test_min_date = pd.to_datetime(test_df["date"]).min()

    assert test_min_date > train_max_date, (
        f"Temporal leakage detected: test min date {test_min_date} "
        f"<= train max date {train_max_date}"
    )


def test_pipeline_rejects_bad_data(
    sample_config: object,
    tmp_path: object,
) -> None:
    """Pipeline raises ValueError when data is empty or missing columns."""
    pipeline = TrainingPipeline(settings=sample_config)  # type: ignore[arg-type]

    # Empty DataFrame.
    with pytest.raises(ValueError, match="validation failed"):
        pipeline.run(
            pd.DataFrame(),
            model_type="lightgbm",
            n_trials=2,
            output_dir=str(tmp_path),
        )

    # Missing required columns.
    with pytest.raises(ValueError, match="validation failed"):
        pipeline.run(
            pd.DataFrame({"x": [1, 2, 3]}),
            model_type="lightgbm",
            n_trials=2,
            output_dir=str(tmp_path),
        )


# ── Optimizer tests ──────────────────────────────────────────────────────────


def test_optimizer_returns_params(sample_demand_df: pd.DataFrame) -> None:
    """HyperparameterOptimizer.optimize() returns expected LightGBM keys."""
    fe = FeatureEngineer(lag_windows=[7, 14, 28], rolling_windows=[7, 14, 28])
    optimizer = HyperparameterOptimizer(fe)

    data = sample_demand_df[sample_demand_df["product_id"] == "SKU_001"].copy()
    params = optimizer.optimize(data, model_type="lightgbm", n_trials=2, n_cv_splits=2)

    expected_keys = {
        "n_estimators",
        "learning_rate",
        "max_depth",
        "num_leaves",
        "min_child_samples",
        "subsample",
        "colsample_bytree",
    }
    assert expected_keys.issubset(set(params.keys()))


# ── Registry tests ───────────────────────────────────────────────────────────


def test_data_hash_deterministic(sample_demand_df: pd.DataFrame) -> None:
    """Same data produces the same hash on repeated calls."""
    h1 = ModelRegistry.compute_data_hash(sample_demand_df)
    h2 = ModelRegistry.compute_data_hash(sample_demand_df)
    assert h1 == h2
    assert len(h1) == 16


def test_data_hash_changes(sample_demand_df: pd.DataFrame) -> None:
    """Different data produces a different hash."""
    h1 = ModelRegistry.compute_data_hash(sample_demand_df)

    modified = sample_demand_df.copy()
    modified.loc[0, "demand"] = -999.0
    h2 = ModelRegistry.compute_data_hash(modified)

    assert h1 != h2


def test_registry_log_and_history(
    sample_demand_df: pd.DataFrame,
    sample_config: object,
    tmp_path: object,
) -> None:
    """Log a training run and verify it appears in the training history."""
    from src.forecasting.lightgbm_forecaster import LightGBMForecaster

    mlflow_uri = str(tmp_path / "mlruns_test")

    registry = ModelRegistry(tracking_uri=f"file://{mlflow_uri}", experiment_name="test_exp")

    # Train a quick model to get a real TrainingResult and artifact.
    fe = FeatureEngineer(lag_windows=[7, 14], rolling_windows=[7, 14])
    data = sample_demand_df[sample_demand_df["product_id"] == "SKU_001"].copy()
    feature_df = fe.create_features(data, product_id="SKU_001")
    feature_names = fe.get_feature_names()

    forecaster = LightGBMForecaster(n_estimators=10, verbose=-1)
    training_result = forecaster.train(feature_df, feature_names, "demand")

    model_path = str(tmp_path / "test_model.joblib")
    forecaster.save(model_path)

    # Log the run.
    run_id = registry.log_training_run(
        training_result,
        model_path=model_path,
        training_data_hash="abc123",
    )
    assert isinstance(run_id, str)
    assert len(run_id) > 0

    # Verify it appears in history.
    history = registry.get_training_history(max_results=10)
    assert len(history) >= 1

    latest = history[0]
    assert latest["run_id"] == run_id
    assert "mae" in latest["metrics"]
    assert latest["params"]["model_type"] == "lightgbm"
    assert latest["params"]["training_data_hash"] == "abc123"
