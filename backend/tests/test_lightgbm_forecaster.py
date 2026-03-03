"""Tests for the LightGBM quantile-regression forecaster."""

from __future__ import annotations

import numpy as np
import pandas as pd
import pytest

from src.forecasting.base import BaseForecaster, PredictionResult, TrainingResult
from src.forecasting.features import FeatureEngineer
from src.forecasting.lightgbm_forecaster import LightGBMForecaster


# ── Helpers ──────────────────────────────────────────────────────────────


@pytest.fixture()
def feature_df(sample_demand_df: pd.DataFrame) -> pd.DataFrame:
    """Return the featurised DataFrame for SKU_001."""
    fe = FeatureEngineer()
    return fe.create_features(sample_demand_df, product_id="SKU_001")


@pytest.fixture()
def feature_names() -> list[str]:
    """Return the feature column names produced by the default FeatureEngineer."""
    return FeatureEngineer().get_feature_names()


@pytest.fixture()
def trained_forecaster(
    feature_df: pd.DataFrame,
    feature_names: list[str],
) -> LightGBMForecaster:
    """Return a LightGBMForecaster already trained on SKU_001."""
    forecaster = LightGBMForecaster()
    forecaster.train(feature_df, feature_names)
    return forecaster


# ── Tests ────────────────────────────────────────────────────────────────


class TestTraining:
    """Verify training produces correct result metadata."""

    def test_train_returns_training_result(
        self,
        feature_df: pd.DataFrame,
        feature_names: list[str],
    ) -> None:
        forecaster = LightGBMForecaster()
        result = forecaster.train(feature_df, feature_names)

        assert isinstance(result, TrainingResult)
        assert result.model_type == "lightgbm"
        assert result.training_rows == len(feature_df)
        assert len(result.feature_names) > 0

    def test_metrics_computed(
        self,
        feature_df: pd.DataFrame,
        feature_names: list[str],
    ) -> None:
        forecaster = LightGBMForecaster()
        result = forecaster.train(feature_df, feature_names)

        assert "mae" in result.metrics
        assert "mape" in result.metrics
        assert "rmse" in result.metrics
        assert "coverage_90" in result.metrics
        # In-sample metrics should be non-negative and non-trivially zero.
        assert result.metrics["mae"] > 0
        assert result.metrics["rmse"] > 0

    def test_hyperparameters_recorded(
        self,
        feature_df: pd.DataFrame,
        feature_names: list[str],
    ) -> None:
        forecaster = LightGBMForecaster(n_estimators=50)
        result = forecaster.train(feature_df, feature_names)

        assert result.hyperparameters["n_estimators"] == 50


class TestPrediction:
    """Verify prediction output shape and bounds consistency."""

    def test_predict_returns_prediction_result(
        self,
        trained_forecaster: LightGBMForecaster,
        feature_df: pd.DataFrame,
        feature_names: list[str],
    ) -> None:
        result = trained_forecaster.predict(feature_df, feature_names)

        assert isinstance(result, PredictionResult)
        assert len(result.dates) == len(feature_df)
        assert result.predicted.shape[0] == len(feature_df)
        assert result.lower_bound.shape[0] == len(feature_df)
        assert result.upper_bound.shape[0] == len(feature_df)

    def test_prediction_intervals(
        self,
        trained_forecaster: LightGBMForecaster,
        feature_df: pd.DataFrame,
        feature_names: list[str],
    ) -> None:
        result = trained_forecaster.predict(feature_df, feature_names)

        # lower <= predicted <= upper everywhere.
        assert np.all(result.lower_bound <= result.predicted + 1e-9)
        assert np.all(result.predicted <= result.upper_bound + 1e-9)

    def test_predict_untrained_raises(self, feature_df: pd.DataFrame) -> None:
        forecaster = LightGBMForecaster()
        with pytest.raises(RuntimeError, match="not been trained"):
            forecaster.predict(feature_df, ["demand_lag_7"])


class TestSerialization:
    """Verify save / load round-trip produces identical predictions."""

    def test_save_load_roundtrip(
        self,
        trained_forecaster: LightGBMForecaster,
        feature_df: pd.DataFrame,
        feature_names: list[str],
        tmp_path: object,
    ) -> None:
        path = str(tmp_path) + "/model.joblib"  # type: ignore[operator]
        trained_forecaster.save(path)

        loaded = LightGBMForecaster.load(path)
        original = trained_forecaster.predict(feature_df, feature_names)
        restored = loaded.predict(feature_df, feature_names)

        np.testing.assert_array_almost_equal(original.predicted, restored.predicted)
        np.testing.assert_array_almost_equal(original.lower_bound, restored.lower_bound)
        np.testing.assert_array_almost_equal(original.upper_bound, restored.upper_bound)

    def test_save_untrained_raises(self, tmp_path: object) -> None:
        forecaster = LightGBMForecaster()
        with pytest.raises(RuntimeError, match="untrained"):
            forecaster.save(str(tmp_path) + "/model.joblib")  # type: ignore[operator]


class TestFeatureImportance:
    """Verify feature importance extraction."""

    def test_feature_importance(
        self,
        trained_forecaster: LightGBMForecaster,
    ) -> None:
        importance = trained_forecaster.get_feature_importance()

        assert importance is not None
        assert isinstance(importance, dict)
        assert len(importance) == len(trained_forecaster._feature_names)
        # All importance values should be numeric.
        assert all(isinstance(v, (int, float)) for v in importance.values())

    def test_feature_importance_untrained(self) -> None:
        forecaster = LightGBMForecaster()
        assert forecaster.get_feature_importance() is None


class TestInterface:
    """Verify the forecaster satisfies the abstract base class contract."""

    def test_implements_base_interface(self) -> None:
        forecaster = LightGBMForecaster()
        assert isinstance(forecaster, BaseForecaster)

    def test_model_type(self) -> None:
        assert LightGBMForecaster().get_model_type() == "lightgbm"
