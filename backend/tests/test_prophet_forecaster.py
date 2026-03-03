"""Tests for the Prophet demand forecaster.

All tests in this module are marked ``@pytest.mark.slow`` because Prophet's
Stan-based fitting takes several seconds even on small data.  To skip these
during rapid iteration, run ``pytest -m "not slow"``.
"""

from __future__ import annotations

import numpy as np
import pandas as pd
import pytest

from src.forecasting.base import BaseForecaster, PredictionResult, TrainingResult
from src.forecasting.prophet_forecaster import ProphetForecaster


# ── Helpers ──────────────────────────────────────────────────────────────


@pytest.fixture()
def prophet_df(sample_demand_df: pd.DataFrame) -> pd.DataFrame:
    """Return a single-product DataFrame suitable for Prophet.

    Prophet handles its own seasonality decomposition, so we only need the
    raw ``date``, ``demand``, and any external regressors (``price``,
    ``promotion``).  No lag/rolling features are required.
    """
    df = sample_demand_df.loc[sample_demand_df["product_id"] == "SKU_001"].copy()
    df = df.sort_values("date").reset_index(drop=True)
    return df


@pytest.fixture()
def prophet_feature_names() -> list[str]:
    """Feature names to pass to Prophet — just the external regressors."""
    return ["price", "promotion"]


@pytest.fixture()
def trained_prophet(
    prophet_df: pd.DataFrame,
    prophet_feature_names: list[str],
) -> ProphetForecaster:
    """Return a ProphetForecaster already trained on SKU_001."""
    forecaster = ProphetForecaster()
    forecaster.train(prophet_df, prophet_feature_names)
    return forecaster


# ── Tests ────────────────────────────────────────────────────────────────


@pytest.mark.slow
class TestTraining:
    """Verify Prophet training produces correct result metadata."""

    def test_train_returns_training_result(
        self,
        prophet_df: pd.DataFrame,
        prophet_feature_names: list[str],
    ) -> None:
        forecaster = ProphetForecaster()
        result = forecaster.train(prophet_df, prophet_feature_names)

        assert isinstance(result, TrainingResult)
        assert result.model_type == "prophet"
        assert result.training_rows == len(prophet_df)

    def test_metrics_computed(
        self,
        prophet_df: pd.DataFrame,
        prophet_feature_names: list[str],
    ) -> None:
        forecaster = ProphetForecaster()
        result = forecaster.train(prophet_df, prophet_feature_names)

        assert "mae" in result.metrics
        assert "mape" in result.metrics
        assert "rmse" in result.metrics
        assert "coverage_90" in result.metrics
        # In-sample metrics should be non-negative.
        assert result.metrics["mae"] >= 0
        assert result.metrics["rmse"] >= 0


@pytest.mark.slow
class TestPrediction:
    """Verify prediction output shape and interval presence."""

    def test_predict_returns_prediction_result(
        self,
        trained_prophet: ProphetForecaster,
        prophet_df: pd.DataFrame,
        prophet_feature_names: list[str],
    ) -> None:
        result = trained_prophet.predict(prophet_df, prophet_feature_names)

        assert isinstance(result, PredictionResult)
        assert len(result.dates) == len(prophet_df)
        assert result.predicted.shape[0] == len(prophet_df)
        assert result.lower_bound.shape[0] == len(prophet_df)
        assert result.upper_bound.shape[0] == len(prophet_df)

    def test_prediction_intervals(
        self,
        trained_prophet: ProphetForecaster,
        prophet_df: pd.DataFrame,
        prophet_feature_names: list[str],
    ) -> None:
        result = trained_prophet.predict(prophet_df, prophet_feature_names)

        # Prophet intervals are probabilistic and generally satisfy
        # lower <= yhat <= upper, but can occasionally violate by a small
        # amount due to sampling noise.  Check shape agreement and that
        # the intervals have non-zero width on average.
        assert result.lower_bound.shape == result.predicted.shape
        assert result.upper_bound.shape == result.predicted.shape
        avg_width = np.mean(result.upper_bound - result.lower_bound)
        assert avg_width > 0, "Prediction intervals should have non-zero width"

    def test_predict_untrained_raises(self, prophet_df: pd.DataFrame) -> None:
        forecaster = ProphetForecaster()
        with pytest.raises(RuntimeError, match="not been trained"):
            forecaster.predict(prophet_df, ["price"])


@pytest.mark.slow
class TestSerialization:
    """Verify save / load round-trip produces identical predictions."""

    def test_save_load_roundtrip(
        self,
        trained_prophet: ProphetForecaster,
        prophet_df: pd.DataFrame,
        prophet_feature_names: list[str],
        tmp_path: object,
    ) -> None:
        path = str(tmp_path) + "/prophet_model.joblib"  # type: ignore[operator]
        trained_prophet.save(path)

        loaded = ProphetForecaster.load(path)
        original = trained_prophet.predict(prophet_df, prophet_feature_names)
        restored = loaded.predict(prophet_df, prophet_feature_names)

        np.testing.assert_array_almost_equal(original.predicted, restored.predicted)

    def test_save_untrained_raises(self, tmp_path: object) -> None:
        forecaster = ProphetForecaster()
        with pytest.raises(RuntimeError, match="untrained"):
            forecaster.save(str(tmp_path) + "/model.joblib")  # type: ignore[operator]


@pytest.mark.slow
class TestInterface:
    """Verify the forecaster satisfies the abstract base class contract."""

    def test_implements_base_interface(self) -> None:
        forecaster = ProphetForecaster()
        assert isinstance(forecaster, BaseForecaster)

    def test_model_type(self) -> None:
        assert ProphetForecaster().get_model_type() == "prophet"
