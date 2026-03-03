"""Abstract base class and result dataclasses for forecasting models.

Defines the contract that all forecasting implementations (LightGBM, Prophet,
or any future model) must satisfy.  The interface is deliberately minimal:
train on a feature DataFrame, predict over a horizon, and serialize/deserialize
the trained state.  This keeps the rest of the pipeline — serving, drift
detection, retraining — model-agnostic.
"""

from __future__ import annotations

from abc import ABC, abstractmethod
from dataclasses import dataclass, field
from datetime import datetime

import numpy as np
import pandas as pd


@dataclass
class TrainingResult:
    """Outcome of a model training run.

    Attributes:
        model_type: Identifier string for the model class (e.g. ``"lightgbm"``).
        metrics: Evaluation metrics computed on the training set
            (keys: ``mae``, ``mape``, ``rmse``, ``coverage_90``).
        feature_names: Column names used as input features during training.
        training_rows: Number of rows the model was trained on.
        training_date: Timestamp when training completed.
        hyperparameters: Model hyperparameters used for training.
    """

    model_type: str
    metrics: dict[str, float]
    feature_names: list[str]
    training_rows: int
    training_date: datetime = field(default_factory=datetime.now)
    hyperparameters: dict[str, object] = field(default_factory=dict)


@dataclass
class PredictionResult:
    """Forecast output with point estimates and prediction intervals.

    Attributes:
        dates: Timestamps corresponding to each forecast row.
        predicted: Point forecast (median prediction).
        lower_bound: Lower bound of the 90 % prediction interval (5th percentile).
        upper_bound: Upper bound of the 90 % prediction interval (95th percentile).
    """

    dates: list[datetime]
    predicted: np.ndarray
    lower_bound: np.ndarray
    upper_bound: np.ndarray


class BaseForecaster(ABC):
    """Interface that all forecasting models must implement.

    Ensures a consistent contract across LightGBM, Prophet, or any future
    model: train on a feature DataFrame, predict over a horizon, and
    serialize/deserialize the trained state.
    """

    @abstractmethod
    def train(
        self,
        df: pd.DataFrame,
        feature_names: list[str],
        target: str = "demand",
    ) -> TrainingResult:
        """Train the model on an already-featurised DataFrame.

        Args:
            df: Feature matrix (output of ``FeatureEngineer.create_features``).
            feature_names: Which columns to use as input features.
            target: Column name for the prediction target.

        Returns:
            A ``TrainingResult`` with metrics and metadata.
        """

    @abstractmethod
    def predict(
        self,
        df: pd.DataFrame,
        feature_names: list[str],
    ) -> PredictionResult:
        """Generate forecasts for the rows in *df*.

        Args:
            df: Feature matrix for the prediction period.
            feature_names: Feature columns to use (same as training).

        Returns:
            A ``PredictionResult`` with point forecasts and prediction intervals.
        """

    @abstractmethod
    def save(self, path: str) -> None:
        """Persist the trained model to disk.

        Args:
            path: Filesystem path for the serialised model artifact.
        """

    @classmethod
    @abstractmethod
    def load(cls, path: str) -> BaseForecaster:
        """Load a previously saved model from disk.

        Args:
            path: Filesystem path to a model artifact produced by :meth:`save`.

        Returns:
            A fully initialised forecaster ready for :meth:`predict`.
        """

    @abstractmethod
    def get_model_type(self) -> str:
        """Return a string identifier for this model type (e.g. ``"lightgbm"``)."""
