"""LightGBM-based demand forecaster with quantile regression.

Trains three separate LightGBM models — one for the median (point forecast)
and one each for the 5th and 95th percentiles — to produce both a point
prediction and a 90 % prediction interval.  Quantile regression is preferred
over a single model plus residual-based intervals because it lets the interval
width adapt to the local difficulty of different demand patterns.
"""

from __future__ import annotations

import joblib
import lightgbm as lgb
import numpy as np
import pandas as pd

from src.forecasting.base import BaseForecaster, PredictionResult, TrainingResult
from src.forecasting.evaluation import evaluate_forecast


class LightGBMForecaster(BaseForecaster):
    """Gradient-boosted tree forecaster backed by LightGBM.

    Accepts arbitrary LightGBM hyperparameters as keyword arguments; sensible
    defaults are provided.  Three quantile regressors are trained internally
    to produce a point forecast and a 90 % prediction interval.

    Args:
        **params: LightGBM hyperparameters.  Overrides are merged on top of
            the defaults listed below.

    Default hyperparameters::

        n_estimators     = 200
        learning_rate    = 0.05
        max_depth        = 6
        num_leaves       = 31
        min_child_samples = 20
        subsample        = 0.8
        colsample_bytree = 0.8
        verbose          = -1
    """

    def __init__(self, **params: object) -> None:
        self.params: dict[str, object] = {
            "n_estimators": 200,
            "learning_rate": 0.05,
            "max_depth": 6,
            "num_leaves": 31,
            "min_child_samples": 20,
            "subsample": 0.8,
            "colsample_bytree": 0.8,
            "verbose": -1,
            **params,
        }
        self._model_median: lgb.LGBMRegressor | None = None
        self._model_lower: lgb.LGBMRegressor | None = None
        self._model_upper: lgb.LGBMRegressor | None = None
        self._feature_names: list[str] = []

    # ── BaseForecaster interface ─────────────────────────────────────────

    def train(
        self,
        df: pd.DataFrame,
        feature_names: list[str],
        target: str = "demand",
    ) -> TrainingResult:
        """Train three quantile regressors on the feature matrix.

        Args:
            df: Feature matrix produced by ``FeatureEngineer.create_features``.
            feature_names: Columns to use as model inputs.
            target: Column name of the prediction target.

        Returns:
            ``TrainingResult`` with in-sample evaluation metrics.
        """
        # Only use features that are actually present in the dataframe.
        available = [f for f in feature_names if f in df.columns]
        self._feature_names = available

        X = df[available].values
        y = df[target].values

        # Shared base params (exclude ``objective`` and ``alpha`` so they can
        # be set per-quantile).
        base = {k: v for k, v in self.params.items()}

        self._model_median = lgb.LGBMRegressor(objective="quantile", alpha=0.5, **base)
        self._model_lower = lgb.LGBMRegressor(objective="quantile", alpha=0.05, **base)
        self._model_upper = lgb.LGBMRegressor(objective="quantile", alpha=0.95, **base)

        self._model_median.fit(X, y)
        self._model_lower.fit(X, y)
        self._model_upper.fit(X, y)

        # In-sample predictions for metric calculation.
        preds = self._model_median.predict(X)
        lower = self._model_lower.predict(X)
        upper = self._model_upper.predict(X)
        metrics = evaluate_forecast(y, preds, lower, upper)

        return TrainingResult(
            model_type=self.get_model_type(),
            metrics=metrics,
            feature_names=available,
            training_rows=len(df),
            hyperparameters=dict(self.params),
        )

    def predict(
        self,
        df: pd.DataFrame,
        feature_names: list[str],
    ) -> PredictionResult:
        """Generate forecasts with prediction intervals.

        Args:
            df: Feature matrix for the prediction period.  Must contain a
                ``date`` column and all columns listed in *feature_names*.
            feature_names: Feature columns (same set used during training).

        Returns:
            ``PredictionResult`` with point forecasts and bounds.

        Raises:
            RuntimeError: If the model has not been trained or loaded yet.
        """
        if self._model_median is None:
            raise RuntimeError("Model has not been trained. Call train() or load() first.")

        available = [f for f in feature_names if f in df.columns]
        X = df[available].values
        dates = pd.to_datetime(df["date"]).tolist()

        predicted = self._model_median.predict(X)
        lower = self._model_lower.predict(X)  # type: ignore[union-attr]
        upper = self._model_upper.predict(X)  # type: ignore[union-attr]

        # Enforce monotonicity: lower <= predicted <= upper.
        lower = np.minimum(lower, predicted)
        upper = np.maximum(upper, predicted)

        return PredictionResult(
            dates=dates,
            predicted=predicted,
            lower_bound=lower,
            upper_bound=upper,
        )

    def save(self, path: str) -> None:
        """Serialise the three trained models and hyperparameters to *path*.

        Args:
            path: Filesystem destination (typically a ``.joblib`` file).

        Raises:
            RuntimeError: If the model has not been trained yet.
        """
        if self._model_median is None:
            raise RuntimeError("Cannot save an untrained model.")

        joblib.dump(
            {
                "params": self.params,
                "model_median": self._model_median,
                "model_lower": self._model_lower,
                "model_upper": self._model_upper,
                "feature_names": self._feature_names,
            },
            path,
        )

    @classmethod
    def load(cls, path: str) -> LightGBMForecaster:
        """Deserialise a model previously saved with :meth:`save`.

        Args:
            path: Filesystem path to the serialised artifact.

        Returns:
            A ready-to-predict ``LightGBMForecaster`` instance.
        """
        data = joblib.load(path)
        instance = cls(**data["params"])
        instance._model_median = data["model_median"]
        instance._model_lower = data["model_lower"]
        instance._model_upper = data["model_upper"]
        instance._feature_names = data.get("feature_names", [])
        return instance

    def get_model_type(self) -> str:
        """Return ``"lightgbm"``."""
        return "lightgbm"

    # ── LightGBM-specific extras ─────────────────────────────────────────

    def get_feature_importance(self) -> dict[str, float] | None:
        """Return feature importances from the median model.

        Returns:
            A mapping from feature name to importance score (split-based), or
            ``None`` if the model has not been trained yet.
        """
        if self._model_median is None:
            return None
        importance = self._model_median.feature_importances_
        return dict(zip(self._feature_names, importance.tolist(), strict=True))
