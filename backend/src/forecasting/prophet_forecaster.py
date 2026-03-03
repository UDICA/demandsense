"""Prophet-based demand forecaster.

Wraps Facebook Prophet for time series forecasting with automatic seasonality
detection, trend decomposition, and optional external regressors.  Prophet is
a good choice when the demand data has strong seasonal patterns or holiday
effects, and when interpretability of the trend/seasonality decomposition
matters more than raw predictive accuracy.

The forecaster conforms to the :class:`BaseForecaster` interface so it can be
used interchangeably with the LightGBM forecaster throughout the pipeline.
"""

from __future__ import annotations

import logging

import joblib
import pandas as pd
from prophet import Prophet
from prophet.serialize import model_from_json, model_to_json

from src.forecasting.base import BaseForecaster, PredictionResult, TrainingResult
from src.forecasting.evaluation import evaluate_forecast


class ProphetForecaster(BaseForecaster):
    """Demand forecaster backed by Facebook Prophet.

    Accepts Prophet hyperparameters as keyword arguments; sensible defaults are
    provided.  External regressors (e.g. price, promotion) are automatically
    added when they appear in both *feature_names* and the input DataFrame.

    Args:
        **params: Prophet hyperparameters.  Overrides are merged on top of
            the defaults listed below.

    Default hyperparameters::

        changepoint_prior_scale  = 0.05
        seasonality_prior_scale  = 10.0
        yearly_seasonality       = True
        weekly_seasonality       = True
        daily_seasonality        = False
        interval_width           = 0.90
    """

    def __init__(self, **params: object) -> None:
        self.params: dict[str, object] = {
            "changepoint_prior_scale": 0.05,
            "seasonality_prior_scale": 10.0,
            "yearly_seasonality": True,
            "weekly_seasonality": True,
            "daily_seasonality": False,
            "interval_width": 0.90,
            **params,
        }
        self._model: Prophet | None = None
        self._regressors: list[str] = []

    # ── BaseForecaster interface ─────────────────────────────────────────

    def train(
        self,
        df: pd.DataFrame,
        feature_names: list[str],
        target: str = "demand",
    ) -> TrainingResult:
        """Fit a Prophet model on the demand series.

        Prophet expects a DataFrame with ``ds`` (date) and ``y`` (target)
        columns.  Any columns in *feature_names* that are present in *df* and
        are not ``date`` or the target are added as extra regressors.

        Args:
            df: Raw or featurised DataFrame containing at least ``date`` and
                the *target* column.
            feature_names: Feature column names.  Used to identify which extra
                regressors to include.
            target: Column name of the prediction target.

        Returns:
            ``TrainingResult`` with in-sample evaluation metrics.
        """
        prophet_df = pd.DataFrame({
            "ds": pd.to_datetime(df["date"]),
            "y": df[target].values,
        })

        # Identify usable regressors: present in both feature_names and df,
        # but not the date or target columns themselves.
        regressor_candidates = [
            f for f in feature_names
            if f in df.columns and f not in ("date", target)
        ]

        self._model = Prophet(
            changepoint_prior_scale=float(self.params["changepoint_prior_scale"]),  # type: ignore[arg-type]
            seasonality_prior_scale=float(self.params["seasonality_prior_scale"]),  # type: ignore[arg-type]
            yearly_seasonality=self.params["yearly_seasonality"],  # type: ignore[arg-type]
            weekly_seasonality=self.params["weekly_seasonality"],  # type: ignore[arg-type]
            daily_seasonality=self.params["daily_seasonality"],  # type: ignore[arg-type]
            interval_width=float(self.params["interval_width"]),  # type: ignore[arg-type]
        )

        self._regressors = []
        for reg in regressor_candidates:
            try:
                prophet_df[reg] = df[reg].values
                self._model.add_regressor(reg)
                self._regressors.append(reg)
            except Exception:  # noqa: BLE001
                # Skip regressors that Prophet cannot handle (constant cols, etc.)
                continue

        # Suppress Prophet's verbose Stan logging.
        logging.getLogger("prophet").setLevel(logging.WARNING)
        logging.getLogger("cmdstanpy").setLevel(logging.WARNING)

        self._model.fit(prophet_df)

        # In-sample predictions for metrics.
        forecast = self._model.predict(prophet_df)
        predicted = forecast["yhat"].values
        lower = forecast["yhat_lower"].values
        upper = forecast["yhat_upper"].values
        actual = df[target].values

        metrics = evaluate_forecast(actual, predicted, lower, upper)

        return TrainingResult(
            model_type=self.get_model_type(),
            metrics=metrics,
            feature_names=feature_names,
            training_rows=len(df),
            hyperparameters=dict(self.params),
        )

    def predict(
        self,
        df: pd.DataFrame,
        feature_names: list[str],
    ) -> PredictionResult:
        """Generate forecasts for the dates in *df*.

        Args:
            df: DataFrame that must contain a ``date`` column.  Any regressor
                columns used during training should also be present.
            feature_names: Feature column names (used to match regressors).

        Returns:
            ``PredictionResult`` with point forecasts and prediction intervals.

        Raises:
            RuntimeError: If the model has not been trained or loaded yet.
        """
        if self._model is None:
            raise RuntimeError("Model has not been trained. Call train() or load() first.")

        future_df = pd.DataFrame({"ds": pd.to_datetime(df["date"])})
        for reg in self._regressors:
            if reg in df.columns:
                future_df[reg] = df[reg].values

        forecast = self._model.predict(future_df)

        return PredictionResult(
            dates=pd.to_datetime(df["date"]).tolist(),
            predicted=forecast["yhat"].values,
            lower_bound=forecast["yhat_lower"].values,
            upper_bound=forecast["yhat_upper"].values,
        )

    def save(self, path: str) -> None:
        """Serialise the Prophet model and metadata to *path*.

        Uses Prophet's built-in JSON serialisation for the model, wrapped in
        a joblib archive alongside parameters and regressor names.

        Args:
            path: Filesystem destination.

        Raises:
            RuntimeError: If the model has not been trained yet.
        """
        if self._model is None:
            raise RuntimeError("Cannot save an untrained model.")

        model_json: str = model_to_json(self._model)
        joblib.dump(
            {
                "params": self.params,
                "model_json": model_json,
                "regressors": self._regressors,
            },
            path,
        )

    @classmethod
    def load(cls, path: str) -> ProphetForecaster:
        """Deserialise a model previously saved with :meth:`save`.

        Args:
            path: Filesystem path to the serialised artifact.

        Returns:
            A ready-to-predict ``ProphetForecaster`` instance.
        """
        data = joblib.load(path)
        instance = cls(**data["params"])
        if data["model_json"]:
            instance._model = model_from_json(data["model_json"])
        instance._regressors = data.get("regressors", [])
        return instance

    def get_model_type(self) -> str:
        """Return ``"prophet"``."""
        return "prophet"
