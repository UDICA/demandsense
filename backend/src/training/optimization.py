"""Hyperparameter optimization with Optuna and temporal cross-validation.

Uses expanding-window temporal cross-validation to evaluate each trial's
hyperparameters, ensuring no future data leaks into the training folds.
Supports both LightGBM and Prophet search spaces with configurable trial
counts and fold numbers.
"""

from __future__ import annotations

import numpy as np
import optuna
import pandas as pd

from src.forecasting.evaluation import compute_mae
from src.forecasting.features import FeatureEngineer
from src.forecasting.lightgbm_forecaster import LightGBMForecaster
from src.forecasting.prophet_forecaster import ProphetForecaster

# ── Search spaces ────────────────────────────────────────────────────────────

LIGHTGBM_SEARCH_SPACE: dict[str, tuple[float, float]] = {
    "n_estimators": (50, 500),
    "learning_rate": (0.01, 0.3),
    "max_depth": (3, 10),
    "num_leaves": (15, 63),
    "min_child_samples": (5, 50),
    "subsample": (0.6, 1.0),
    "colsample_bytree": (0.6, 1.0),
}

PROPHET_SEARCH_SPACE: dict[str, tuple[float, float]] = {
    "changepoint_prior_scale": (0.001, 0.5),
    "seasonality_prior_scale": (0.01, 20.0),
}


class HyperparameterOptimizer:
    """Optimize forecaster hyperparameters using Optuna with temporal CV.

    The optimizer featurises the data once and then evaluates each Optuna trial
    by training the selected model on expanding-window folds.  The objective
    is mean MAE across folds.

    Args:
        feature_engineer: Pre-configured feature engineering pipeline used
            to transform raw demand data into model-ready features.
    """

    def __init__(self, feature_engineer: FeatureEngineer) -> None:
        self.feature_engineer = feature_engineer

    def optimize(
        self,
        df: pd.DataFrame,
        model_type: str = "lightgbm",
        n_trials: int = 20,
        n_cv_splits: int = 3,
    ) -> dict[str, object]:
        """Run Optuna optimization and return the best hyperparameters.

        Data is split into ``n_cv_splits + 1`` temporal chunks.  For each
        fold *i* (0 .. n_cv_splits-1) the model trains on chunks 0..i and
        validates on chunk i+1.  This expanding-window strategy mirrors how the
        model will be retrained in production.

        Args:
            df: Raw demand data (pre-featurisation).
            model_type: ``"lightgbm"`` or ``"prophet"``.
            n_trials: Number of Optuna trials to run.
            n_cv_splits: Number of temporal cross-validation folds.

        Returns:
            Dictionary of best hyperparameters found by the study.
        """
        optuna.logging.set_verbosity(optuna.logging.WARNING)

        study = optuna.create_study(direction="minimize")
        study.optimize(
            lambda trial: self._objective(trial, df, model_type, n_cv_splits),
            n_trials=n_trials,
        )
        return study.best_params

    # ── Private helpers ──────────────────────────────────────────────────

    def _objective(
        self,
        trial: optuna.Trial,
        df: pd.DataFrame,
        model_type: str,
        n_cv_splits: int,
    ) -> float:
        """Single Optuna trial: suggest params, run temporal CV, return mean MAE."""
        params: dict[str, object]
        if model_type == "lightgbm":
            params = self._suggest_lightgbm_params(trial)
        else:
            params = self._suggest_prophet_params(trial)

        feature_df = self.feature_engineer.create_features(df)
        feature_names = self.feature_engineer.get_feature_names()
        target = self.feature_engineer.get_target_column()

        n_rows = len(feature_df)
        fold_size = n_rows // (n_cv_splits + 1)

        mae_scores: list[float] = []
        for i in range(n_cv_splits):
            train_end = fold_size * (i + 1)
            val_end = min(train_end + fold_size, n_rows)

            if val_end <= train_end:
                continue

            train_fold = feature_df.iloc[:train_end]
            val_fold = feature_df.iloc[train_end:val_end]

            if model_type == "lightgbm":
                forecaster = LightGBMForecaster(**params)
            else:
                forecaster = ProphetForecaster(**params)

            forecaster.train(train_fold, feature_names, target)
            result = forecaster.predict(val_fold, feature_names)

            actual = val_fold[target].values
            mae = compute_mae(actual, result.predicted)
            mae_scores.append(mae)

        return float(np.mean(mae_scores)) if mae_scores else float("inf")

    @staticmethod
    def _suggest_lightgbm_params(trial: optuna.Trial) -> dict[str, object]:
        """Sample LightGBM hyperparameters from the search space."""
        space = LIGHTGBM_SEARCH_SPACE
        return {
            "n_estimators": trial.suggest_int(
                "n_estimators", int(space["n_estimators"][0]), int(space["n_estimators"][1]),
            ),
            "learning_rate": trial.suggest_float(
                "learning_rate", space["learning_rate"][0], space["learning_rate"][1], log=True,
            ),
            "max_depth": trial.suggest_int(
                "max_depth", int(space["max_depth"][0]), int(space["max_depth"][1]),
            ),
            "num_leaves": trial.suggest_int(
                "num_leaves", int(space["num_leaves"][0]), int(space["num_leaves"][1]),
            ),
            "min_child_samples": trial.suggest_int(
                "min_child_samples",
                int(space["min_child_samples"][0]),
                int(space["min_child_samples"][1]),
            ),
            "subsample": trial.suggest_float(
                "subsample", space["subsample"][0], space["subsample"][1],
            ),
            "colsample_bytree": trial.suggest_float(
                "colsample_bytree", space["colsample_bytree"][0], space["colsample_bytree"][1],
            ),
            "verbose": -1,
        }

    @staticmethod
    def _suggest_prophet_params(trial: optuna.Trial) -> dict[str, object]:
        """Sample Prophet hyperparameters from the search space."""
        space = PROPHET_SEARCH_SPACE
        return {
            "changepoint_prior_scale": trial.suggest_float(
                "changepoint_prior_scale",
                space["changepoint_prior_scale"][0],
                space["changepoint_prior_scale"][1],
                log=True,
            ),
            "seasonality_prior_scale": trial.suggest_float(
                "seasonality_prior_scale",
                space["seasonality_prior_scale"][0],
                space["seasonality_prior_scale"][1],
                log=True,
            ),
        }
