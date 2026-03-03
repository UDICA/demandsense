"""Retraining orchestrator.

Coordinates the full retraining workflow when drift is detected or a scheduled
retrain fires:

1. Run the training pipeline on the latest data.
2. Compare the new model (challenger) against the current production model
   (champion) on a recent holdout window.
3. Promote the challenger only if it wins by the required margin -- or
   auto-promote when no champion exists yet.
4. Hot-reload the serving layer so the next prediction uses the new model.
5. Log the retraining event to the database for auditability.
"""

from __future__ import annotations

from dataclasses import dataclass
from datetime import UTC, datetime

import pandas as pd
from sqlalchemy.ext.asyncio import AsyncSession

from src.config import Settings
from src.forecasting.features import FeatureEngineer
from src.forecasting.lightgbm_forecaster import LightGBMForecaster
from src.forecasting.prophet_forecaster import ProphetForecaster
from src.retraining.champion_challenger import ChampionChallenger, ComparisonResult
from src.serving.model_loader import ModelLoader
from src.training.pipeline import PipelineResult, TrainingPipeline
from src.utils.database import RetrainingEvent
from src.utils.logging import get_logger

logger = get_logger(__name__)


@dataclass
class RetrainingResult:
    """Full outcome of a retraining cycle.

    Attributes:
        pipeline_result: Output of the training pipeline (model path, metrics,
            data hash).
        comparison: Champion vs challenger comparison result, or ``None`` when
            no champion was available (first-time training).
        promoted: Whether the challenger was promoted to production.
        old_version: Version string of the previous production model, or
            ``None`` if this is the first deployment.
        new_version: Version string assigned to the newly trained model.
    """

    pipeline_result: PipelineResult
    comparison: ComparisonResult | None
    promoted: bool
    old_version: str | None
    new_version: str


class RetrainingScheduler:
    """Orchestrates the full retraining workflow.

    Steps: train new model -> compare against champion -> promote if better ->
    reload serving model -> log to database.

    Args:
        settings: Application settings (used for model type, feature windows,
            and champion margin).
    """

    def __init__(self, settings: Settings) -> None:
        self.settings = settings
        self.pipeline = TrainingPipeline(settings)
        self.champion_challenger = ChampionChallenger(
            margin=settings.retrain_champion_margin,
        )

    async def run(
        self,
        df: pd.DataFrame,
        model_loader: ModelLoader,
        session: AsyncSession,
        trigger: str = "drift",
        product_id: str | None = None,
        n_trials: int = 10,
        output_dir: str = "/tmp/demandsense_models",
    ) -> RetrainingResult:
        """Execute the full retraining pipeline.

        Args:
            df: Latest demand data to train on.
            model_loader: The serving layer's model loader (for champion
                access and hot-reload).
            session: Async DB session for logging the retraining event.
            trigger: Why retraining was triggered (``"drift"`` or
                ``"scheduled"``).
            product_id: Optional product filter.
            n_trials: Number of Optuna hyperparameter search trials.
            output_dir: Directory for model artifacts.

        Returns:
            A :class:`RetrainingResult` with comparison outcome and
            promotion status.
        """
        started_at = datetime.now(UTC)
        old_version = model_loader.version

        logger.info(
            "Starting retraining (trigger=%s, old_version=%s)", trigger, old_version
        )

        # 1. Run the training pipeline (feature engineering, optimization,
        #    training, held-out evaluation, serialisation).
        pipeline_result = self.pipeline.run(
            df,
            product_id=product_id,
            model_type=self.settings.forecast_model_type,
            n_trials=n_trials,
            output_dir=output_dir,
        )

        new_version = f"v{datetime.now(UTC).strftime('%Y%m%d%H%M%S')}"

        # 2. Champion / Challenger comparison (when a champion is available).
        comparison: ComparisonResult | None = None
        promoted = False

        if model_loader.is_ready():
            champion = model_loader.get_model()

            # Load the challenger from the freshly saved artifact.
            if self.settings.forecast_model_type == "lightgbm":
                challenger = LightGBMForecaster.load(pipeline_result.model_path)
            else:
                challenger = ProphetForecaster.load(pipeline_result.model_path)

            # Featurise the full dataset to obtain a holdout window.
            feature_engineer = FeatureEngineer(
                lag_windows=self.settings.lag_windows,
                rolling_windows=self.settings.rolling_windows,
            )
            feature_df = feature_engineer.create_features(df, product_id=product_id)
            feature_names = feature_engineer.get_feature_names()

            # Use the last 15 % of the featurised data as the comparison holdout.
            n = len(feature_df)
            test_df = feature_df.iloc[int(n * 0.85) :]

            comparison = self.champion_challenger.compare(
                champion, challenger, test_df, feature_names
            )
            promoted = comparison.promoted
        else:
            # No champion loaded -- this is the first model, auto-promote.
            promoted = True
            logger.info("No existing champion -- auto-promoting challenger.")

        # 3. Promote the challenger into the serving layer if it won.
        if promoted:
            model_loader.reload(
                pipeline_result.model_path,
                model_type=self.settings.forecast_model_type,
                version=new_version,
            )
            logger.info("Promoted new model: %s", new_version)
        else:
            logger.info("Kept champion: %s", old_version)

        # 4. Persist the retraining event for the audit trail.
        event = RetrainingEvent(
            trigger=trigger,
            old_model_version=old_version or "none",
            new_model_version=new_version,
            old_mae=comparison.champion_metrics.get("mae") if comparison else None,
            new_mae=pipeline_result.validation_metrics.get("mae"),
            promoted=promoted,
            started_at=started_at,
            completed_at=datetime.now(UTC),
        )
        session.add(event)
        await session.flush()

        return RetrainingResult(
            pipeline_result=pipeline_result,
            comparison=comparison,
            promoted=promoted,
            old_version=old_version,
            new_version=new_version,
        )
