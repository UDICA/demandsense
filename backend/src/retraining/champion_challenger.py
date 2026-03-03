"""Champion vs challenger model comparison.

When the retraining pipeline produces a new model, it must prove that it
outperforms the current production model before being promoted.  This module
evaluates both models on the same holdout data window and makes the promotion
decision based on a configurable improvement margin.

The margin requirement prevents retraining regressions -- a common failure
mode where a newly trained model is slightly worse than the incumbent but gets
deployed anyway because nobody checked.
"""

from __future__ import annotations

from dataclasses import dataclass

import pandas as pd

from src.forecasting.base import BaseForecaster
from src.forecasting.evaluation import compare_models, evaluate_forecast
from src.utils.logging import get_logger

logger = get_logger(__name__)


@dataclass
class ComparisonResult:
    """Outcome of a champion vs challenger model comparison.

    Attributes:
        winner: Which model won (``"challenger"``, ``"champion"``, or ``"tie"``).
        champion_metrics: Evaluation metrics for the current production model.
        challenger_metrics: Evaluation metrics for the newly trained candidate.
        improvement: Fractional improvement (positive means the challenger is
            better).  For example, 0.12 means 12 % lower error.
        metric_used: The metric that was used for the comparison decision.
        promoted: ``True`` if the challenger was promoted to production.
    """

    winner: str
    champion_metrics: dict[str, float]
    challenger_metrics: dict[str, float]
    improvement: float
    metric_used: str
    promoted: bool


class ChampionChallenger:
    """Compares a new (challenger) model against the current (champion) model.

    Both models are evaluated on the same holdout data window.  The challenger
    must outperform by a configurable margin to be promoted -- this prevents
    retraining regressions where a slightly worse model replaces a good one
    simply because the retraining pipeline ran.

    Args:
        margin: Required fractional improvement for the challenger to win.
            ``0.05`` means the challenger must have at least 5 % lower error.
        metric: Which evaluation metric to compare on (lower is better).
    """

    def __init__(self, margin: float = 0.05, metric: str = "mae") -> None:
        self.margin = margin
        self.metric = metric

    def compare(
        self,
        champion: BaseForecaster,
        challenger: BaseForecaster,
        test_df: pd.DataFrame,
        feature_names: list[str],
        target: str = "demand",
    ) -> ComparisonResult:
        """Run both models on *test_df* and determine the winner.

        Args:
            champion: Current production model.
            challenger: Newly trained candidate model.
            test_df: Holdout data (already featurised) for evaluation.
            feature_names: Feature column names expected by both models.
            target: Target column name in *test_df*.

        Returns:
            A :class:`ComparisonResult` with the winner, metrics, and
            promotion decision.
        """
        actual = test_df[target].values

        # Evaluate champion on holdout.
        champ_pred = champion.predict(test_df, feature_names)
        champ_metrics = evaluate_forecast(
            actual, champ_pred.predicted, champ_pred.lower_bound, champ_pred.upper_bound
        )

        # Evaluate challenger on the same holdout.
        chall_pred = challenger.predict(test_df, feature_names)
        chall_metrics = evaluate_forecast(
            actual, chall_pred.predicted, chall_pred.lower_bound, chall_pred.upper_bound
        )

        # Determine winner using the configured metric and margin.
        winner = compare_models(champ_metrics, chall_metrics, self.metric, self.margin)

        # Fractional improvement: positive means challenger is better.
        champ_val = champ_metrics[self.metric]
        chall_val = chall_metrics[self.metric]
        improvement = (champ_val - chall_val) / champ_val if champ_val > 0 else 0.0

        promoted = winner == "challenger"

        logger.info(
            "Champion vs Challenger: champion_%s=%.4f, challenger_%s=%.4f, "
            "improvement=%.2f%%, winner=%s, promoted=%s",
            self.metric,
            champ_val,
            self.metric,
            chall_val,
            improvement * 100,
            winner,
            promoted,
        )

        return ComparisonResult(
            winner=winner,
            champion_metrics=champ_metrics,
            challenger_metrics=chall_metrics,
            improvement=improvement,
            metric_used=self.metric,
            promoted=promoted,
        )
