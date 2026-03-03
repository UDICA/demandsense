"""Drift monitoring orchestrator.

Combines data drift detection (feature distribution shift) and concept drift
detection (error pattern shift) into a single monitoring pass.  Results are
persisted to the database so the API and dashboard can surface them.
"""

from dataclasses import dataclass
from typing import Any

import numpy as np
from sqlalchemy.ext.asyncio import AsyncSession

from src.config import Settings
from src.drift.concept_drift import ConceptDriftDetector, ConceptDriftResult
from src.drift.data_drift import DataDriftDetector, DataDriftResult
from src.utils.database import DriftEvent as DriftEventDB
from src.utils.logging import get_logger

logger = get_logger(__name__)


@dataclass
class MonitorResult:
    """Combined result from all drift checks."""

    overall_status: str  # "healthy", "warning", "critical"
    data_drift: DataDriftResult | None = None
    concept_drift: ConceptDriftResult | None = None


class DriftMonitor:
    """Orchestrates data drift and concept drift detection.

    Pulls reference distributions and recent data, runs both detectors,
    combines results into an overall assessment, and persists the outcome.

    Args:
        settings: Application settings with drift detection thresholds.
    """

    def __init__(self, settings: Settings) -> None:
        self.data_detector = DataDriftDetector(
            psi_threshold=settings.drift_psi_threshold,
            ks_threshold=settings.drift_ks_threshold,
            js_threshold=settings.drift_js_threshold,
        )
        self.concept_detector = ConceptDriftDetector(
            adwin_delta=settings.drift_adwin_delta,
            ph_delta=settings.drift_page_hinkley_delta,
            ph_threshold=settings.drift_page_hinkley_threshold,
            ph_alpha=settings.drift_page_hinkley_alpha,
        )

    def run_data_drift_check(
        self,
        reference_features: dict[str, np.ndarray],
        current_features: dict[str, np.ndarray],
    ) -> DataDriftResult:
        """Run data drift detection on feature distributions.

        Args:
            reference_features: Feature distributions from training time.
            current_features: Feature distributions from recent data.

        Returns:
            A ``DataDriftResult`` with per-feature and overall status.
        """
        return self.data_detector.check_drift(reference_features, current_features)

    def run_concept_drift_check(
        self,
        predictions: np.ndarray,
        actuals: np.ndarray,
        baseline_errors: np.ndarray | None = None,
    ) -> ConceptDriftResult:
        """Run concept drift detection on the error stream.

        Args:
            predictions: Recent model predictions.
            actuals: Corresponding actual demand values.
            baseline_errors: Error distribution from deployment time.

        Returns:
            A ``ConceptDriftResult`` with the combined assessment.
        """
        return self.concept_detector.check_concept_drift(
            predictions, actuals, baseline_errors
        )

    def run_full_check(
        self,
        reference_features: dict[str, np.ndarray] | None = None,
        current_features: dict[str, np.ndarray] | None = None,
        predictions: np.ndarray | None = None,
        actuals: np.ndarray | None = None,
        baseline_errors: np.ndarray | None = None,
    ) -> MonitorResult:
        """Run all available drift checks and combine results.

        Either data drift inputs, concept drift inputs, or both can be
        provided.  Checks are skipped when the corresponding inputs are
        ``None``.

        Args:
            reference_features: Feature distributions from training time.
            current_features: Feature distributions from recent data.
            predictions: Recent model predictions.
            actuals: Corresponding actual demand values.
            baseline_errors: Error distribution from deployment time.

        Returns:
            ``MonitorResult`` whose ``overall_status`` is the worst status
            across all performed checks.
        """
        data_result: DataDriftResult | None = None
        concept_result: ConceptDriftResult | None = None

        if reference_features and current_features:
            data_result = self.run_data_drift_check(
                reference_features, current_features
            )

        if predictions is not None and actuals is not None and len(predictions) > 0:
            concept_result = self.run_concept_drift_check(
                predictions, actuals, baseline_errors
            )

        # Overall: worst of both.
        statuses: list[str] = []
        if data_result:
            statuses.append(data_result.overall_status)
        if concept_result:
            statuses.append(concept_result.status)

        if "critical" in statuses:
            overall = "critical"
        elif "warning" in statuses:
            overall = "warning"
        else:
            overall = "healthy"

        return MonitorResult(
            overall_status=overall,
            data_drift=data_result,
            concept_drift=concept_result,
        )

    async def persist_result(
        self, session: AsyncSession, result: MonitorResult
    ) -> None:
        """Write drift check results to the database.

        Creates one ``DriftEvent`` row per drift type (data / concept) that
        was evaluated.  Events with status ``"healthy"`` are also persisted
        so the timeline is continuous.

        Args:
            session: Active async database session (caller is responsible
                for committing the transaction).
            result: The combined monitor result to persist.
        """
        if result.data_drift:
            details: dict[str, Any] = {
                "features": [
                    {
                        "feature": r.feature,
                        "psi": r.psi,
                        "ks_p": r.ks_p_value,
                        "js": r.js_divergence,
                        "status": r.status,
                    }
                    for r in result.data_drift.feature_results
                ]
            }
            event = DriftEventDB(
                event_type="data",
                severity=result.data_drift.overall_status,
                details=details,
            )
            session.add(event)

        if result.concept_drift:
            event = DriftEventDB(
                event_type="concept",
                severity=result.concept_drift.status,
                details=result.concept_drift.details,
            )
            session.add(event)

        await session.flush()
