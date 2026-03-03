"""Drift response handler — decides what action to take after a drift check.

Maps drift severity to operational actions:

- **healthy** -> no action needed.
- **warning** -> log the event, but don't retrain yet (could be temporary).
- **critical** -> check the cooldown window and, if clear, trigger retraining.

A configurable cooldown period prevents the system from entering a panic
retraining loop during periods of temporary volatility.
"""

from datetime import UTC, datetime, timedelta
from enum import Enum

from sqlalchemy import func, select
from sqlalchemy.ext.asyncio import AsyncSession

from src.drift.monitor import MonitorResult
from src.utils.database import RetrainingEvent
from src.utils.logging import get_logger

logger = get_logger(__name__)


class ResponseAction(str, Enum):
    """Possible actions the system can take in response to a drift check."""

    none = "none"
    log_warning = "log_warning"
    trigger_retrain = "trigger_retrain"
    cooldown_active = "cooldown_active"


class DriftResponseHandler:
    """Decides what action to take based on drift detection results.

    Decision matrix:
        healthy  -> :attr:`ResponseAction.none`
        warning  -> :attr:`ResponseAction.log_warning`
        critical -> check cooldown
            cooldown active   -> :attr:`ResponseAction.cooldown_active`
            cooldown expired  -> :attr:`ResponseAction.trigger_retrain`

    Args:
        cooldown_hours: Minimum number of hours between retraining attempts.
    """

    def __init__(self, cooldown_hours: int = 24) -> None:
        self.cooldown_hours = cooldown_hours

    async def handle(
        self, session: AsyncSession, result: MonitorResult
    ) -> ResponseAction:
        """Determine and return the appropriate action for the drift result.

        Args:
            session: Active async database session for querying recent
                retraining events.
            result: The combined drift monitoring result.

        Returns:
            The ``ResponseAction`` that the system should execute.
        """
        if result.overall_status == "healthy":
            return ResponseAction.none

        if result.overall_status == "warning":
            logger.warning(
                "Drift warning detected — status=%s", result.overall_status
            )
            return ResponseAction.log_warning

        # Critical drift — check cooldown before triggering a retrain.
        if await self._is_in_cooldown(session):
            logger.info(
                "Drift is critical but retraining cooldown is active "
                "(window=%dh).",
                self.cooldown_hours,
            )
            return ResponseAction.cooldown_active

        logger.warning("Critical drift detected — triggering retraining.")
        return ResponseAction.trigger_retrain

    async def _is_in_cooldown(self, session: AsyncSession) -> bool:
        """Check if a retraining event occurred within the cooldown window.

        Args:
            session: Active async database session.

        Returns:
            ``True`` if at least one retraining event exists within the
            last ``cooldown_hours`` hours.
        """
        cutoff = datetime.now(UTC) - timedelta(hours=self.cooldown_hours)
        stmt = (
            select(func.count())
            .select_from(RetrainingEvent)
            .where(RetrainingEvent.started_at >= cutoff)
        )
        result = await session.execute(stmt)
        count = result.scalar() or 0
        return count > 0
