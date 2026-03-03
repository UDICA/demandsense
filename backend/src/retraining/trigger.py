"""Retraining trigger logic.

Decides whether retraining should be initiated based on drift severity and
enforces a cooldown period to prevent the system from entering a panic
retraining loop during periods of temporary volatility.
"""

from datetime import UTC, datetime, timedelta

from sqlalchemy import func, select
from sqlalchemy.ext.asyncio import AsyncSession

from src.utils.database import RetrainingEvent
from src.utils.logging import get_logger

logger = get_logger(__name__)


class RetrainingTrigger:
    """Decides whether retraining should be triggered based on drift results.

    Only critical drift warrants a full retraining cycle.  Warning-level drift
    is logged but does not initiate retraining -- transient noise should not
    cause unnecessary compute spend.

    A configurable cooldown window prevents repeated retraining attempts when
    drift persists across consecutive monitoring runs.

    Args:
        cooldown_hours: Minimum hours between retraining attempts.
    """

    def __init__(self, cooldown_hours: int = 24) -> None:
        self.cooldown_hours = cooldown_hours

    def should_retrain(self, drift_status: str) -> bool:
        """Return ``True`` if drift status warrants retraining.

        Only ``"critical"`` drift triggers retraining.  Warning is logged but
        does not initiate a retrain cycle.

        Args:
            drift_status: Overall drift status from the monitor
                (``"healthy"``, ``"warning"``, or ``"critical"``).

        Returns:
            Whether the severity is high enough to justify retraining.
        """
        return drift_status == "critical"

    async def check_cooldown(self, session: AsyncSession) -> bool:
        """Return ``True`` if the cooldown period has elapsed since last retrain.

        If no previous retraining event exists, cooldown is considered elapsed
        (the system has never retrained, so there is nothing to wait for).

        Args:
            session: Active async database session.

        Returns:
            ``True`` when retraining is allowed (no recent event within the
            cooldown window), ``False`` otherwise.
        """
        cutoff = datetime.now(UTC) - timedelta(hours=self.cooldown_hours)
        stmt = (
            select(func.count())
            .select_from(RetrainingEvent)
            .where(RetrainingEvent.started_at >= cutoff)
        )
        result = await session.execute(stmt)
        count = result.scalar() or 0
        return count == 0  # True if no recent retraining

    async def can_retrain(self, session: AsyncSession, drift_status: str) -> bool:
        """Check both drift severity and cooldown before allowing retraining.

        This is the primary entry point -- callers should use this method
        rather than combining :meth:`should_retrain` and :meth:`check_cooldown`
        manually.

        Args:
            session: Active async database session.
            drift_status: Overall drift status from the monitor.

        Returns:
            ``True`` only when drift is critical **and** the cooldown period
            has elapsed.
        """
        if not self.should_retrain(drift_status):
            logger.debug(
                "Drift status '%s' does not warrant retraining.", drift_status
            )
            return False

        cooldown_ok = await self.check_cooldown(session)
        if not cooldown_ok:
            logger.info(
                "Retraining cooldown active (window=%dh). Skipping.",
                self.cooldown_hours,
            )
        return cooldown_ok
