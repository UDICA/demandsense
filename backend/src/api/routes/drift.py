"""Drift detection status and event history endpoints.

Exposes the results of the drift detection engine to the monitoring dashboard
and external consumers.
"""

from __future__ import annotations

from fastapi import APIRouter, HTTPException, Query
from sqlalchemy import desc, func, select

from src.api.schemas import DriftEvent as DriftEventSchema
from src.api.schemas import DriftStatus, SystemStatus
from src.utils.database import DriftEvent as DriftEventModel

router = APIRouter(prefix="/api/v1", tags=["drift"])


@router.get("/drift/status", response_model=DriftStatus)
async def get_drift_status() -> DriftStatus:
    """Return the current drift detection status.

    Derives the overall status from the most recent drift events in the
    database.  If no events exist, the system is considered healthy.
    """
    from src.api.app import get_app_state

    state = get_app_state()
    if state.session_factory is None:
        raise HTTPException(status_code=503, detail="Database not available.")

    async with state.session_factory() as session:
        # Most recent data-drift event.
        data_stmt = (
            select(DriftEventModel)
            .where(DriftEventModel.event_type == "data")
            .order_by(desc(DriftEventModel.detected_at))
            .limit(1)
        )
        data_event = (await session.execute(data_stmt)).scalar_one_or_none()

        # Most recent concept-drift event.
        concept_stmt = (
            select(DriftEventModel)
            .where(DriftEventModel.event_type == "concept")
            .order_by(desc(DriftEventModel.detected_at))
            .limit(1)
        )
        concept_event = (await session.execute(concept_stmt)).scalar_one_or_none()

        # Most recent event of any type — used for last_checked timestamp.
        latest_stmt = select(func.max(DriftEventModel.detected_at))
        last_checked = (await session.execute(latest_stmt)).scalar_one_or_none()

    data_drift_status = _severity_to_status(data_event.severity if data_event else "healthy")
    concept_drift_status = _severity_to_status(
        concept_event.severity if concept_event else "healthy"
    )
    overall = _worst_status(data_drift_status, concept_drift_status)

    return DriftStatus(
        overall_status=overall,
        data_drift_status=data_drift_status,
        concept_drift_status=concept_drift_status,
        last_checked=last_checked,
    )


@router.get("/drift/events", response_model=list[DriftEventSchema])
async def get_drift_events(
    limit: int = Query(default=50, ge=1, le=500),
    offset: int = Query(default=0, ge=0),
) -> list[DriftEventSchema]:
    """Return paginated drift event history, newest first."""
    from src.api.app import get_app_state

    state = get_app_state()
    if state.session_factory is None:
        raise HTTPException(status_code=503, detail="Database not available.")

    async with state.session_factory() as session:
        stmt = (
            select(DriftEventModel)
            .order_by(desc(DriftEventModel.detected_at))
            .offset(offset)
            .limit(limit)
        )
        rows = list((await session.execute(stmt)).scalars().all())

    return [
        DriftEventSchema(
            id=row.id,
            event_type=row.event_type,
            severity=row.severity,
            details=row.details,
            detected_at=row.detected_at,
        )
        for row in rows
    ]


def _severity_to_status(severity: str) -> SystemStatus:
    """Map a drift event severity string to a :class:`SystemStatus`."""
    mapping = {
        "healthy": SystemStatus.healthy,
        "warning": SystemStatus.warning,
        "critical": SystemStatus.critical,
    }
    return mapping.get(severity, SystemStatus.healthy)


def _worst_status(a: SystemStatus, b: SystemStatus) -> SystemStatus:
    """Return the more severe of two system statuses."""
    order = [SystemStatus.healthy, SystemStatus.warning, SystemStatus.critical]
    return max(a, b, key=lambda s: order.index(s))
