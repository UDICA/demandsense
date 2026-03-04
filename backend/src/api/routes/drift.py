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


@router.post("/drift/check")
async def trigger_drift_check() -> dict:
    """Run an on-demand drift detection check.

    Pulls recent predictions and actuals, runs the concept drift detector,
    persists results, and returns the outcome.  In production this is
    performed by a Kubernetes CronJob; this endpoint enables manual checks
    and local development testing.
    """
    from datetime import datetime, timedelta, timezone

    import numpy as np
    from sqlalchemy import select as sa_select

    from src.api.app import get_app_state
    from src.config import get_settings
    from src.drift.monitor import DriftMonitor
    from src.utils.database import ActualRecord, PredictionRecord

    state = get_app_state()
    if state.session_factory is None:
        raise HTTPException(status_code=503, detail="Database not available.")

    settings = get_settings()
    monitor = DriftMonitor(settings)
    cutoff = datetime.now(timezone.utc) - timedelta(days=30)

    async with state.session_factory() as session:
        preds = list(
            (await session.execute(
                sa_select(PredictionRecord).where(PredictionRecord.forecast_date >= cutoff)
            )).scalars().all()
        )
        acts = list(
            (await session.execute(
                sa_select(ActualRecord).where(ActualRecord.date >= cutoff)
            )).scalars().all()
        )

        # Build matching arrays.
        actual_lookup: dict[tuple, float] = {}
        for a in acts:
            actual_lookup[(a.product_id, str(a.date)[:10])] = a.actual_demand

        matched_pred = []
        matched_actual = []
        for p in preds:
            key = (p.product_id, str(p.forecast_date)[:10])
            if key in actual_lookup:
                matched_pred.append(p.predicted_demand)
                matched_actual.append(actual_lookup[key])

        if not matched_pred:
            return {"status": "skipped", "reason": "No matched prediction-actual pairs found."}

        result = monitor.run_full_check(
            predictions=np.array(matched_pred),
            actuals=np.array(matched_actual),
        )
        await monitor.persist_result(session, result)
        await session.commit()

    return {
        "status": result.overall_status,
        "concept_drift": result.concept_drift.status if result.concept_drift else None,
        "data_drift": result.data_drift.overall_status if result.data_drift else None,
    }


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
