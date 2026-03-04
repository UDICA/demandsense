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
async def trigger_drift_check(
    data_path: str = Query(
        default="/app/sample-data/demand_history.csv",
        description="Path to the training data CSV (used for reference distributions).",
    ),
) -> dict:
    """Run an on-demand drift detection check.

    Pulls recent predictions and actuals, runs the concept drift detector,
    and optionally runs data drift detection by comparing reference feature
    distributions from the training data against recent actuals.

    In production this is performed by a Kubernetes CronJob; this endpoint
    enables manual checks and local development testing.
    """
    import os
    from datetime import datetime, timedelta, timezone

    import numpy as np
    import pandas as pd
    from sqlalchemy import select as sa_select

    from src.api.app import get_app_state
    from src.config import get_settings
    from src.drift.monitor import DriftMonitor
    from src.forecasting.features import FeatureEngineer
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

        # Build matching arrays for concept drift.
        actual_lookup: dict[tuple, float] = {}
        for a in acts:
            actual_lookup[(a.product_id, str(a.date)[:10])] = a.actual_demand

        matched_pred: list[float] = []
        matched_actual: list[float] = []
        for p in preds:
            key = (p.product_id, str(p.forecast_date)[:10])
            if key in actual_lookup:
                matched_pred.append(p.predicted_demand)
                matched_actual.append(actual_lookup[key])

        # Data drift: compare reference feature distributions from training
        # data against features derived from recent actuals.
        reference_features: dict[str, np.ndarray] | None = None
        current_features: dict[str, np.ndarray] | None = None

        if os.path.exists(data_path) and acts:
            try:
                df = pd.read_csv(data_path, parse_dates=["date"])
                fe = FeatureEngineer(
                    lag_windows=settings.lag_windows,
                    rolling_windows=settings.rolling_windows,
                )
                ref_df = fe.create_features(df)
                feature_names = fe.get_feature_names()

                # Reference: features from first 70% of training data.
                n = len(ref_df)
                ref_slice = ref_df.iloc[: int(n * 0.7)]

                # Current: build features from recent actuals.
                actuals_df = pd.DataFrame([
                    {
                        "date": pd.Timestamp(a.date),
                        "product_id": a.product_id,
                        "demand": a.actual_demand,
                    }
                    for a in acts
                ])
                # Need enough rows to compute lag/rolling features.
                if len(actuals_df) >= 30:
                    cur_df = fe.create_features(actuals_df)
                    # Extract feature arrays for each feature present in both.
                    reference_features = {}
                    current_features = {}
                    for fname in feature_names:
                        if fname in ref_slice.columns and fname in cur_df.columns:
                            ref_vals = ref_slice[fname].dropna().values
                            cur_vals = cur_df[fname].dropna().values
                            if len(ref_vals) > 0 and len(cur_vals) > 0:
                                reference_features[fname] = ref_vals
                                current_features[fname] = cur_vals
            except Exception as exc:
                # Data drift is best-effort; don't fail the whole check.
                import logging
                logging.getLogger(__name__).warning(
                    "Data drift check skipped: %s", exc
                )

        if not matched_pred and reference_features is None:
            return {"status": "skipped", "reason": "No matched prediction-actual pairs found."}

        result = monitor.run_full_check(
            reference_features=reference_features,
            current_features=current_features,
            predictions=np.array(matched_pred) if matched_pred else None,
            actuals=np.array(matched_actual) if matched_actual else None,
        )
        await monitor.persist_result(session, result)
        await session.commit()

    response: dict = {
        "status": result.overall_status,
        "concept_drift": result.concept_drift.status if result.concept_drift else None,
        "data_drift": result.data_drift.overall_status if result.data_drift else None,
    }
    if result.data_drift and result.data_drift.feature_results:
        response["data_drift_features"] = [
            {
                "feature": r.feature,
                "psi": round(r.psi, 4),
                "ks_p_value": round(r.ks_p_value, 4),
                "js_divergence": round(r.js_divergence, 4),
                "status": r.status,
            }
            for r in result.data_drift.feature_results
        ]
    return response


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
