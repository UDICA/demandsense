"""Forecast quality metrics endpoints.

Computes rolling accuracy metrics (MAE, MAPE, RMSE, prediction interval
coverage) by joining logged predictions against ingested actuals.  These
metrics feed the monitoring dashboard and drift detection engine.
"""

from __future__ import annotations

from datetime import datetime, timedelta
from typing import Any

import numpy as np
from fastapi import APIRouter, HTTPException, Query
from sqlalchemy import select

from src.api.schemas import MetricsSummary
from src.forecasting.evaluation import (
    compute_coverage,
    compute_mae,
    compute_mape,
    compute_rmse,
)
from src.utils.database import ActualRecord, PredictionRecord

router = APIRouter(prefix="/api/v1", tags=["metrics"])


@router.get("/metrics", response_model=MetricsSummary)
async def get_metrics(
    days: int = Query(default=30, ge=1, le=365, description="Look-back window in days"),
    product_id: str | None = Query(default=None, description="Optional product filter"),
) -> MetricsSummary:
    """Return rolling forecast quality metrics over the last *days* days.

    Joins predictions against actuals on ``(product_id, forecast_date)`` and
    computes MAE, MAPE, RMSE, and 90 % prediction interval coverage.
    """
    from src.api.app import get_app_state

    state = get_app_state()
    if state.session_factory is None:
        raise HTTPException(status_code=503, detail="Database not available.")

    cutoff = datetime.now() - timedelta(days=days)

    async with state.session_factory() as session:
        # Fetch predictions.
        pred_stmt = select(PredictionRecord).where(
            PredictionRecord.forecast_date >= cutoff,
        )
        if product_id:
            pred_stmt = pred_stmt.where(PredictionRecord.product_id == product_id)
        preds = list((await session.execute(pred_stmt)).scalars().all())

        # Fetch actuals.
        act_stmt = select(ActualRecord).where(ActualRecord.date >= cutoff)
        if product_id:
            act_stmt = act_stmt.where(ActualRecord.product_id == product_id)
        acts = list((await session.execute(act_stmt)).scalars().all())

    if not preds or not acts:
        return MetricsSummary(
            period_start=cutoff,
            period_end=datetime.now(),
            num_predictions=len(preds),
            num_actuals=len(acts),
        )

    # Build lookup: (product_id, date_str) -> actual_demand.
    actual_lookup: dict[tuple[str, str], float] = {}
    for a in acts:
        date_key = str(a.date)[:10]
        actual_lookup[(a.product_id, date_key)] = a.actual_demand

    # Match predictions with actuals.
    matched_actual: list[float] = []
    matched_predicted: list[float] = []
    matched_lower: list[float] = []
    matched_upper: list[float] = []

    for p in preds:
        date_key = str(p.forecast_date)[:10]
        key = (p.product_id, date_key)
        if key in actual_lookup:
            matched_actual.append(actual_lookup[key])
            matched_predicted.append(p.predicted_demand)
            lower = p.lower_bound if p.lower_bound is not None else p.predicted_demand
            upper = p.upper_bound if p.upper_bound is not None else p.predicted_demand
            matched_lower.append(lower)
            matched_upper.append(upper)

    if not matched_actual:
        return MetricsSummary(
            period_start=cutoff,
            period_end=datetime.now(),
            num_predictions=len(preds),
            num_actuals=len(acts),
        )

    actual_arr = np.array(matched_actual)
    pred_arr = np.array(matched_predicted)
    lower_arr = np.array(matched_lower)
    upper_arr = np.array(matched_upper)

    return MetricsSummary(
        period_start=cutoff,
        period_end=datetime.now(),
        mae=round(compute_mae(actual_arr, pred_arr), 4),
        mape=round(compute_mape(actual_arr, pred_arr), 4),
        rmse=round(compute_rmse(actual_arr, pred_arr), 4),
        coverage_90=round(compute_coverage(actual_arr, lower_arr, upper_arr), 4),
        num_predictions=len(preds),
        num_actuals=len(acts),
    )


@router.get("/metrics/history")
async def get_metrics_history(
    days: int = Query(default=90, ge=1, le=365),
    product_id: str | None = Query(default=None),
) -> list[dict[str, Any]]:
    """Return daily aggregated metrics over the requested time window.

    Each entry in the list represents one day and contains the same metrics
    as ``/metrics`` but scoped to that single day.
    """
    from src.api.app import get_app_state

    state = get_app_state()
    if state.session_factory is None:
        raise HTTPException(status_code=503, detail="Database not available.")

    cutoff = datetime.now() - timedelta(days=days)

    async with state.session_factory() as session:
        pred_stmt = select(PredictionRecord).where(
            PredictionRecord.forecast_date >= cutoff,
        )
        if product_id:
            pred_stmt = pred_stmt.where(PredictionRecord.product_id == product_id)
        preds = list((await session.execute(pred_stmt)).scalars().all())

        act_stmt = select(ActualRecord).where(ActualRecord.date >= cutoff)
        if product_id:
            act_stmt = act_stmt.where(ActualRecord.product_id == product_id)
        acts = list((await session.execute(act_stmt)).scalars().all())

    # Build daily actual lookup.
    actual_lookup: dict[tuple[str, str], float] = {}
    for a in acts:
        date_key = str(a.date)[:10]
        actual_lookup[(a.product_id, date_key)] = a.actual_demand

    # Group predictions by date.
    daily_groups: dict[str, list[tuple[float, float, float, float]]] = {}
    for p in preds:
        date_key = str(p.forecast_date)[:10]
        key = (p.product_id, date_key)
        if key in actual_lookup:
            if date_key not in daily_groups:
                daily_groups[date_key] = []
            lower = p.lower_bound if p.lower_bound is not None else p.predicted_demand
            upper = p.upper_bound if p.upper_bound is not None else p.predicted_demand
            daily_groups[date_key].append(
                (actual_lookup[key], p.predicted_demand, lower, upper)
            )

    history: list[dict[str, Any]] = []
    for date_str in sorted(daily_groups):
        rows = daily_groups[date_str]
        actuals = np.array([r[0] for r in rows])
        predicted = np.array([r[1] for r in rows])
        lowers = np.array([r[2] for r in rows])
        uppers = np.array([r[3] for r in rows])

        history.append({
            "period_start": date_str,
            "period_end": date_str,
            "mae": round(compute_mae(actuals, predicted), 4),
            "mape": round(compute_mape(actuals, predicted), 4),
            "rmse": round(compute_rmse(actuals, predicted), 4),
            "coverage_90": round(compute_coverage(actuals, lowers, uppers), 4),
            "num_predictions": len(rows),
            "num_actuals": len(rows),
        })

    return history
