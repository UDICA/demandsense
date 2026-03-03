"""Actuals ingestion endpoint.

Receives observed demand values and stores them for retroactive accuracy
evaluation.  Without actuals, there is no monitoring, no drift detection, and
no automated retraining — this endpoint is the cornerstone of the feedback
loop.
"""

from __future__ import annotations

from fastapi import APIRouter, HTTPException

from src.api.schemas import ActualsRequest, ActualsResponse

router = APIRouter(prefix="/api/v1", tags=["actuals"])


@router.post("/actuals", response_model=ActualsResponse)
async def ingest_actuals(request: ActualsRequest) -> ActualsResponse:
    """Store actual demand values for retroactive accuracy evaluation.

    Deduplicates by ``(product_id, date)`` — submitting the same date twice
    updates the existing record rather than creating a duplicate.
    """
    from src.api.app import get_app_state

    state = get_app_state()

    if state.session_factory is None:
        raise HTTPException(status_code=503, detail="Database not available.")

    records = [
        {
            "product_id": r.product_id,
            "date": r.date,
            "actual_demand": r.actual_demand,
        }
        for r in request.records
    ]

    async with state.session_factory() as session:
        count = await state.prediction_logger.log_actuals(session, records)
        await session.commit()

    return ActualsResponse(
        ingested=count,
        message=f"Ingested {count} records.",
    )
