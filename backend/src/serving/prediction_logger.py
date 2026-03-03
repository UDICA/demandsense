"""Async database writer for prediction and actual-demand records.

Every prediction the API serves is logged so that — once actuals arrive — the
system can compute accuracy retroactively.  This is the foundation of the
entire drift-detection and monitoring loop.
"""

from __future__ import annotations

from datetime import datetime

from sqlalchemy import select
from sqlalchemy.ext.asyncio import AsyncSession

from src.utils.database import ActualRecord, PredictionRecord
from src.utils.logging import get_logger

logger = get_logger(__name__)


class PredictionLogger:
    """Async database writer for prediction and actual records."""

    async def log_prediction(
        self,
        session: AsyncSession,
        product_id: str,
        prediction_date: datetime,
        forecasts: list[dict[str, object]],
        model_version: str,
    ) -> int:
        """Write prediction records to the database.

        Args:
            session: Active async database session.
            product_id: Product/SKU identifier.
            prediction_date: When the prediction was made.
            forecasts: List of dicts with keys ``date``, ``predicted``,
                ``lower_90``, and ``upper_90``.
            model_version: Version label of the model that produced the
                forecasts.

        Returns:
            Number of records logged.
        """
        records: list[PredictionRecord] = []
        for f in forecasts:
            records.append(
                PredictionRecord(
                    product_id=product_id,
                    prediction_date=prediction_date,
                    forecast_date=f["date"],  # type: ignore[arg-type]
                    predicted_demand=float(f["predicted"]),  # type: ignore[arg-type]
                    lower_bound=float(f["lower_90"]),  # type: ignore[arg-type]
                    upper_bound=float(f["upper_90"]),  # type: ignore[arg-type]
                    model_version=model_version,
                )
            )
        session.add_all(records)
        await session.flush()
        logger.info(
            "Logged %d predictions for product=%s, model=%s",
            len(records),
            product_id,
            model_version,
        )
        return len(records)

    async def log_actuals(
        self,
        session: AsyncSession,
        records: list[dict[str, object]],
    ) -> int:
        """Write actual demand records to the database.

        Deduplicates by ``(product_id, date)`` — existing records are updated
        rather than duplicated.

        Args:
            session: Active async database session.
            records: List of dicts with keys ``product_id``, ``date``, and
                ``actual_demand``.

        Returns:
            Number of records written or updated.
        """
        count = 0
        for r in records:
            stmt = select(ActualRecord).where(
                ActualRecord.product_id == r["product_id"],
                ActualRecord.date == r["date"],
            )
            existing = (await session.execute(stmt)).scalar_one_or_none()
            if existing is None:
                session.add(
                    ActualRecord(
                        product_id=r["product_id"],  # type: ignore[arg-type]
                        date=r["date"],  # type: ignore[arg-type]
                        actual_demand=float(r["actual_demand"]),  # type: ignore[arg-type]
                    )
                )
            else:
                existing.actual_demand = float(r["actual_demand"])  # type: ignore[arg-type]
            count += 1
        await session.flush()
        logger.info("Logged %d actual records", count)
        return count

    async def get_predictions(
        self,
        session: AsyncSession,
        product_id: str | None = None,
        start_date: datetime | None = None,
        end_date: datetime | None = None,
    ) -> list[PredictionRecord]:
        """Query prediction records with optional filters.

        Args:
            session: Active async database session.
            product_id: Filter by product/SKU.
            start_date: Inclusive lower bound on ``forecast_date``.
            end_date: Inclusive upper bound on ``forecast_date``.

        Returns:
            List of matching ``PredictionRecord`` instances ordered by date.
        """
        stmt = select(PredictionRecord)
        if product_id:
            stmt = stmt.where(PredictionRecord.product_id == product_id)
        if start_date:
            stmt = stmt.where(PredictionRecord.forecast_date >= start_date)
        if end_date:
            stmt = stmt.where(PredictionRecord.forecast_date <= end_date)
        stmt = stmt.order_by(PredictionRecord.forecast_date)
        result = await session.execute(stmt)
        return list(result.scalars().all())

    async def get_actuals(
        self,
        session: AsyncSession,
        product_id: str | None = None,
        start_date: datetime | None = None,
        end_date: datetime | None = None,
    ) -> list[ActualRecord]:
        """Query actual-demand records with optional filters.

        Args:
            session: Active async database session.
            product_id: Filter by product/SKU.
            start_date: Inclusive lower bound on ``date``.
            end_date: Inclusive upper bound on ``date``.

        Returns:
            List of matching ``ActualRecord`` instances ordered by date.
        """
        stmt = select(ActualRecord)
        if product_id:
            stmt = stmt.where(ActualRecord.product_id == product_id)
        if start_date:
            stmt = stmt.where(ActualRecord.date >= start_date)
        if end_date:
            stmt = stmt.where(ActualRecord.date <= end_date)
        stmt = stmt.order_by(ActualRecord.date)
        result = await session.execute(stmt)
        return list(result.scalars().all())
