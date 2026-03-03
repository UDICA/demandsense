"""Async database layer backed by SQLAlchemy 2.0.

Provides engine/session factories, the ORM base class, and all table models
used to track predictions, actuals, drift events, and retraining history.
"""

from collections.abc import AsyncGenerator
from datetime import UTC, datetime
from typing import Any

from sqlalchemy import JSON, Boolean, DateTime, Float, Integer, String, func
from sqlalchemy.ext.asyncio import (
    AsyncEngine,
    AsyncSession,
    async_sessionmaker,
    create_async_engine,
)
from sqlalchemy.orm import DeclarativeBase, Mapped, mapped_column

from src.utils.logging import get_logger

logger = get_logger(__name__)


# ── ORM Base ────────────────────────────────────────────────────────────────


class Base(DeclarativeBase):
    """Declarative base for all ORM models."""


# ── Table Models ────────────────────────────────────────────────────────────


class PredictionRecord(Base):
    """Logged forecast so it can later be compared against actuals."""

    __tablename__ = "prediction_records"

    id: Mapped[int] = mapped_column(Integer, primary_key=True, autoincrement=True)
    product_id: Mapped[str] = mapped_column(String(64), index=True, nullable=False)
    prediction_date: Mapped[datetime] = mapped_column(
        DateTime(timezone=True), nullable=False, doc="When the prediction was made."
    )
    forecast_date: Mapped[datetime] = mapped_column(
        DateTime(timezone=True), nullable=False, doc="The date being forecasted."
    )
    predicted_demand: Mapped[float] = mapped_column(Float, nullable=False)
    lower_bound: Mapped[float] = mapped_column(Float, nullable=True)
    upper_bound: Mapped[float] = mapped_column(Float, nullable=True)
    model_version: Mapped[str] = mapped_column(String(128), nullable=False)
    created_at: Mapped[datetime] = mapped_column(
        DateTime(timezone=True), server_default=func.now(), nullable=False
    )


class ActualRecord(Base):
    """Observed demand values fed back into the system for monitoring."""

    __tablename__ = "actual_records"

    id: Mapped[int] = mapped_column(Integer, primary_key=True, autoincrement=True)
    product_id: Mapped[str] = mapped_column(String(64), index=True, nullable=False)
    date: Mapped[datetime] = mapped_column(DateTime(timezone=True), nullable=False)
    actual_demand: Mapped[float] = mapped_column(Float, nullable=False)
    created_at: Mapped[datetime] = mapped_column(
        DateTime(timezone=True), server_default=func.now(), nullable=False
    )


class DriftEvent(Base):
    """Record of a detected drift occurrence."""

    __tablename__ = "drift_events"

    id: Mapped[int] = mapped_column(Integer, primary_key=True, autoincrement=True)
    event_type: Mapped[str] = mapped_column(
        String(16), nullable=False, doc="'data' or 'concept'."
    )
    severity: Mapped[str] = mapped_column(
        String(16), nullable=False, doc="'healthy', 'warning', or 'critical'."
    )
    details: Mapped[dict[str, Any]] = mapped_column(JSON, nullable=True)
    detected_at: Mapped[datetime] = mapped_column(
        DateTime(timezone=True),
        default=lambda: datetime.now(UTC),
        nullable=False,
    )


class RetrainingEvent(Base):
    """Audit trail for every retraining attempt and its outcome."""

    __tablename__ = "retraining_events"

    id: Mapped[int] = mapped_column(Integer, primary_key=True, autoincrement=True)
    trigger: Mapped[str] = mapped_column(
        String(16), nullable=False, doc="'drift' or 'scheduled'."
    )
    old_model_version: Mapped[str] = mapped_column(String(128), nullable=True)
    new_model_version: Mapped[str] = mapped_column(String(128), nullable=True)
    old_mae: Mapped[float] = mapped_column(Float, nullable=True)
    new_mae: Mapped[float] = mapped_column(Float, nullable=True)
    promoted: Mapped[bool] = mapped_column(Boolean, nullable=False, default=False)
    started_at: Mapped[datetime] = mapped_column(
        DateTime(timezone=True),
        default=lambda: datetime.now(UTC),
        nullable=False,
    )
    completed_at: Mapped[datetime] = mapped_column(DateTime(timezone=True), nullable=True)


# ── Engine / Session Helpers ────────────────────────────────────────────────


def get_engine(database_url: str) -> AsyncEngine:
    """Create an async engine for the given database URL.

    Args:
        database_url: SQLAlchemy-style connection string.  For SQLite use
            ``sqlite+aiosqlite:///path``.

    Returns:
        An ``AsyncEngine`` instance.
    """
    # SQLite doesn't support pool_size / max_overflow the same way.
    connect_args: dict[str, Any] = {}
    kwargs: dict[str, Any] = {"echo": False}

    if database_url.startswith("sqlite"):
        connect_args["check_same_thread"] = False
    else:
        kwargs["pool_size"] = 5
        kwargs["max_overflow"] = 10

    return create_async_engine(database_url, connect_args=connect_args, **kwargs)


def get_session_factory(engine: AsyncEngine) -> async_sessionmaker[AsyncSession]:
    """Return a session factory bound to *engine*.

    Args:
        engine: The async engine to bind sessions to.

    Returns:
        An ``async_sessionmaker`` that produces ``AsyncSession`` instances.
    """
    return async_sessionmaker(engine, class_=AsyncSession, expire_on_commit=False)


async def get_db_session(
    factory: async_sessionmaker[AsyncSession],
) -> AsyncGenerator[AsyncSession, None]:
    """Yield an async session and ensure it is closed afterwards.

    Intended for use as a FastAPI dependency.

    Args:
        factory: Session factory obtained from :func:`get_session_factory`.

    Yields:
        An ``AsyncSession``.
    """
    async with factory() as session:
        try:
            yield session
            await session.commit()
        except Exception:
            await session.rollback()
            raise


async def init_db(engine: AsyncEngine) -> None:
    """Create all tables defined by :class:`Base` metadata.

    Safe to call repeatedly — tables that already exist are skipped.

    Args:
        engine: The async engine connected to the target database.
    """
    async with engine.begin() as conn:
        await conn.run_sync(Base.metadata.create_all)
    logger.info("Database tables created (or already present).")
