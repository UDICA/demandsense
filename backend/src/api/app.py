"""FastAPI application factory and shared application state.

The :func:`create_app` factory wires up the lifespan (startup/shutdown),
CORS middleware, and all route modules.  The :class:`AppState` singleton
gives every route handler access to the model loader, prediction logger,
and database session factory without requiring dependency injection
gymnastics.
"""

from __future__ import annotations

from collections.abc import AsyncIterator
from contextlib import asynccontextmanager
from dataclasses import dataclass, field

from fastapi import FastAPI
from fastapi.middleware.cors import CORSMiddleware
from sqlalchemy.ext.asyncio import AsyncEngine, AsyncSession, async_sessionmaker

from src.config import get_settings
from src.serving.model_loader import ModelLoader
from src.serving.prediction_logger import PredictionLogger
from src.utils.database import get_engine, get_session_factory, init_db
from src.utils.logging import get_logger, setup_logging

logger = get_logger(__name__)


# ── Shared application state ────────────────────────────────────────────────


@dataclass
class AppState:
    """Centralised state accessible from every route handler.

    Attributes:
        model_loader: Thread-safe model lifecycle manager.
        prediction_logger: Async DB writer for predictions and actuals.
        session_factory: Async session factory for database access.
        engine: Async database engine (held for shutdown disposal).
    """

    model_loader: ModelLoader = field(default_factory=ModelLoader)
    prediction_logger: PredictionLogger = field(default_factory=PredictionLogger)
    session_factory: async_sessionmaker[AsyncSession] | None = None
    engine: AsyncEngine | None = None


_app_state: AppState | None = None


def get_app_state() -> AppState:
    """Return the current application state singleton.

    Raises:
        RuntimeError: If the application has not been initialised yet.
    """
    if _app_state is None:
        raise RuntimeError("Application not initialised. Lifespan has not started.")
    return _app_state


def set_app_state(state: AppState) -> None:
    """Set the module-level application state.

    Intended for use by the lifespan context manager and by test fixtures
    that need to inject a custom state before the app starts handling
    requests.
    """
    global _app_state  # noqa: PLW0603
    _app_state = state


# ── Lifespan ────────────────────────────────────────────────────────────────


@asynccontextmanager
async def lifespan(app: FastAPI) -> AsyncIterator[None]:
    """Startup: initialise DB, load model.  Shutdown: dispose engine."""
    settings = get_settings()
    setup_logging(settings.log_level)

    engine = get_engine(settings.database_url)
    await init_db(engine)
    session_factory = get_session_factory(engine)

    state = AppState(
        model_loader=ModelLoader(),
        prediction_logger=PredictionLogger(),
        session_factory=session_factory,
        engine=engine,
    )
    set_app_state(state)

    logger.info("Application started. database=%s", settings.database_url)

    yield

    # Shutdown — release the connection pool.
    if state.engine is not None:
        await state.engine.dispose()
    logger.info("Application shut down.")


# ── Application factory ────────────────────────────────────────────────────


def create_app() -> FastAPI:
    """Build and return the FastAPI application with all routes registered."""
    app = FastAPI(
        title="DemandSense",
        description="Demand forecasting API with drift detection and automated retraining",
        version="0.1.0",
        lifespan=lifespan,
    )

    app.add_middleware(
        CORSMiddleware,
        allow_origins=["*"],
        allow_credentials=True,
        allow_methods=["*"],
        allow_headers=["*"],
    )

    # Register route modules.
    from src.api.routes import actuals, drift, health, metrics, models, predict, retrain

    app.include_router(health.router)
    app.include_router(predict.router)
    app.include_router(actuals.router)
    app.include_router(models.router)
    app.include_router(metrics.router)
    app.include_router(drift.router)
    app.include_router(retrain.router)

    return app


# Module-level instance for ASGI servers (uvicorn, gunicorn).
app = create_app()
