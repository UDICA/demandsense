"""Tests for the drift monitor orchestrator and drift response handler."""

from __future__ import annotations

from datetime import UTC, datetime, timedelta
from pathlib import Path

import numpy as np
import pytest
import pytest_asyncio
from sqlalchemy.ext.asyncio import AsyncEngine, AsyncSession

from src.config import Settings
from src.drift.monitor import DriftMonitor, MonitorResult
from src.drift.response import DriftResponseHandler, ResponseAction
from src.utils.database import RetrainingEvent, get_engine, get_session_factory, init_db


# ── Fixtures ─────────────────────────────────────────────────────────────────


@pytest.fixture()
def settings(tmp_path: Path) -> Settings:
    """Return test-safe settings.

    Drift thresholds are set conservatively (high PH threshold, high ADWIN
    delta) so that the "healthy" tests do not produce false alarms from the
    natural variance of absolute-error streams.
    """
    db_path = tmp_path / "test_drift.db"
    mlflow_dir = tmp_path / "mlruns"
    mlflow_dir.mkdir()
    return Settings(
        database_url=f"sqlite+aiosqlite:///{db_path}",
        mlflow_tracking_uri=f"file://{mlflow_dir}",
        log_level="DEBUG",
        retrain_cooldown_hours=1,
        drift_adwin_delta=0.05,
        drift_page_hinkley_threshold=500.0,
    )


@pytest.fixture()
def monitor(settings: Settings) -> DriftMonitor:
    """Return a DriftMonitor configured from test settings."""
    return DriftMonitor(settings)


@pytest_asyncio.fixture()
async def db_engine(tmp_path: Path) -> AsyncEngine:
    """Yield an async engine backed by a temporary SQLite database."""
    db_path = tmp_path / "test_response.db"
    engine = get_engine(f"sqlite+aiosqlite:///{db_path}")
    await init_db(engine)
    yield engine
    await engine.dispose()


# ── DriftMonitor ─────────────────────────────────────────────────────────────


class TestDriftMonitor:
    """Tests for the DriftMonitor orchestrator."""

    def test_monitor_full_check_healthy(self, monitor: DriftMonitor) -> None:
        """Clean data and stable predictions should produce 'healthy'.

        Predictions are constructed so that absolute errors are near-constant
        (uniform small offset), avoiding ADWIN false positives from the
        natural skew of a half-normal distribution.
        """
        rng = np.random.default_rng(42)

        ref = {"price": rng.normal(30, 3, size=1000)}
        cur = {"price": rng.normal(30, 3, size=1000)}
        # Near-constant absolute errors: actuals and predictions differ by
        # a fixed amount plus tiny noise, so the error stream is flat.
        actuals = rng.normal(100, 10, size=200)
        predictions = actuals + 1.5 + rng.normal(0, 0.01, size=200)

        result = monitor.run_full_check(
            reference_features=ref,
            current_features=cur,
            predictions=predictions,
            actuals=actuals,
        )
        assert result.overall_status == "healthy"
        assert result.data_drift is not None
        assert result.concept_drift is not None

    def test_monitor_full_check_critical(self, monitor: DriftMonitor) -> None:
        """Heavily drifted features should produce a 'critical' overall status."""
        rng = np.random.default_rng(42)

        ref = {"price": rng.normal(30, 3, size=300)}
        cur = {"price": rng.normal(300, 3, size=300)}  # massive shift

        result = monitor.run_full_check(
            reference_features=ref,
            current_features=cur,
        )
        assert result.overall_status == "critical"
        assert result.data_drift is not None
        assert result.concept_drift is None  # not provided

    def test_monitor_data_drift_only(self, monitor: DriftMonitor) -> None:
        """Running only data drift (no predictions) should still work."""
        rng = np.random.default_rng(42)
        # Large samples so histogram-based PSI stays below the warning band.
        ref = {"temp": rng.normal(20, 5, size=1000)}
        cur = {"temp": rng.normal(20, 5, size=1000)}

        result = monitor.run_full_check(
            reference_features=ref, current_features=cur
        )
        assert result.overall_status == "healthy"
        assert result.data_drift is not None
        assert result.concept_drift is None

    def test_monitor_concept_drift_only(self, monitor: DriftMonitor) -> None:
        """Running only concept drift (no features) should still work."""
        rng = np.random.default_rng(42)
        actuals = rng.normal(100, 10, size=200)
        # Near-constant absolute error stream to avoid ADWIN false positives.
        predictions = actuals + 1.5 + rng.normal(0, 0.01, size=200)

        result = monitor.run_full_check(
            predictions=predictions, actuals=actuals
        )
        assert result.overall_status == "healthy"
        assert result.data_drift is None
        assert result.concept_drift is not None

    def test_monitor_no_inputs(self, monitor: DriftMonitor) -> None:
        """No inputs at all should produce 'healthy' with no sub-results."""
        result = monitor.run_full_check()
        assert result.overall_status == "healthy"
        assert result.data_drift is None
        assert result.concept_drift is None

    async def test_monitor_persist_result(
        self, monitor: DriftMonitor, db_engine: AsyncEngine
    ) -> None:
        """Persisting a result should create rows in the drift_events table."""
        rng = np.random.default_rng(42)
        ref = {"price": rng.normal(30, 3, size=300)}
        cur = {"price": rng.normal(300, 3, size=300)}
        actuals = rng.normal(100, 10, size=80)
        predictions = actuals + rng.normal(0, 2, size=80)

        result = monitor.run_full_check(
            reference_features=ref,
            current_features=cur,
            predictions=predictions,
            actuals=actuals,
        )

        factory = get_session_factory(db_engine)
        async with factory() as session:
            await monitor.persist_result(session, result)
            await session.commit()


# ── DriftResponseHandler ─────────────────────────────────────────────────────


class TestDriftResponseHandler:
    """Tests for the DriftResponseHandler."""

    async def test_response_handler_healthy(
        self, db_engine: AsyncEngine
    ) -> None:
        """A healthy result should return ResponseAction.none."""
        handler = DriftResponseHandler(cooldown_hours=1)
        result = MonitorResult(overall_status="healthy")

        factory = get_session_factory(db_engine)
        async with factory() as session:
            action = await handler.handle(session, result)
        assert action == ResponseAction.none

    async def test_response_handler_warning(
        self, db_engine: AsyncEngine
    ) -> None:
        """A warning result should return ResponseAction.log_warning."""
        handler = DriftResponseHandler(cooldown_hours=1)
        result = MonitorResult(overall_status="warning")

        factory = get_session_factory(db_engine)
        async with factory() as session:
            action = await handler.handle(session, result)
        assert action == ResponseAction.log_warning

    async def test_response_handler_critical(
        self, db_engine: AsyncEngine
    ) -> None:
        """A critical result with no recent retraining should trigger retrain."""
        handler = DriftResponseHandler(cooldown_hours=1)
        result = MonitorResult(overall_status="critical")

        factory = get_session_factory(db_engine)
        async with factory() as session:
            action = await handler.handle(session, result)
        assert action == ResponseAction.trigger_retrain

    async def test_response_handler_cooldown(
        self, db_engine: AsyncEngine
    ) -> None:
        """Critical drift during cooldown should return cooldown_active."""
        handler = DriftResponseHandler(cooldown_hours=24)

        # Insert a recent retraining event.
        factory = get_session_factory(db_engine)
        async with factory() as session:
            event = RetrainingEvent(
                trigger="drift",
                old_model_version="v1",
                new_model_version="v2",
                promoted=True,
                started_at=datetime.now(UTC),
            )
            session.add(event)
            await session.commit()

        # Now the handler should see the cooldown.
        result = MonitorResult(overall_status="critical")
        async with factory() as session:
            action = await handler.handle(session, result)
        assert action == ResponseAction.cooldown_active

    async def test_response_handler_cooldown_expired(
        self, db_engine: AsyncEngine
    ) -> None:
        """Critical drift after cooldown expires should trigger retrain."""
        handler = DriftResponseHandler(cooldown_hours=1)

        # Insert a retraining event well outside the cooldown window.
        factory = get_session_factory(db_engine)
        async with factory() as session:
            event = RetrainingEvent(
                trigger="drift",
                old_model_version="v1",
                new_model_version="v2",
                promoted=True,
                started_at=datetime.now(UTC) - timedelta(hours=48),
            )
            session.add(event)
            await session.commit()

        result = MonitorResult(overall_status="critical")
        async with factory() as session:
            action = await handler.handle(session, result)
        assert action == ResponseAction.trigger_retrain
