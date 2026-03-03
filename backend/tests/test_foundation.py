"""Tests for the foundational layer: configuration, logging, and database."""

import logging

import pytest
from sqlalchemy import inspect, text

from src.config import Settings
from src.utils.database import Base
from src.utils.logging import get_logger, setup_logging


class TestSettings:
    """Verify that Settings parses and validates correctly."""

    def test_settings_defaults(self) -> None:
        """Settings() loads with sensible defaults when no env file is present."""
        settings = Settings(
            _env_file=None,  # type: ignore[call-arg]
        )
        assert settings.api_port == 8000
        assert settings.forecast_model_type == "lightgbm"
        assert settings.drift_psi_threshold == pytest.approx(0.2)
        assert settings.retrain_cooldown_hours == 24

    def test_settings_lag_windows_from_string(self) -> None:
        """Comma-separated env-var format is parsed into a list of ints."""
        settings = Settings(
            _env_file=None,  # type: ignore[call-arg]
            lag_windows="7,14,28",  # type: ignore[arg-type]
        )
        assert settings.lag_windows == [7, 14, 28]

    def test_settings_lag_windows_from_list(self) -> None:
        """An explicit list passes through unchanged."""
        settings = Settings(
            _env_file=None,  # type: ignore[call-arg]
            lag_windows=[7, 21],
        )
        assert settings.lag_windows == [7, 21]

    def test_settings_rolling_windows(self) -> None:
        """Rolling windows are parsed identically to lag windows."""
        settings = Settings(
            _env_file=None,  # type: ignore[call-arg]
            rolling_windows="3,7",  # type: ignore[arg-type]
        )
        assert settings.rolling_windows == [3, 7]


class TestLogging:
    """Verify logger creation and setup."""

    def test_logger_creation(self) -> None:
        """get_logger() returns a Logger with the requested name."""
        log = get_logger("test.module")
        assert isinstance(log, logging.Logger)
        assert log.name == "test.module"

    def test_setup_logging_sets_level(self) -> None:
        """setup_logging() configures the root logger to the given level."""
        setup_logging("WARNING")
        root = logging.getLogger()
        assert root.level == logging.WARNING
        # Reset to avoid side-effects on other tests.
        setup_logging("INFO")


class TestDatabase:
    """Verify that the ORM models and init_db work on SQLite."""

    EXPECTED_TABLES = {
        "prediction_records",
        "actual_records",
        "drift_events",
        "retraining_events",
    }

    @pytest.mark.asyncio
    async def test_db_tables_created(self, db_engine) -> None:  # type: ignore[no-untyped-def]
        """init_db creates all expected tables."""
        async with db_engine.connect() as conn:
            table_names: set[str] = await conn.run_sync(
                lambda sync_conn: set(inspect(sync_conn).get_table_names())
            )
        assert self.EXPECTED_TABLES.issubset(table_names)

    @pytest.mark.asyncio
    async def test_base_metadata_matches(self, db_engine) -> None:  # type: ignore[no-untyped-def]
        """The declarative Base contains exactly the tables we expect."""
        model_tables = set(Base.metadata.tables.keys())
        assert self.EXPECTED_TABLES == model_tables

    @pytest.mark.asyncio
    async def test_insert_and_read(self, db_engine) -> None:  # type: ignore[no-untyped-def]
        """Smoke-test: insert a row via raw SQL and read it back."""
        async with db_engine.begin() as conn:
            await conn.execute(
                text(
                    "INSERT INTO actual_records (product_id, date, actual_demand) "
                    "VALUES (:pid, :dt, :demand)"
                ),
                {"pid": "SKU_001", "dt": "2024-06-01", "demand": 142.0},
            )

        async with db_engine.connect() as conn:
            result = await conn.execute(text("SELECT COUNT(*) FROM actual_records"))
            count = result.scalar()
        assert count == 1
