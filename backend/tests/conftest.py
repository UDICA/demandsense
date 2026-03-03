"""Shared fixtures for the test suite.

Provides sample data, a test-safe configuration, and an in-memory SQLite
engine so tests never touch a real database.
"""

from pathlib import Path
from typing import AsyncGenerator

import numpy as np
import pandas as pd
import pytest
import pytest_asyncio
from sqlalchemy.ext.asyncio import AsyncEngine

from src.config import Settings
from src.utils.database import get_engine, init_db


@pytest.fixture()
def sample_demand_df() -> pd.DataFrame:
    """Return 90 days of synthetic daily demand data for two products.

    Columns: date, product_id, demand, price, promotion.
    """
    rng = np.random.default_rng(42)
    dates = pd.date_range("2024-01-01", periods=90, freq="D")

    rows: list[dict[str, object]] = []
    for product_id, base_demand in [("SKU_001", 150), ("SKU_002", 100)]:
        for i, date in enumerate(dates):
            # Weekly seasonality: higher demand on weekdays (Mon=0..Sun=6).
            weekday_factor = 1.15 if date.weekday() < 5 else 0.85
            noise = rng.normal(0, 10)
            demand = max(0, base_demand * weekday_factor + noise)

            price = round(rng.uniform(25, 35), 2)
            promotion = int(rng.random() < 0.10)

            rows.append(
                {
                    "date": date,
                    "product_id": product_id,
                    "demand": round(demand, 1),
                    "price": price,
                    "promotion": promotion,
                }
            )

    df = pd.DataFrame(rows)
    df["date"] = pd.to_datetime(df["date"])
    return df


@pytest.fixture()
def sample_config(tmp_path: Path) -> Settings:
    """Return a ``Settings`` instance configured for local testing.

    Uses an SQLite file in *tmp_path* so each test gets an isolated database,
    and a file-based MLflow tracking URI.
    """
    db_path = tmp_path / "test.db"
    mlflow_dir = tmp_path / "mlruns"
    mlflow_dir.mkdir()

    return Settings(
        database_url=f"sqlite+aiosqlite:///{db_path}",
        mlflow_tracking_uri=f"file://{mlflow_dir}",
        log_level="DEBUG",
        forecast_horizon_days=7,
        retrain_cooldown_hours=1,
    )


@pytest.fixture()
def tmp_db_path(tmp_path: Path) -> Path:
    """Return a temporary file path suitable for an SQLite database."""
    return tmp_path / "demandsense_test.db"


@pytest_asyncio.fixture()
async def db_engine(tmp_db_path: Path) -> AsyncGenerator[AsyncEngine, None]:
    """Yield an async SQLAlchemy engine backed by a temporary SQLite database.

    Tables are created before the engine is yielded.
    """
    engine = get_engine(f"sqlite+aiosqlite:///{tmp_db_path}")
    await init_db(engine)
    yield engine
    await engine.dispose()
