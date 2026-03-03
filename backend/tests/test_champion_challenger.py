"""Tests for the retraining pipeline: trigger, champion-challenger, and scheduler."""

from __future__ import annotations

from datetime import UTC, datetime, timedelta
from pathlib import Path

import numpy as np
import pandas as pd
import pytest
import pytest_asyncio
from sqlalchemy.ext.asyncio import AsyncEngine, AsyncSession

from src.config import Settings
from src.forecasting.evaluation import compare_models
from src.forecasting.features import FeatureEngineer
from src.forecasting.lightgbm_forecaster import LightGBMForecaster
from src.retraining.champion_challenger import ChampionChallenger, ComparisonResult
from src.retraining.scheduler import RetrainingScheduler
from src.retraining.trigger import RetrainingTrigger
from src.serving.model_loader import ModelLoader
from src.utils.database import RetrainingEvent, get_engine, get_session_factory, init_db


# ── Fixtures ─────────────────────────────────────────────────────────────────


@pytest.fixture()
def sample_demand_df() -> pd.DataFrame:
    """Return 120 days of synthetic daily demand data for one product.

    A larger dataset than the shared conftest fixture to give the champion/
    challenger comparison enough data for meaningful train/test splits.
    """
    rng = np.random.default_rng(42)
    dates = pd.date_range("2024-01-01", periods=120, freq="D")

    rows: list[dict[str, object]] = []
    for i, date in enumerate(dates):
        weekday_factor = 1.15 if date.weekday() < 5 else 0.85
        noise = rng.normal(0, 10)
        demand = max(0, 150 * weekday_factor + noise)

        price = round(rng.uniform(25, 35), 2)
        promotion = int(rng.random() < 0.10)

        rows.append({
            "date": date,
            "product_id": "SKU_001",
            "demand": round(demand, 1),
            "price": price,
            "promotion": promotion,
        })

    df = pd.DataFrame(rows)
    df["date"] = pd.to_datetime(df["date"])
    return df


@pytest.fixture()
def feature_engineer() -> FeatureEngineer:
    """Return a FeatureEngineer with default lag/rolling windows."""
    return FeatureEngineer(lag_windows=[7, 14, 28], rolling_windows=[7, 14, 28])


@pytest.fixture()
def settings(tmp_path: Path) -> Settings:
    """Return test-safe settings with short cooldown and small margin."""
    db_path = tmp_path / "test_retrain.db"
    mlflow_dir = tmp_path / "mlruns"
    mlflow_dir.mkdir()
    return Settings(
        database_url=f"sqlite+aiosqlite:///{db_path}",
        mlflow_tracking_uri=f"file://{mlflow_dir}",
        log_level="DEBUG",
        retrain_cooldown_hours=1,
        retrain_champion_margin=0.05,
    )


@pytest_asyncio.fixture()
async def db_engine(tmp_path: Path) -> AsyncEngine:
    """Yield an async engine backed by a temporary SQLite database."""
    db_path = tmp_path / "test_retrain.db"
    engine = get_engine(f"sqlite+aiosqlite:///{db_path}")
    await init_db(engine)
    yield engine
    await engine.dispose()


# ── RetrainingTrigger ────────────────────────────────────────────────────────


class TestRetrainingTrigger:
    """Tests for RetrainingTrigger."""

    def test_should_retrain_critical(self) -> None:
        """Critical drift should trigger retraining."""
        trigger = RetrainingTrigger(cooldown_hours=24)
        assert trigger.should_retrain("critical") is True

    def test_should_retrain_warning(self) -> None:
        """Warning drift should not trigger retraining."""
        trigger = RetrainingTrigger(cooldown_hours=24)
        assert trigger.should_retrain("warning") is False

    def test_should_retrain_healthy(self) -> None:
        """Healthy status should not trigger retraining."""
        trigger = RetrainingTrigger(cooldown_hours=24)
        assert trigger.should_retrain("healthy") is False

    @pytest.mark.asyncio
    async def test_cooldown_elapsed(self, db_engine: AsyncEngine) -> None:
        """With no RetrainingEvents in the DB, cooldown check should return True."""
        trigger = RetrainingTrigger(cooldown_hours=1)

        factory = get_session_factory(db_engine)
        async with factory() as session:
            result = await trigger.check_cooldown(session)
        assert result is True

    @pytest.mark.asyncio
    async def test_cooldown_active(self, db_engine: AsyncEngine) -> None:
        """A recent RetrainingEvent should make cooldown check return False."""
        trigger = RetrainingTrigger(cooldown_hours=24)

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

        async with factory() as session:
            result = await trigger.check_cooldown(session)
        assert result is False

    @pytest.mark.asyncio
    async def test_can_retrain_combines_both(self, db_engine: AsyncEngine) -> None:
        """can_retrain should check both drift severity and cooldown."""
        trigger = RetrainingTrigger(cooldown_hours=1)

        factory = get_session_factory(db_engine)

        # No events, critical drift -> should allow retraining.
        async with factory() as session:
            result = await trigger.can_retrain(session, "critical")
        assert result is True

        # No events, warning drift -> should deny retraining.
        async with factory() as session:
            result = await trigger.can_retrain(session, "warning")
        assert result is False


# ── ChampionChallenger ───────────────────────────────────────────────────────


class TestChampionChallenger:
    """Tests for the champion vs challenger comparison."""

    def test_challenger_wins(
        self,
        sample_demand_df: pd.DataFrame,
        feature_engineer: FeatureEngineer,
        tmp_path: Path,
    ) -> None:
        """A challenger trained on more data should outperform the champion.

        Champion is trained on the first 60% of the data. Challenger is trained
        on all training data (first 85%). With a margin of 0.0 the challenger
        should win easily.
        """
        feature_df = feature_engineer.create_features(
            sample_demand_df, product_id="SKU_001"
        )
        feature_names = feature_engineer.get_feature_names()
        n = len(feature_df)
        split_60 = int(n * 0.60)
        split_85 = int(n * 0.85)

        train_60 = feature_df.iloc[:split_60]
        train_85 = feature_df.iloc[:split_85]
        test_df = feature_df.iloc[split_85:]

        champion = LightGBMForecaster(n_estimators=50, verbose=-1)
        champion.train(train_60, feature_names)

        challenger = LightGBMForecaster(n_estimators=50, verbose=-1)
        challenger.train(train_85, feature_names)

        cc = ChampionChallenger(margin=0.0, metric="mae")
        result = cc.compare(champion, challenger, test_df, feature_names)

        # The challenger, trained on more data, should perform the same or better.
        assert result.winner in ("challenger", "tie")
        assert isinstance(result.champion_metrics, dict)
        assert isinstance(result.challenger_metrics, dict)
        assert "mae" in result.champion_metrics
        assert "mae" in result.challenger_metrics

    def test_champion_wins_high_margin(
        self,
        sample_demand_df: pd.DataFrame,
        feature_engineer: FeatureEngineer,
    ) -> None:
        """With an impossibly high margin, the champion should always be retained.

        Both models are trained on the same data, so improvement is near zero.
        A margin of 0.99 (99%) makes it impossible for the challenger to win.
        """
        feature_df = feature_engineer.create_features(
            sample_demand_df, product_id="SKU_001"
        )
        feature_names = feature_engineer.get_feature_names()
        n = len(feature_df)
        split_85 = int(n * 0.85)

        train_df = feature_df.iloc[:split_85]
        test_df = feature_df.iloc[split_85:]

        champion = LightGBMForecaster(n_estimators=50, verbose=-1)
        champion.train(train_df, feature_names)

        challenger = LightGBMForecaster(n_estimators=50, verbose=-1)
        challenger.train(train_df, feature_names)

        cc = ChampionChallenger(margin=0.99, metric="mae")
        result = cc.compare(champion, challenger, test_df, feature_names)

        # With 99% margin required, challenger cannot possibly win.
        assert result.winner in ("champion", "tie")
        assert result.promoted is False

    def test_within_margin_is_tie(self) -> None:
        """When improvement is less than the margin, compare_models returns champion."""
        champion_metrics = {"mae": 10.0}
        challenger_metrics = {"mae": 9.8}  # 2% improvement, below 5% margin

        result = compare_models(champion_metrics, challenger_metrics, "mae", 0.05)
        # 2% is within the 1% tie band or below the 5% margin -> "champion"
        assert result in ("champion", "tie")

    def test_comparison_result_fields(
        self,
        sample_demand_df: pd.DataFrame,
        feature_engineer: FeatureEngineer,
    ) -> None:
        """ComparisonResult should contain all expected fields with correct types."""
        feature_df = feature_engineer.create_features(
            sample_demand_df, product_id="SKU_001"
        )
        feature_names = feature_engineer.get_feature_names()
        n = len(feature_df)
        split_85 = int(n * 0.85)

        train_df = feature_df.iloc[:split_85]
        test_df = feature_df.iloc[split_85:]

        model_a = LightGBMForecaster(n_estimators=30, verbose=-1)
        model_a.train(train_df, feature_names)

        model_b = LightGBMForecaster(n_estimators=30, verbose=-1)
        model_b.train(train_df, feature_names)

        cc = ChampionChallenger(margin=0.05, metric="mae")
        result = cc.compare(model_a, model_b, test_df, feature_names)

        assert isinstance(result, ComparisonResult)
        assert result.winner in ("challenger", "champion", "tie")
        assert isinstance(result.champion_metrics, dict)
        assert isinstance(result.challenger_metrics, dict)
        assert isinstance(result.improvement, float)
        assert result.metric_used == "mae"
        assert isinstance(result.promoted, bool)
        # If winner is challenger, promoted should be True.
        if result.winner == "challenger":
            assert result.promoted is True
        else:
            assert result.promoted is False


# ── RetrainingScheduler ──────────────────────────────────────────────────────


class TestRetrainingScheduler:
    """Tests for the full retraining orchestrator."""

    @pytest.mark.asyncio
    async def test_scheduler_promotes_first_model(
        self,
        sample_demand_df: pd.DataFrame,
        settings: Settings,
        db_engine: AsyncEngine,
        tmp_path: Path,
    ) -> None:
        """When no champion exists, the scheduler should auto-promote."""
        model_loader = ModelLoader()
        scheduler = RetrainingScheduler(settings)

        factory = get_session_factory(db_engine)
        async with factory() as session:
            result = await scheduler.run(
                df=sample_demand_df,
                model_loader=model_loader,
                session=session,
                trigger="drift",
                product_id="SKU_001",
                n_trials=2,
                output_dir=str(tmp_path / "models"),
            )
            await session.commit()

        assert result.promoted is True
        assert result.comparison is None  # No champion existed.
        assert result.old_version is None
        assert result.new_version.startswith("v")
        assert model_loader.is_ready()
        assert model_loader.version == result.new_version

    @pytest.mark.asyncio
    async def test_scheduler_logs_event(
        self,
        sample_demand_df: pd.DataFrame,
        settings: Settings,
        db_engine: AsyncEngine,
        tmp_path: Path,
    ) -> None:
        """The scheduler should persist a RetrainingEvent to the database."""
        model_loader = ModelLoader()
        scheduler = RetrainingScheduler(settings)

        factory = get_session_factory(db_engine)
        async with factory() as session:
            await scheduler.run(
                df=sample_demand_df,
                model_loader=model_loader,
                session=session,
                trigger="scheduled",
                product_id="SKU_001",
                n_trials=2,
                output_dir=str(tmp_path / "models"),
            )
            await session.commit()

        # Verify the event was persisted.
        from sqlalchemy import select

        async with factory() as session:
            stmt = select(RetrainingEvent)
            result = await session.execute(stmt)
            events = result.scalars().all()

        assert len(events) == 1
        assert events[0].trigger == "scheduled"
        assert events[0].promoted is True
        assert events[0].new_model_version is not None
        assert events[0].completed_at is not None
