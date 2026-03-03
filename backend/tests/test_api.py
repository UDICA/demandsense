"""Tests for the FastAPI serving layer.

Uses httpx ``AsyncClient`` with an in-process ASGI transport so no real
server is started.  A real LightGBM model is trained on synthetic data and
loaded into the ``AppState`` to verify the full predict -> log -> metrics
loop.
"""

from __future__ import annotations

from datetime import datetime, timedelta
from pathlib import Path

import numpy as np
import pandas as pd
import pytest
import pytest_asyncio
from httpx import ASGITransport, AsyncClient

from src.api.app import AppState, create_app, set_app_state
from src.forecasting.features import FeatureEngineer
from src.forecasting.lightgbm_forecaster import LightGBMForecaster
from src.serving.model_loader import ModelLoader
from src.serving.prediction_logger import PredictionLogger
from src.utils.database import get_engine, get_session_factory, init_db


# ── Fixtures ────────────────────────────────────────────────────────────────


@pytest_asyncio.fixture()
async def trained_model_path(tmp_path: Path) -> str:
    """Train a LightGBM model on synthetic data and return the saved path."""
    rng = np.random.default_rng(42)
    dates = pd.date_range("2024-01-01", periods=120, freq="D")

    rows: list[dict[str, object]] = []
    for date in dates:
        weekday_factor = 1.15 if date.weekday() < 5 else 0.85
        noise = rng.normal(0, 10)
        demand = max(0.0, 150.0 * weekday_factor + noise)
        rows.append({
            "date": date,
            "product_id": "SKU_TEST",
            "demand": round(demand, 1),
            "price": round(rng.uniform(25, 35), 2),
            "promotion": int(rng.random() < 0.10),
        })

    df = pd.DataFrame(rows)
    df["date"] = pd.to_datetime(df["date"])

    fe = FeatureEngineer()
    features_df = fe.create_features(df, product_id="SKU_TEST")
    feature_names = [f for f in fe.get_feature_names() if f in features_df.columns]

    model = LightGBMForecaster()
    model.train(features_df, feature_names)

    model_path = str(tmp_path / "test_model.joblib")
    model.save(model_path)
    return model_path


@pytest_asyncio.fixture()
async def app_with_model(tmp_path: Path, trained_model_path: str) -> AsyncClient:
    """Create a fully wired app with a trained model and test database."""
    db_path = tmp_path / "test_api.db"
    db_url = f"sqlite+aiosqlite:///{db_path}"

    engine = get_engine(db_url)
    await init_db(engine)
    session_factory = get_session_factory(engine)

    loader = ModelLoader()
    loader.load(trained_model_path, model_type="lightgbm", version="v1-test")

    state = AppState(
        model_loader=loader,
        prediction_logger=PredictionLogger(),
        session_factory=session_factory,
        engine=engine,
    )
    set_app_state(state)

    app = create_app()
    transport = ASGITransport(app=app)  # type: ignore[arg-type]
    async with AsyncClient(transport=transport, base_url="http://test") as client:
        yield client  # type: ignore[misc]

    await engine.dispose()


@pytest_asyncio.fixture()
async def app_no_model(tmp_path: Path) -> AsyncClient:
    """Create an app with database but no model loaded."""
    db_path = tmp_path / "test_api_nomodel.db"
    db_url = f"sqlite+aiosqlite:///{db_path}"

    engine = get_engine(db_url)
    await init_db(engine)
    session_factory = get_session_factory(engine)

    state = AppState(
        model_loader=ModelLoader(),
        prediction_logger=PredictionLogger(),
        session_factory=session_factory,
        engine=engine,
    )
    set_app_state(state)

    app = create_app()
    transport = ASGITransport(app=app)  # type: ignore[arg-type]
    async with AsyncClient(transport=transport, base_url="http://test") as client:
        yield client  # type: ignore[misc]

    await engine.dispose()


# ── Health endpoint tests ───────────────────────────────────────────────────


async def test_health_endpoint(app_with_model: AsyncClient) -> None:
    """GET /health returns 200 with status ok and model loaded."""
    resp = await app_with_model.get("/health")
    assert resp.status_code == 200
    data = resp.json()
    assert data["status"] == "ok"
    assert data["model_loaded"] is True
    assert data["model_version"] == "v1-test"
    assert data["database_connected"] is True


async def test_health_no_model(app_no_model: AsyncClient) -> None:
    """GET /health still returns 200 but reports model_loaded=False."""
    resp = await app_no_model.get("/health")
    assert resp.status_code == 200
    data = resp.json()
    assert data["status"] == "ok"
    assert data["model_loaded"] is False


async def test_readiness_with_model(app_with_model: AsyncClient) -> None:
    """GET /ready returns 200 when model is loaded."""
    resp = await app_with_model.get("/ready")
    assert resp.status_code == 200
    assert resp.json()["status"] == "ready"


async def test_readiness_no_model(app_no_model: AsyncClient) -> None:
    """GET /ready returns 503 when no model is loaded."""
    resp = await app_no_model.get("/ready")
    assert resp.status_code == 503
    assert resp.json()["status"] == "not_ready"


# ── Predict endpoint tests ──────────────────────────────────────────────────


async def test_predict_no_model(app_no_model: AsyncClient) -> None:
    """POST /api/v1/predict returns 503 when no model is loaded."""
    resp = await app_no_model.post(
        "/api/v1/predict",
        json={"product_id": "SKU_001", "horizon_days": 7},
    )
    assert resp.status_code == 503


async def test_predict_with_model(app_with_model: AsyncClient) -> None:
    """POST /api/v1/predict returns forecasts for the requested horizon."""
    resp = await app_with_model.post(
        "/api/v1/predict",
        json={"product_id": "SKU_001", "horizon_days": 7},
    )
    assert resp.status_code == 200
    data = resp.json()
    assert data["product_id"] == "SKU_001"
    assert data["model_version"] == "v1-test"
    assert len(data["forecasts"]) == 7

    # Each forecast point must have the required fields.
    for point in data["forecasts"]:
        assert "date" in point
        assert "predicted" in point
        assert "lower_90" in point
        assert "upper_90" in point
        assert isinstance(point["predicted"], (int, float))


async def test_predict_batch(app_with_model: AsyncClient) -> None:
    """POST /api/v1/predict/batch returns forecasts for multiple products."""
    resp = await app_with_model.post(
        "/api/v1/predict/batch",
        json={
            "requests": [
                {"product_id": "SKU_001", "horizon_days": 3},
                {"product_id": "SKU_002", "horizon_days": 5},
            ]
        },
    )
    assert resp.status_code == 200
    data = resp.json()
    assert len(data["results"]) == 2
    assert data["results"][0]["product_id"] == "SKU_001"
    assert len(data["results"][0]["forecasts"]) == 3
    assert data["results"][1]["product_id"] == "SKU_002"
    assert len(data["results"][1]["forecasts"]) == 5


async def test_predict_batch_no_model(app_no_model: AsyncClient) -> None:
    """POST /api/v1/predict/batch returns 503 when no model is loaded."""
    resp = await app_no_model.post(
        "/api/v1/predict/batch",
        json={"requests": [{"product_id": "SKU_001", "horizon_days": 3}]},
    )
    assert resp.status_code == 503


async def test_invalid_predict_request(app_with_model: AsyncClient) -> None:
    """POST /api/v1/predict with invalid data returns 422."""
    resp = await app_with_model.post(
        "/api/v1/predict",
        json={"horizon_days": 7},  # Missing required product_id.
    )
    assert resp.status_code == 422


async def test_invalid_horizon(app_with_model: AsyncClient) -> None:
    """POST /api/v1/predict with horizon_days=0 returns 422."""
    resp = await app_with_model.post(
        "/api/v1/predict",
        json={"product_id": "SKU_001", "horizon_days": 0},
    )
    assert resp.status_code == 422


# ── Actuals endpoint tests ──────────────────────────────────────────────────


async def test_actuals_ingest(app_with_model: AsyncClient) -> None:
    """POST /api/v1/actuals stores records and returns count."""
    today = datetime.now().isoformat()
    yesterday = (datetime.now() - timedelta(days=1)).isoformat()

    resp = await app_with_model.post(
        "/api/v1/actuals",
        json={
            "records": [
                {"product_id": "SKU_001", "date": today, "actual_demand": 150.0},
                {"product_id": "SKU_001", "date": yesterday, "actual_demand": 145.0},
                {"product_id": "SKU_002", "date": today, "actual_demand": 90.0},
            ]
        },
    )
    assert resp.status_code == 200
    data = resp.json()
    assert data["ingested"] == 3
    assert "Ingested 3 records" in data["message"]


async def test_actuals_deduplication(app_with_model: AsyncClient) -> None:
    """Submitting the same (product_id, date) twice updates rather than duplicates."""
    today = datetime.now().isoformat()

    # First submission.
    await app_with_model.post(
        "/api/v1/actuals",
        json={"records": [{"product_id": "SKU_DUP", "date": today, "actual_demand": 100.0}]},
    )

    # Second submission — same key, different value.
    resp = await app_with_model.post(
        "/api/v1/actuals",
        json={"records": [{"product_id": "SKU_DUP", "date": today, "actual_demand": 200.0}]},
    )
    assert resp.status_code == 200
    assert resp.json()["ingested"] == 1


# ── Model info endpoint tests ──────────────────────────────────────────────


async def test_model_info(app_with_model: AsyncClient) -> None:
    """GET /api/v1/model/info returns current model metadata."""
    resp = await app_with_model.get("/api/v1/model/info")
    assert resp.status_code == 200
    data = resp.json()
    assert data["model_version"] == "v1-test"
    assert data["model_type"] == "lightgbm"
    assert data["status"] == "active"


async def test_model_info_no_model(app_no_model: AsyncClient) -> None:
    """GET /api/v1/model/info returns 503 when no model loaded."""
    resp = await app_no_model.get("/api/v1/model/info")
    assert resp.status_code == 503


async def test_model_history(app_with_model: AsyncClient) -> None:
    """GET /api/v1/model/history returns at least the current model."""
    resp = await app_with_model.get("/api/v1/model/history")
    assert resp.status_code == 200
    data = resp.json()
    assert len(data) >= 1
    assert data[0]["model_version"] == "v1-test"


# ── Drift endpoint tests ───────────────────────────────────────────────────


async def test_drift_status(app_with_model: AsyncClient) -> None:
    """GET /api/v1/drift/status returns healthy when no drift events exist."""
    resp = await app_with_model.get("/api/v1/drift/status")
    assert resp.status_code == 200
    data = resp.json()
    assert data["overall_status"] == "healthy"
    assert data["data_drift_status"] == "healthy"
    assert data["concept_drift_status"] == "healthy"


async def test_drift_events_empty(app_with_model: AsyncClient) -> None:
    """GET /api/v1/drift/events returns empty list when no events exist."""
    resp = await app_with_model.get("/api/v1/drift/events")
    assert resp.status_code == 200
    assert resp.json() == []


# ── Metrics endpoint tests ──────────────────────────────────────────────────


async def test_metrics_empty(app_with_model: AsyncClient) -> None:
    """GET /api/v1/metrics returns zeros when no predictions/actuals exist."""
    resp = await app_with_model.get("/api/v1/metrics")
    assert resp.status_code == 200
    data = resp.json()
    assert data["num_predictions"] == 0
    assert data["num_actuals"] == 0


async def test_metrics_history_empty(app_with_model: AsyncClient) -> None:
    """GET /api/v1/metrics/history returns empty when no data exists."""
    resp = await app_with_model.get("/api/v1/metrics/history")
    assert resp.status_code == 200
    assert resp.json() == []


# ── Model reload endpoint tests ─────────────────────────────────────────────


async def test_model_reload(
    app_with_model: AsyncClient,
    trained_model_path: str,
) -> None:
    """POST /api/v1/model/reload reloads the model from disk."""
    resp = await app_with_model.post(
        "/api/v1/model/reload",
        params={
            "model_path": trained_model_path,
            "model_type": "lightgbm",
            "version": "v2-reloaded",
        },
    )
    assert resp.status_code == 200
    data = resp.json()
    assert data["status"] == "reloaded"
    assert data["model_version"] == "v2-reloaded"

    # Verify the new version is reflected in /model/info.
    info_resp = await app_with_model.get("/api/v1/model/info")
    assert info_resp.json()["model_version"] == "v2-reloaded"


async def test_model_reload_no_path(app_no_model: AsyncClient) -> None:
    """POST /api/v1/model/reload without path and no previous model returns 400."""
    resp = await app_no_model.post("/api/v1/model/reload")
    assert resp.status_code == 400


# ── Integration: predict + actuals + metrics ────────────────────────────────


async def test_predict_then_actuals_then_metrics(
    app_with_model: AsyncClient,
) -> None:
    """Full loop: predict, ingest matching actuals, then query metrics."""
    # 1. Make a prediction.
    predict_resp = await app_with_model.post(
        "/api/v1/predict",
        json={"product_id": "SKU_LOOP", "horizon_days": 3},
    )
    assert predict_resp.status_code == 200
    forecasts = predict_resp.json()["forecasts"]

    # 2. Ingest actuals for the same dates.
    actuals_records = []
    for fc in forecasts:
        actuals_records.append({
            "product_id": "SKU_LOOP",
            "date": fc["date"],
            "actual_demand": fc["predicted"] + 5.0,  # Slightly off.
        })

    actuals_resp = await app_with_model.post(
        "/api/v1/actuals",
        json={"records": actuals_records},
    )
    assert actuals_resp.status_code == 200
    assert actuals_resp.json()["ingested"] == 3

    # 3. Query metrics — should now have matched data.
    metrics_resp = await app_with_model.get(
        "/api/v1/metrics",
        params={"product_id": "SKU_LOOP", "days": 30},
    )
    assert metrics_resp.status_code == 200
    data = metrics_resp.json()
    # We created 3 predictions and 3 matching actuals.
    assert data["num_predictions"] == 3
    assert data["num_actuals"] == 3
    # Since actuals are predicted + 5, MAE should be exactly 5.
    assert data["mae"] is not None
    assert abs(data["mae"] - 5.0) < 0.01
