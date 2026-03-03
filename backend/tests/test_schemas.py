"""Tests for API Pydantic schemas: validation, serialization, and enum values."""

from datetime import datetime, timezone

import pytest
from pydantic import ValidationError

from src.api.schemas import (
    ActualsRecord,
    ActualsRequest,
    BatchPredictRequest,
    ForecastPoint,
    HealthResponse,
    MetricsSummary,
    ModelInfo,
    PredictRequest,
    PredictResponse,
    SystemStatus,
)


# ── SystemStatus enum ────────────────────────────────────────────────────────


class TestSystemStatus:
    """Verify enum members and string coercion."""

    def test_enum_values(self) -> None:
        assert SystemStatus.healthy == "healthy"
        assert SystemStatus.warning == "warning"
        assert SystemStatus.critical == "critical"
        assert SystemStatus.retraining == "retraining"

    def test_enum_members_count(self) -> None:
        assert len(SystemStatus) == 4


# ── PredictRequest ────────────────────────────────────────────────────────────


class TestPredictRequest:
    """Validation rules for forecast request payloads."""

    def test_valid_default_horizon(self) -> None:
        req = PredictRequest(product_id="SKU_001")
        assert req.product_id == "SKU_001"
        assert req.horizon_days == 30

    def test_valid_custom_horizon(self) -> None:
        req = PredictRequest(product_id="SKU_002", horizon_days=90)
        assert req.horizon_days == 90

    def test_horizon_minimum(self) -> None:
        req = PredictRequest(product_id="SKU_003", horizon_days=1)
        assert req.horizon_days == 1

    def test_horizon_maximum(self) -> None:
        req = PredictRequest(product_id="SKU_004", horizon_days=365)
        assert req.horizon_days == 365

    def test_horizon_below_min_rejected(self) -> None:
        with pytest.raises(ValidationError, match="horizon_days"):
            PredictRequest(product_id="SKU_005", horizon_days=0)

    def test_horizon_above_max_rejected(self) -> None:
        with pytest.raises(ValidationError, match="horizon_days"):
            PredictRequest(product_id="SKU_006", horizon_days=366)

    def test_missing_product_id_rejected(self) -> None:
        with pytest.raises(ValidationError, match="product_id"):
            PredictRequest()  # type: ignore[call-arg]


# ── ActualsRecord ─────────────────────────────────────────────────────────────


class TestActualsRecord:
    """Validation of individual actual-demand records."""

    def test_valid_record(self) -> None:
        record = ActualsRecord(
            product_id="SKU_001",
            date=datetime(2024, 3, 1, tzinfo=timezone.utc),
            actual_demand=142.5,
        )
        assert record.actual_demand == 142.5

    def test_zero_demand_accepted(self) -> None:
        record = ActualsRecord(
            product_id="SKU_001",
            date=datetime(2024, 3, 1, tzinfo=timezone.utc),
            actual_demand=0.0,
        )
        assert record.actual_demand == 0.0

    def test_negative_demand_rejected(self) -> None:
        with pytest.raises(ValidationError, match="actual_demand"):
            ActualsRecord(
                product_id="SKU_001",
                date=datetime(2024, 3, 1, tzinfo=timezone.utc),
                actual_demand=-1.0,
            )


# ── PredictResponse serialization ─────────────────────────────────────────────


class TestPredictResponse:
    """Round-trip serialization for forecast responses."""

    def test_serialization(self) -> None:
        now = datetime(2024, 6, 15, 12, 0, 0, tzinfo=timezone.utc)
        resp = PredictResponse(
            product_id="SKU_001",
            model_version="v3",
            forecasts=[
                ForecastPoint(date=now, predicted=148.0, lower_90=125.0, upper_90=171.0),
            ],
        )
        data = resp.model_dump()
        assert data["product_id"] == "SKU_001"
        assert data["model_version"] == "v3"
        assert len(data["forecasts"]) == 1
        assert data["forecasts"][0]["predicted"] == 148.0

    def test_empty_forecasts(self) -> None:
        resp = PredictResponse(
            product_id="SKU_001",
            model_version="v1",
            forecasts=[],
        )
        assert resp.forecasts == []


# ── BatchPredictRequest ───────────────────────────────────────────────────────


class TestBatchPredictRequest:
    """Batch request wraps multiple single requests."""

    def test_multiple_requests(self) -> None:
        batch = BatchPredictRequest(
            requests=[
                PredictRequest(product_id="SKU_001", horizon_days=7),
                PredictRequest(product_id="SKU_002", horizon_days=14),
            ],
        )
        assert len(batch.requests) == 2
        assert batch.requests[0].product_id == "SKU_001"
        assert batch.requests[1].horizon_days == 14

    def test_empty_batch_accepted(self) -> None:
        batch = BatchPredictRequest(requests=[])
        assert batch.requests == []


# ── ActualsRequest ────────────────────────────────────────────────────────────


class TestActualsRequest:
    """Batch wrapper for actuals ingestion."""

    def test_valid_batch(self) -> None:
        req = ActualsRequest(
            records=[
                ActualsRecord(
                    product_id="SKU_001",
                    date=datetime(2024, 3, 1, tzinfo=timezone.utc),
                    actual_demand=100.0,
                ),
            ],
        )
        assert len(req.records) == 1


# ── ModelInfo, MetricsSummary, HealthResponse defaults ────────────────────────


class TestModelInfo:
    """ModelInfo optional fields default to None."""

    def test_minimal_construction(self) -> None:
        info = ModelInfo(model_version="v1", model_type="lightgbm")
        assert info.status == "active"
        assert info.mae is None
        assert info.training_date is None


class TestMetricsSummary:
    """MetricsSummary zero-value defaults."""

    def test_defaults(self) -> None:
        m = MetricsSummary()
        assert m.num_predictions == 0
        assert m.num_actuals == 0
        assert m.mae is None


class TestHealthResponse:
    """HealthResponse defaults for a just-started service."""

    def test_defaults(self) -> None:
        h = HealthResponse()
        assert h.status == "ok"
        assert h.model_loaded is False
        assert h.database_connected is False
