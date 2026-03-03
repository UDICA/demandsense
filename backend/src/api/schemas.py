"""Pydantic models for all API request and response payloads.

Every endpoint's contract is defined here so that validation, serialization,
and OpenAPI documentation stay in sync automatically.
"""

from datetime import datetime
from enum import Enum

from pydantic import BaseModel, Field

# ── Enums ────────────────────────────────────────────────────────────────────


class SystemStatus(str, Enum):
    """Overall health state of the forecasting system or a subsystem."""

    healthy = "healthy"
    warning = "warning"
    critical = "critical"
    retraining = "retraining"


# ── Prediction ───────────────────────────────────────────────────────────────


class ForecastPoint(BaseModel):
    """A single date's forecast with 90 % prediction interval."""

    date: datetime
    predicted: float
    lower_90: float
    upper_90: float


class PredictRequest(BaseModel):
    """Parameters for a single-product forecast request."""

    product_id: str = Field(..., description="Product/SKU identifier")
    horizon_days: int = Field(
        default=30, ge=1, le=365, description="Days to forecast ahead"
    )


class PredictResponse(BaseModel):
    """Forecast output for a single product."""

    product_id: str
    model_version: str
    forecasts: list[ForecastPoint]


class BatchPredictRequest(BaseModel):
    """Batch wrapper: multiple prediction requests in one call."""

    requests: list[PredictRequest]


class BatchPredictResponse(BaseModel):
    """Batch wrapper: results for every product in the batch."""

    results: list[PredictResponse]


# ── Actuals Ingestion ────────────────────────────────────────────────────────


class ActualsRecord(BaseModel):
    """One observed demand data point."""

    product_id: str
    date: datetime
    actual_demand: float = Field(..., ge=0)


class ActualsRequest(BaseModel):
    """Payload to submit observed demand values."""

    records: list[ActualsRecord]


class ActualsResponse(BaseModel):
    """Confirmation after actuals have been ingested."""

    ingested: int
    message: str


# ── Model Info ───────────────────────────────────────────────────────────────


class ModelInfo(BaseModel):
    """Metadata and performance summary for a registered model version."""

    model_version: str
    model_type: str
    training_date: datetime | None = None
    training_data_range: str | None = None
    mae: float | None = None
    mape: float | None = None
    rmse: float | None = None
    status: str = "active"


# ── Drift ────────────────────────────────────────────────────────────────────


class DriftFeatureDetail(BaseModel):
    """Drift statistics for a single input feature."""

    feature: str
    psi: float | None = None
    ks_statistic: float | None = None
    ks_p_value: float | None = None
    js_divergence: float | None = None
    status: SystemStatus = SystemStatus.healthy


class DriftStatus(BaseModel):
    """Current drift state across all monitored dimensions."""

    overall_status: SystemStatus = SystemStatus.healthy
    data_drift_status: SystemStatus = SystemStatus.healthy
    concept_drift_status: SystemStatus = SystemStatus.healthy
    feature_details: list[DriftFeatureDetail] = []
    last_checked: datetime | None = None
    error_mae_current: float | None = None
    error_mae_baseline: float | None = None


class DriftEvent(BaseModel):
    """Record of a detected drift occurrence exposed via the API."""

    id: int
    event_type: str
    severity: str
    details: dict | None = None  # type: ignore[type-arg]
    detected_at: datetime


# ── Metrics ──────────────────────────────────────────────────────────────────


class MetricsSummary(BaseModel):
    """Aggregated forecast-quality metrics for a given time window."""

    period_start: datetime | None = None
    period_end: datetime | None = None
    mae: float | None = None
    mape: float | None = None
    rmse: float | None = None
    coverage_90: float | None = None
    num_predictions: int = 0
    num_actuals: int = 0


# ── Health ───────────────────────────────────────────────────────────────────


class HealthResponse(BaseModel):
    """Liveness / readiness probe response."""

    status: str = "ok"
    model_loaded: bool = False
    model_version: str | None = None
    database_connected: bool = False
