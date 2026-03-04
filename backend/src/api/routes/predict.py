"""Prediction endpoints for demand forecasting.

Generates point forecasts and 90 % prediction intervals for one or many
products.  Every prediction is logged so accuracy can be evaluated
retroactively once actuals arrive.
"""

from __future__ import annotations

from datetime import datetime, timedelta, timezone
from typing import Any

import pandas as pd
from fastapi import APIRouter, HTTPException

from src.api.schemas import (
    BatchPredictRequest,
    BatchPredictResponse,
    ForecastPoint,
    PredictRequest,
    PredictResponse,
)
from src.forecasting.features import FeatureEngineer

router = APIRouter(prefix="/api/v1", tags=["predictions"])


def _build_future_features(
    horizon_days: int,
    feature_engineer: FeatureEngineer,
) -> tuple[pd.DataFrame, list[str]]:
    """Create a feature DataFrame for future dates.

    Since actual future demand is unknown, lag and rolling features are filled
    with zeros.  Calendar features are computed normally.  This is sufficient
    for the model to produce reasonable forecasts — the calendar features
    carry the strongest signal for horizon predictions.

    Args:
        horizon_days: Number of days to forecast.
        feature_engineer: Configured feature engineer (provides the canonical
            feature name list).

    Returns:
        Tuple of (DataFrame with one row per future date, list of feature
        column names present in the frame).
    """
    today = datetime.now().date()
    dates = [today + timedelta(days=i + 1) for i in range(horizon_days)]
    df = pd.DataFrame({"date": pd.to_datetime(dates)})

    # Calendar features — these are always available for future dates.
    dt = df["date"]
    df["day_of_week"] = dt.dt.dayofweek
    df["month"] = dt.dt.month
    df["quarter"] = dt.dt.quarter
    df["week_of_year"] = dt.dt.isocalendar().week.astype(int)
    df["is_weekend"] = (dt.dt.dayofweek >= 5).astype(int)
    df["is_month_start"] = dt.dt.is_month_start.astype(int)
    df["is_month_end"] = dt.dt.is_month_end.astype(int)
    df["is_holiday"] = 0

    # Lag and rolling features are unknown for future dates — fill with 0.
    all_features = feature_engineer.get_feature_names()
    for fname in all_features:
        if fname not in df.columns:
            df[fname] = 0.0

    feature_names = [f for f in all_features if f in df.columns]
    return df, feature_names


async def _generate_forecast(
    product_id: str,
    horizon_days: int,
) -> PredictResponse:
    """Run the model and return a structured forecast response.

    Args:
        product_id: Product/SKU identifier.
        horizon_days: Number of days to forecast ahead.

    Returns:
        ``PredictResponse`` with point forecasts and prediction intervals.
    """
    from src.api.app import get_app_state

    state = get_app_state()
    model = state.model_loader.get_model()
    version = state.model_loader.version or "unknown"

    feature_engineer = FeatureEngineer()
    df, feature_names = _build_future_features(horizon_days, feature_engineer)

    result = model.predict(df, feature_names)

    forecasts: list[ForecastPoint] = []
    forecast_dicts: list[dict[str, Any]] = []
    for i, date in enumerate(result.dates):
        # Convert Pandas Timestamp to tz-aware Python datetime for PostgreSQL.
        if hasattr(date, "to_pydatetime"):
            py_date = date.to_pydatetime()
        else:
            py_date = date
        if py_date.tzinfo is None:
            py_date = py_date.replace(tzinfo=timezone.utc)

        point = ForecastPoint(
            date=py_date,
            predicted=round(float(result.predicted[i]), 2),
            lower_90=round(float(result.lower_bound[i]), 2),
            upper_90=round(float(result.upper_bound[i]), 2),
        )
        forecasts.append(point)
        forecast_dicts.append({
            "date": py_date,
            "predicted": float(result.predicted[i]),
            "lower_90": float(result.lower_bound[i]),
            "upper_90": float(result.upper_bound[i]),
        })

    # Log prediction asynchronously if a database session is available.
    if state.session_factory is not None:
        try:
            async with state.session_factory() as session:
                await state.prediction_logger.log_prediction(
                    session=session,
                    product_id=product_id,
                    prediction_date=datetime.now(timezone.utc),
                    forecasts=forecast_dicts,
                    model_version=version,
                )
                await session.commit()
        except Exception as exc:  # noqa: BLE001
            # Prediction logging must not break the forecast response.
            import logging
            logging.getLogger(__name__).error("Prediction logging failed: %s", exc, exc_info=True)

    return PredictResponse(
        product_id=product_id,
        model_version=version,
        forecasts=forecasts,
    )


@router.post("/predict", response_model=PredictResponse)
async def predict(request: PredictRequest) -> Any:
    """Generate demand forecast for a single product.

    Returns a 503 if no model is currently loaded.
    """
    from src.api.app import get_app_state

    state = get_app_state()
    if not state.model_loader.is_ready():
        raise HTTPException(status_code=503, detail="No model loaded. The service is not ready.")

    return await _generate_forecast(request.product_id, request.horizon_days)


@router.post("/predict/batch", response_model=BatchPredictResponse)
async def predict_batch(request: BatchPredictRequest) -> Any:
    """Generate forecasts for multiple products in one call."""
    from src.api.app import get_app_state

    state = get_app_state()
    if not state.model_loader.is_ready():
        raise HTTPException(status_code=503, detail="No model loaded. The service is not ready.")

    results: list[PredictResponse] = []
    for req in request.requests:
        resp = await _generate_forecast(req.product_id, req.horizon_days)
        results.append(resp)

    return BatchPredictResponse(results=results)
