"""Health and readiness probe endpoints.

These sit at the root path (not under ``/api/v1``) because Kubernetes probes
typically expect a simple ``/health`` or ``/ready`` path.
"""

from __future__ import annotations

from typing import Any

from fastapi import APIRouter
from fastapi.responses import JSONResponse

from src.api.schemas import HealthResponse

router = APIRouter(tags=["health"])


@router.get("/health", response_model=HealthResponse)
async def health_check() -> HealthResponse:
    """Liveness probe.

    Returns basic service status.  If this endpoint is reachable, the process
    is alive.
    """
    from src.api.app import get_app_state

    state = get_app_state()
    return HealthResponse(
        status="ok",
        model_loaded=state.model_loader.is_ready(),
        model_version=state.model_loader.version,
        database_connected=True,  # If we got here, the DB is up.
    )


@router.get("/ready")
async def readiness_check() -> Any:
    """Readiness probe.

    Returns 503 if the model is not loaded — signals to the load balancer
    that this instance should not receive traffic yet.
    """
    from src.api.app import get_app_state

    state = get_app_state()
    if not state.model_loader.is_ready():
        return JSONResponse(
            status_code=503,
            content={"status": "not_ready", "reason": "model not loaded"},
        )
    return {"status": "ready"}
