"""Model registry information and management endpoints.

Provides metadata about the currently loaded production model, version
history, and a hot-reload trigger for model promotion.
"""

from __future__ import annotations

from typing import Any

from fastapi import APIRouter, HTTPException
from fastapi.responses import JSONResponse

from src.api.schemas import ModelInfo
from src.utils.logging import get_logger

logger = get_logger(__name__)

router = APIRouter(prefix="/api/v1", tags=["models"])


@router.get("/model/info", response_model=ModelInfo)
async def model_info() -> ModelInfo:
    """Return metadata for the currently loaded production model.

    Raises 503 if no model is loaded.
    """
    from src.api.app import get_app_state

    state = get_app_state()

    if not state.model_loader.is_ready():
        raise HTTPException(status_code=503, detail="No model loaded.")

    return ModelInfo(
        model_version=state.model_loader.version or "unknown",
        model_type=state.model_loader.model_type or "unknown",
        training_date=state.model_loader.loaded_at,
        status="active",
    )


@router.get("/model/history")
async def model_history() -> list[dict[str, Any]]:
    """Return past model versions and their metrics.

    Currently returns the loaded model only.  A full version history
    will be available once MLflow integration is wired in.
    """
    from src.api.app import get_app_state

    state = get_app_state()
    history: list[dict[str, Any]] = []

    if state.model_loader.is_ready():
        history.append({
            "model_version": state.model_loader.version or "unknown",
            "model_type": state.model_loader.model_type or "unknown",
            "training_date": (
                state.model_loader.loaded_at.isoformat()
                if state.model_loader.loaded_at
                else None
            ),
            "mae": None,
            "mape": None,
            "rmse": None,
            "status": "active",
        })

    return history


@router.post("/model/reload")
async def model_reload(
    model_path: str | None = None,
    model_type: str | None = None,
    version: str | None = None,
) -> Any:
    """Trigger a model hot-reload.

    If no arguments are provided, the model is reloaded from its current path
    and type.  Pass explicit values to swap to a different artifact.
    """
    from src.api.app import get_app_state

    state = get_app_state()
    loader = state.model_loader

    path = model_path or loader.model_path
    mtype = model_type or loader.model_type or "lightgbm"
    ver = version or "reloaded"

    if path is None:
        return JSONResponse(
            status_code=400,
            content={"detail": "No model_path provided and no previous model to reload."},
        )

    try:
        loader.reload(path, model_type=mtype, version=ver)
    except Exception as exc:  # noqa: BLE001
        logger.error("Model reload failed: %s", exc)
        return JSONResponse(
            status_code=500,
            content={"detail": f"Model reload failed: {exc}"},
        )

    return {"status": "reloaded", "model_version": ver}
