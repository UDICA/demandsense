"""On-demand retraining endpoint for local and Docker development.

In production, retraining is triggered by the drift response handler running
inside a Kubernetes CronJob.  This endpoint enables manual triggers for local
testing and Docker-based demos of the full MLOps lifecycle.
"""

from __future__ import annotations

from typing import Any

import pandas as pd
from fastapi import APIRouter, HTTPException, Query

from src.utils.logging import get_logger

logger = get_logger(__name__)

router = APIRouter(prefix="/api/v1", tags=["retraining"])


@router.post("/retrain")
async def trigger_retraining(
    data_path: str = Query(
        default="/app/sample-data/demand_history.csv",
        description="Path to the training CSV inside the container.",
    ),
    n_trials: int = Query(default=5, ge=1, le=50, description="Optuna trial count."),
    force: bool = Query(default=False, description="Bypass cooldown check."),
    margin: float | None = Query(default=None, ge=0.0, le=1.0, description="Override champion margin (0.0-1.0)."),
) -> dict[str, Any]:
    """Run the full retraining pipeline: train, compare, promote if better.

    Loads demand data from *data_path*, trains a new model via the standard
    pipeline, compares it against the current production model (champion vs
    challenger), and promotes the challenger only if it outperforms by the
    configured margin.

    Returns the outcome including whether the new model was promoted and the
    metrics for both champion and challenger.
    """
    from src.api.app import get_app_state
    from src.config import get_settings
    from src.retraining.scheduler import RetrainingScheduler

    state = get_app_state()
    if state.session_factory is None:
        raise HTTPException(status_code=503, detail="Database not available.")

    # Load training data.
    try:
        df = pd.read_csv(data_path, parse_dates=["date"])
    except FileNotFoundError:
        raise HTTPException(
            status_code=400,
            detail=f"Training data not found at {data_path}.",
        )
    except Exception as exc:
        raise HTTPException(
            status_code=400,
            detail=f"Failed to read training data: {exc}",
        )

    settings = get_settings()

    # Cooldown check (skip if force=True).
    if not force:
        from datetime import UTC, datetime, timedelta

        from sqlalchemy import func, select

        from src.utils.database import RetrainingEvent

        async with state.session_factory() as session:
            cutoff = datetime.now(UTC) - timedelta(hours=settings.retrain_cooldown_hours)
            stmt = (
                select(func.count())
                .select_from(RetrainingEvent)
                .where(RetrainingEvent.started_at >= cutoff)
            )
            recent_count = (await session.execute(stmt)).scalar() or 0

        if recent_count > 0:
            return {
                "status": "skipped",
                "reason": (
                    f"Cooldown active — {recent_count} retraining(s) in the last "
                    f"{settings.retrain_cooldown_hours}h. Use force=true to bypass."
                ),
            }

    if margin is not None:
        settings = settings.model_copy(update={"retrain_champion_margin": margin})

    scheduler = RetrainingScheduler(settings)

    async with state.session_factory() as session:
        try:
            result = await scheduler.run(
                df=df,
                model_loader=state.model_loader,
                session=session,
                trigger="manual",
                n_trials=n_trials,
                output_dir="/mlartifacts/retrained_models",
            )
            await session.commit()
        except Exception as exc:
            logger.error("Retraining failed: %s", exc, exc_info=True)
            raise HTTPException(
                status_code=500,
                detail=f"Retraining failed: {exc}",
            )

    return {
        "status": "promoted" if result.promoted else "kept_champion",
        "old_version": result.old_version,
        "new_version": result.new_version,
        "new_model_metrics": result.pipeline_result.validation_metrics,
        "comparison": {
            "champion_metrics": result.comparison.champion_metrics if result.comparison else None,
            "challenger_metrics": result.comparison.challenger_metrics if result.comparison else None,
            "winner": result.comparison.winner if result.comparison else "challenger (auto-promote)",
            "promoted": result.promoted,
        },
    }
