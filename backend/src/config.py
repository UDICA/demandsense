"""Application configuration loaded from environment variables.

Uses pydantic-settings to parse and validate all configuration from .env files
and environment variables. Settings are cached after first load.
"""

from functools import lru_cache
from typing import Literal

from pydantic import field_validator
from pydantic_settings import BaseSettings, SettingsConfigDict


class Settings(BaseSettings):
    """All application settings, loaded from environment variables or .env file.

    Attributes are grouped by subsystem. Each has a sensible default so the app
    can start with minimal configuration for local development.
    """

    model_config = SettingsConfigDict(
        env_file=".env",
        env_file_encoding="utf-8",
        extra="ignore",
    )

    # ── Database ────────────────────────────────────────────────────────
    database_url: str = "postgresql+asyncpg://postgres:postgres@localhost:5432/demandsense"

    # ── MLflow ──────────────────────────────────────────────────────────
    mlflow_tracking_uri: str = "http://localhost:5000"

    # ── API Server ──────────────────────────────────────────────────────
    api_host: str = "0.0.0.0"
    api_port: int = 8000

    # ── Logging ─────────────────────────────────────────────────────────
    log_level: str = "INFO"

    # ── Forecast ────────────────────────────────────────────────────────
    forecast_horizon_days: int = 30
    forecast_model_type: Literal["lightgbm", "prophet"] = "lightgbm"

    # ── Drift Detection — Schedule ──────────────────────────────────────
    drift_check_schedule: str = "0 0 * * *"

    # ── Drift Detection — Data Drift Thresholds ─────────────────────────
    drift_psi_threshold: float = 0.2
    drift_ks_threshold: float = 0.05
    drift_js_threshold: float = 0.1

    # ── Drift Detection — Concept Drift (ADWIN) ────────────────────────
    drift_adwin_delta: float = 0.002

    # ── Drift Detection — Concept Drift (Page-Hinkley) ─────────────────
    drift_page_hinkley_delta: float = 0.005
    drift_page_hinkley_threshold: float = 50.0
    drift_page_hinkley_alpha: float = 0.9999

    # ── Retraining ──────────────────────────────────────────────────────
    retrain_cooldown_hours: int = 24
    retrain_champion_margin: float = 0.05

    # ── Feature Engineering ─────────────────────────────────────────────
    lag_windows: list[int] = [7, 14, 28]
    rolling_windows: list[int] = [7, 14, 28]

    @field_validator("lag_windows", "rolling_windows", mode="before")
    @classmethod
    def parse_comma_separated_ints(cls, v: object) -> list[int]:
        """Accept both ``[7,14,28]`` and ``"7,14,28"`` from env vars."""
        if isinstance(v, str):
            return [int(x.strip()) for x in v.split(",")]
        return list(v)  # type: ignore[arg-type]


@lru_cache(maxsize=1)
def get_settings() -> Settings:
    """Return the cached application settings singleton.

    The first call reads from the environment / .env file; subsequent calls
    return the same instance.
    """
    return Settings()
