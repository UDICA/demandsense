"""Production model lifecycle management.

Handles loading, hot-swapping, and thread-safe access to the forecasting model
that backs the prediction API.  A lock prevents concurrent model swaps from
corrupting state mid-prediction.
"""

from __future__ import annotations

import threading
from datetime import datetime

from src.forecasting.base import BaseForecaster
from src.forecasting.lightgbm_forecaster import LightGBMForecaster
from src.forecasting.prophet_forecaster import ProphetForecaster
from src.utils.logging import get_logger

logger = get_logger(__name__)


class ModelLoader:
    """Manages the lifecycle of the production forecasting model.

    Thread-safe: uses a lock to prevent concurrent model swaps from
    corrupting state mid-prediction.
    """

    def __init__(self) -> None:
        self._model: BaseForecaster | None = None
        self._version: str | None = None
        self._loaded_at: datetime | None = None
        self._model_type: str | None = None
        self._model_path: str | None = None
        self._lock = threading.Lock()

    def load(
        self,
        model_path: str,
        model_type: str = "lightgbm",
        version: str = "unknown",
    ) -> None:
        """Load a model from disk.  Thread-safe.

        Args:
            model_path: Filesystem path to the serialised model artifact.
            model_type: One of ``"lightgbm"`` or ``"prophet"``.
            version: Human-readable version label for logging and the info
                endpoint.

        Raises:
            ValueError: If *model_type* is not recognised.
        """
        with self._lock:
            if model_type == "lightgbm":
                self._model = LightGBMForecaster.load(model_path)
            elif model_type == "prophet":
                self._model = ProphetForecaster.load(model_path)
            else:
                raise ValueError(f"Unknown model type: {model_type}")
            self._version = version
            self._model_type = model_type
            self._model_path = model_path
            self._loaded_at = datetime.now()
            logger.info(
                "Model loaded: type=%s, version=%s, path=%s",
                model_type,
                version,
                model_path,
            )

    def reload(
        self,
        model_path: str,
        model_type: str = "lightgbm",
        version: str = "unknown",
    ) -> None:
        """Hot-swap the current model.  Alias for :meth:`load`.

        Args:
            model_path: Filesystem path to the new model artifact.
            model_type: One of ``"lightgbm"`` or ``"prophet"``.
            version: New version label.
        """
        self.load(model_path, model_type, version)

    def get_model(self) -> BaseForecaster:
        """Return the current production model.

        Raises:
            RuntimeError: If no model has been loaded yet.
        """
        if self._model is None:
            raise RuntimeError("No model loaded. Call load() first.")
        return self._model

    def is_ready(self) -> bool:
        """Return ``True`` if a model is loaded and ready for predictions."""
        return self._model is not None

    @property
    def version(self) -> str | None:
        """Current model version label, or ``None`` if not loaded."""
        return self._version

    @property
    def loaded_at(self) -> datetime | None:
        """Timestamp when the current model was loaded, or ``None``."""
        return self._loaded_at

    @property
    def model_type(self) -> str | None:
        """Type identifier of the loaded model (e.g. ``"lightgbm"``)."""
        return self._model_type

    @property
    def model_path(self) -> str | None:
        """Filesystem path the current model was loaded from."""
        return self._model_path
