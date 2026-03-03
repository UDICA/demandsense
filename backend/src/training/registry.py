"""MLflow model registry wrapper.

Provides a high-level interface over the MLflow tracking and model registry
APIs.  Handles experiment creation, training-run logging, model registration,
stage transitions (staging -> production), and training history queries.

For reproducibility every training run records a SHA-256 hash of the training
DataFrame so a model can always be traced back to the exact data it was
trained on.
"""

from __future__ import annotations

import hashlib
import logging

import mlflow
import pandas as pd
from mlflow.tracking import MlflowClient

from src.forecasting.base import TrainingResult

logger = logging.getLogger(__name__)


class ModelRegistry:
    """Wrapper around MLflow for model versioning and lifecycle management.

    Args:
        tracking_uri: MLflow tracking server URI (``http://...``) or a
            ``file://`` path for local development.
        experiment_name: Name of the MLflow experiment to log runs under.
    """

    def __init__(
        self,
        tracking_uri: str,
        experiment_name: str = "demandsense",
    ) -> None:
        mlflow.set_tracking_uri(tracking_uri)
        self.client = MlflowClient(tracking_uri)
        self.experiment_name = experiment_name

        exp = mlflow.get_experiment_by_name(experiment_name)
        if exp is None:
            self.experiment_id: str = mlflow.create_experiment(experiment_name)
        else:
            self.experiment_id = exp.experiment_id

    # ── Run logging ──────────────────────────────────────────────────────

    def log_training_run(
        self,
        training_result: TrainingResult,
        model_path: str,
        training_data_hash: str | None = None,
    ) -> str:
        """Log a completed training run to MLflow.

        Records hyperparameters, evaluation metrics, and the serialised model
        artifact so every training run is fully reproducible and auditable.

        Args:
            training_result: Outcome returned by a forecaster's ``train()``
                method.
            model_path: Filesystem path to the saved model artifact.
            training_data_hash: Optional SHA-256 prefix of the training data
                for lineage tracking.

        Returns:
            The MLflow ``run_id`` for the new run.
        """
        with mlflow.start_run(experiment_id=self.experiment_id) as run:
            # Hyperparameters (stringify values for MLflow compatibility).
            safe_params = {k: str(v) for k, v in training_result.hyperparameters.items()}
            mlflow.log_params(safe_params)
            mlflow.log_param("model_type", training_result.model_type)
            mlflow.log_param("training_rows", str(training_result.training_rows))
            if training_data_hash:
                mlflow.log_param("training_data_hash", training_data_hash)

            # Metrics.
            for key, value in training_result.metrics.items():
                mlflow.log_metric(key, value)

            # Model artifact.
            mlflow.log_artifact(model_path)

            return run.info.run_id

    # ── Model registration and promotion ────────────────────────────────

    def register_model(
        self,
        run_id: str,
        model_name: str = "demandsense-forecaster",
    ) -> str | None:
        """Register a model version from a logged run.

        Model registration requires a database-backed MLflow store; when using
        a file-based tracking URI this operation will fail gracefully and
        return ``None``.

        Args:
            run_id: MLflow run ID whose artifact should be registered.
            model_name: Registered model name in the MLflow registry.

        Returns:
            The version string of the newly registered model, or ``None`` if
            registration is not supported by the current backend.
        """
        try:
            result = mlflow.register_model(
                model_uri=f"runs:/{run_id}/model",
                name=model_name,
            )
            return result.version
        except Exception:  # noqa: BLE001
            logger.warning(
                "Model registration failed (file-based backend does not "
                "support the model registry). Skipping."
            )
            return None

    def get_production_model_version(
        self,
        model_name: str = "demandsense-forecaster",
    ) -> str | None:
        """Get the version string of the current production model.

        Args:
            model_name: Registered model name.

        Returns:
            Version string, or ``None`` if no production model is found or the
            registry is unavailable.
        """
        try:
            versions = self.client.get_latest_versions(model_name)
            for v in versions:
                if v.current_stage == "Production":
                    return v.version
            return None
        except Exception:  # noqa: BLE001
            return None

    def promote_to_production(
        self,
        model_name: str,
        version: str,
    ) -> None:
        """Transition a model version to the *Production* stage.

        The previously active production version (if any) is archived
        automatically.

        Args:
            model_name: Registered model name.
            version: Version to promote.
        """
        try:
            self.client.transition_model_version_stage(
                name=model_name,
                version=version,
                stage="Production",
                archive_existing_versions=True,
            )
        except Exception:  # noqa: BLE001
            logger.warning(
                "Stage transition failed (file-based backend does not "
                "support model stages). Skipping."
            )

    # ── History queries ──────────────────────────────────────────────────

    def get_training_history(self, max_results: int = 20) -> list[dict[str, object]]:
        """Return recent training runs with their metrics and parameters.

        Args:
            max_results: Maximum number of runs to return.

        Returns:
            List of dicts, each containing ``run_id``, ``start_time``,
            ``metrics``, ``params``, and ``status``.
        """
        runs = self.client.search_runs(
            experiment_ids=[self.experiment_id],
            order_by=["start_time DESC"],
            max_results=max_results,
        )
        history: list[dict[str, object]] = []
        for run in runs:
            history.append({
                "run_id": run.info.run_id,
                "start_time": run.info.start_time,
                "metrics": dict(run.data.metrics),
                "params": dict(run.data.params),
                "status": run.info.status,
            })
        return history

    # ── Utilities ────────────────────────────────────────────────────────

    @staticmethod
    def compute_data_hash(df: pd.DataFrame) -> str:
        """Compute a truncated SHA-256 hash of a DataFrame.

        The hash captures row ordering and values so two DataFrames produce
        the same hash only if they are identical.

        Args:
            df: Any pandas DataFrame.

        Returns:
            A 16-character hex digest prefix.
        """
        content = pd.util.hash_pandas_object(df).values.tobytes()
        return hashlib.sha256(content).hexdigest()[:16]
