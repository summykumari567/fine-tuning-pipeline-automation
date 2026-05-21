"""Thin wrapper around MLflow."""

from __future__ import annotations

import logging
import os
from contextlib import AbstractContextManager
from typing import Any

import mlflow

logger = logging.getLogger(__name__)


class MLflowTracker(AbstractContextManager):
    def __init__(
        self,
        experiment: str = "ft-pipeline",
        run_name: str | None = None,
        tracking_uri: str | None = None,
        nested: bool = False,
    ):
        self.experiment = experiment
        self.run_name = run_name
        self.tracking_uri = tracking_uri or os.getenv("MLFLOW_TRACKING_URI", "./mlruns")
        self.nested = nested
        self._run = None

    def __enter__(self) -> "MLflowTracker":
        mlflow.set_tracking_uri(self.tracking_uri)
        mlflow.set_experiment(self.experiment)
        self._run = mlflow.start_run(run_name=self.run_name, nested=self.nested)
        logger.info("MLflow run started: %s (id=%s)",
                    self.run_name, self._run.info.run_id)
        return self

    def __exit__(self, exc_type, exc, tb) -> None:
        status = "FAILED" if exc_type else "FINISHED"
        mlflow.end_run(status=status)

    def log_params(self, params: dict[str, Any]) -> None:
        safe = {k: v for k, v in params.items() if v is not None}
        mlflow.log_params(safe)

    def log_metric(self, key: str, value: float, step: int | None = None) -> None:
        mlflow.log_metric(key, value, step=step)

    def log_metrics(self, metrics: dict[str, float], step: int | None = None) -> None:
        mlflow.log_metrics(metrics, step=step)

    def log_artifact(self, local_path: str, artifact_path: str | None = None) -> None:
        mlflow.log_artifact(local_path, artifact_path=artifact_path)

    def log_artifacts(self, local_dir: str, artifact_path: str | None = None) -> None:
        mlflow.log_artifacts(local_dir, artifact_path=artifact_path)

    @property
    def run_id(self) -> str | None:
        return self._run.info.run_id if self._run else None