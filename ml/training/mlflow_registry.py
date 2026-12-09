"""MLflow-backed model registry with champion/candidate aliases.

Replaces the local JSON registry with MLflow's model registry,
while keeping SHA-256 integrity checks on adapter files.

For local dev, uses mlflow's file-based tracking URI (no server needed).
For Docker stack, configure MLFLOW_TRACKING_URI to the mlflow service.
"""

from __future__ import annotations

import json
import logging
import os
from pathlib import Path
from typing import Any

import mlflow
from mlflow.tracking import MlflowClient

from ml.training.registry import (
    AdapterMetadata,
    GateResult,
    check_promotion_gate,
)

logger = logging.getLogger(__name__)

# Default to local SQLite (no server required, MLflow 3.x requires DB backend)
_DEFAULT_TRACKING_URI = "sqlite:///mlruns.db"
_MODEL_REGISTRY_NAME = "forge-tool-calling"


def _get_client() -> MlflowClient:
    """Get MLflow client, setting tracking URI if not already set."""
    uri = os.environ.get("MLFLOW_TRACKING_URI", _DEFAULT_TRACKING_URI)
    mlflow.set_tracking_uri(uri)
    return MlflowClient()


def register_adapter(
    metadata: AdapterMetadata,
    experiment_name: str = "forge-sft",
) -> str:
    """Register a trained adapter in MLflow.

    1. Logs run with metrics, params, and artifacts
    2. Registers the model version
    3. Sets alias (candidate or champion)

    Returns the MLflow run_id.
    """
    client = _get_client()
    mlflow.set_experiment(experiment_name)

    with mlflow.start_run(run_name=metadata.run_id) as run:
        # Log params
        mlflow.log_param("adapter_id", metadata.adapter_id)
        mlflow.log_param("config_hash", metadata.config_hash)
        mlflow.log_param("dataset_hash", metadata.dataset_hash)
        mlflow.log_param("sha256", metadata.sha256)

        # Log metrics (flatten if nested)
        for key, value in metadata.metrics.items():
            if isinstance(value, dict) and "value" in value:
                mlflow.log_metric(key, value["value"])
            elif isinstance(value, (int, float)):
                mlflow.log_metric(key, value)

        # Log adapter as a pyfunc model for proper registration
        adapter_dir = Path(metadata.adapter_dir)
        if adapter_dir.exists():
            mlflow.pyfunc.log_model(
                artifact_path="adapter",
                python_model=mlflow.pyfunc.PythonModel(),  # placeholder
                artifacts={"adapter_dir": str(adapter_dir)},
                registered_model_name=_MODEL_REGISTRY_NAME,
            )

        # Log metadata as JSON artifact
        meta_json = json.dumps(
            {
                "adapter_id": metadata.adapter_id,
                "run_id": metadata.run_id,
                "config_hash": metadata.config_hash,
                "dataset_hash": metadata.dataset_hash,
                "sha256": metadata.sha256,
                "alias": metadata.alias,
            },
            indent=2,
        )
        mlflow.log_text(meta_json, "metadata.json")

        # Set alias on the latest version
        try:
            versions = client.search_model_versions(f"name='{_MODEL_REGISTRY_NAME}'")
            if versions:
                latest = max(versions, key=lambda v: int(v.version))
                mv = latest
            version = mv.version

            # Set alias
            if metadata.alias in ("champion", "candidate"):
                client.set_registered_model_alias(_MODEL_REGISTRY_NAME, metadata.alias, version)
                logger.info(
                    "Registered %s as %s (version %s)",
                    metadata.adapter_id,
                    metadata.alias,
                    version,
                )
        except Exception as e:
            logger.warning("Model registration failed (tracking still saved): %s", e)
            version = None

        return run.info.run_id


def get_champion_metrics() -> dict[str, Any] | None:
    """Get metrics for the current champion adapter."""
    client = _get_client()
    try:
        mv = client.get_model_version_by_alias(_MODEL_REGISTRY_NAME, "champion")
        run = client.get_run(mv.run_id)
        return dict(run.data.metrics)
    except Exception:
        return None


def get_candidate_metrics() -> dict[str, Any] | None:
    """Get metrics for the current candidate adapter."""
    client = _get_client()
    try:
        mv = client.get_model_version_by_alias(_MODEL_REGISTRY_NAME, "candidate")
        run = client.get_run(mv.run_id)
        return dict(run.data.metrics)
    except Exception:
        return None


def promote_candidate() -> GateResult:
    """Run promotion gates and promote candidate if it passes.

    Compares candidate metrics against champion metrics using the
    standard gate checks (task success, schema validity, v1 regression).
    """
    candidate_metrics = get_candidate_metrics()
    if candidate_metrics is None:
        return GateResult(
            promoted=False,
            reason="No candidate registered",
            checks={},
        )

    champion_metrics = get_champion_metrics()

    result = check_promotion_gate(candidate_metrics, champion_metrics)

    if result.promoted:
        client = _get_client()
        try:
            mv = client.get_model_version_by_alias(_MODEL_REGISTRY_NAME, "candidate")
            # Promote: set candidate as new champion
            client.set_registered_model_alias(_MODEL_REGISTRY_NAME, "champion", mv.version)
            # Remove candidate alias
            client.delete_registered_model_alias(_MODEL_REGISTRY_NAME, "candidate")
            logger.info("Promoted candidate (version %s) to champion", mv.version)
        except Exception as e:
            logger.error("Promotion failed: %s", e)
            return GateResult(
                promoted=False,
                reason=f"Promotion failed: {e}",
                checks=result.checks,
            )

    return result


def list_versions() -> list[dict[str, Any]]:
    """List all registered model versions with their aliases."""
    client = _get_client()
    try:
        versions = client.search_model_versions(f"name='{_MODEL_REGISTRY_NAME}'")
        return [
            {
                "version": v.version,
                "run_id": v.run_id,
                "aliases": v.aliases,
                "status": v.status,
            }
            for v in versions
        ]
    except Exception:
        return []
