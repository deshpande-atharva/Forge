"""Tests for MLflow-backed model registry."""

from __future__ import annotations

from pathlib import Path

import pytest

from ml.training.mlflow_registry import (
    list_versions,
    register_adapter,
)
from ml.training.registry import AdapterMetadata


@pytest.fixture(autouse=True)
def _mlflow_local(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    """Point MLflow to a temp SQLite DB for each test."""
    db_path = tmp_path / "mlruns.db"
    tracking_uri = f"sqlite:///{db_path}"
    monkeypatch.setenv("MLFLOW_TRACKING_URI", tracking_uri)


class TestMLflowRegistry:
    def test_register_adapter(self, tmp_path: Path) -> None:
        adapter_dir = tmp_path / "adapter"
        adapter_dir.mkdir()
        (adapter_dir / "adapter_model.safetensors").write_bytes(b"fake weights")

        meta = AdapterMetadata(
            adapter_id="test-001",
            run_id="run-001",
            adapter_dir=str(adapter_dir),
            metrics={"task_success": 0.5, "schema_validity": 0.9},
            config_hash="abc123",
            dataset_hash="def456",
            sha256="deadbeef",
            alias="candidate",
        )
        run_id = register_adapter(meta)
        assert run_id is not None
        assert len(run_id) > 0

    def test_list_versions_after_register(self, tmp_path: Path) -> None:
        adapter_dir = tmp_path / "adapter"
        adapter_dir.mkdir()
        (adapter_dir / "adapter_model.safetensors").write_bytes(b"fake")

        meta = AdapterMetadata(
            adapter_id="test-002",
            run_id="run-002",
            adapter_dir=str(adapter_dir),
            metrics={"task_success": 0.6},
            config_hash="abc",
            dataset_hash="def",
            sha256="beef",
            alias="candidate",
        )
        register_adapter(meta)
        versions = list_versions()
        assert len(versions) >= 1

    def test_register_multiple(self, tmp_path: Path) -> None:
        adapter_dir = tmp_path / "adapter"
        adapter_dir.mkdir()
        (adapter_dir / "adapter_model.safetensors").write_bytes(b"fake")

        for i in range(3):
            meta = AdapterMetadata(
                adapter_id=f"test-{i:03d}",
                run_id=f"run-{i:03d}",
                adapter_dir=str(adapter_dir),
                metrics={"task_success": 0.1 * (i + 1)},
                config_hash="abc",
                dataset_hash="def",
                sha256="beef",
                alias="candidate",
            )
            register_adapter(meta)

        versions = list_versions()
        assert len(versions) == 3
