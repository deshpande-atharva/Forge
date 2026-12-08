"""Tests for run metadata writer."""

from __future__ import annotations

import json
from pathlib import Path

from ml.core.config import ForgeConfig
from ml.core.run_metadata import RunTimer, create_run_metadata, get_git_sha, get_hardware_info


def test_git_sha_returns_string() -> None:
    """git SHA is a non-empty string (or 'unknown' in CI)."""
    sha = get_git_sha()
    assert isinstance(sha, str)
    assert len(sha) > 0


def test_hardware_info() -> None:
    """Hardware info dict has expected keys."""
    info = get_hardware_info()
    assert "cpu_count" in info
    assert "python_version" in info


def test_create_run_metadata() -> None:
    """Metadata captures config fields correctly."""
    cfg = ForgeConfig()
    meta = create_run_metadata("test-run-001", cfg, dataset_hash="abc123")
    assert meta.run_id == "test-run-001"
    assert meta.seed == 42
    assert meta.dataset_hash == "abc123"
    assert meta.config_hash == cfg.config_hash()


def test_run_timer_writes_json(tmp_path: Path) -> None:
    """RunTimer writes a valid JSON file on exit."""
    cfg = ForgeConfig()
    meta = create_run_metadata("timer-test", cfg)
    with RunTimer(meta, output_dir=tmp_path):
        meta.metrics["test_metric"] = 0.95
    out_file = tmp_path / "timer-test.json"
    assert out_file.exists()
    data = json.loads(out_file.read_text())
    assert data["run_id"] == "timer-test"
    assert data["metrics"]["test_metric"] == 0.95
    assert data["duration_seconds"] >= 0
