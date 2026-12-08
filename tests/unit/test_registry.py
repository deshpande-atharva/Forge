"""Tests for model registry and promotion gates."""

from __future__ import annotations

from pathlib import Path

from ml.training.registry import (
    AdapterMetadata,
    LocalRegistry,
    check_promotion_gate,
    compute_adapter_sha256,
)


class TestPromotionGate:
    def test_promotes_when_all_checks_pass(self) -> None:
        candidate = {
            "aggregate": {
                "task_success": {"value": 0.50},
                "schema_validity": {"value": 0.95},
            }
        }
        result = check_promotion_gate(candidate, champion_metrics=None)
        assert result.promoted
        assert "passed" in result.reason.lower()

    def test_rejects_low_schema_validity(self) -> None:
        candidate = {
            "aggregate": {
                "task_success": {"value": 0.50},
                "schema_validity": {"value": 0.50},  # below 0.80 threshold
            }
        }
        result = check_promotion_gate(candidate, champion_metrics=None)
        assert not result.promoted
        assert "schema_validity" in result.reason

    def test_rejects_when_champion_is_better(self) -> None:
        candidate = {
            "aggregate": {
                "task_success": {"value": 0.30},
                "schema_validity": {"value": 0.90},
            }
        }
        champion = {
            "aggregate": {
                "task_success": {"value": 0.50},
                "schema_validity": {"value": 0.90},
            }
        }
        result = check_promotion_gate(candidate, champion)
        assert not result.promoted

    def test_promotes_when_beating_champion(self) -> None:
        candidate = {
            "aggregate": {
                "task_success": {"value": 0.60},
                "schema_validity": {"value": 0.90},
            }
        }
        champion = {
            "aggregate": {
                "task_success": {"value": 0.50},
                "schema_validity": {"value": 0.90},
            }
        }
        result = check_promotion_gate(candidate, champion)
        assert result.promoted

    def test_rejects_v1_regression(self) -> None:
        candidate = {
            "aggregate": {
                "task_success": {"value": 0.60},
                "schema_validity": {"value": 0.90},
            },
            "v1_task_success": 0.30,
        }
        champion = {
            "aggregate": {
                "task_success": {"value": 0.50},
                "schema_validity": {"value": 0.90},
            },
            "v1_task_success": 0.50,
        }
        result = check_promotion_gate(candidate, champion)
        assert not result.promoted
        assert "v1_regression" in result.reason

    def test_accepts_small_v1_regression(self) -> None:
        candidate = {
            "aggregate": {
                "task_success": {"value": 0.60},
                "schema_validity": {"value": 0.90},
            },
            "v1_task_success": 0.49,
        }
        champion = {
            "aggregate": {
                "task_success": {"value": 0.50},
                "schema_validity": {"value": 0.90},
            },
            "v1_task_success": 0.50,
        }
        result = check_promotion_gate(candidate, champion)
        assert result.promoted  # 1pp regression is within 2pp tolerance

    def test_gate_result_has_checks(self) -> None:
        candidate = {"task_success": 0.50, "schema_validity": 0.90}
        result = check_promotion_gate(candidate, champion_metrics=None)
        assert len(result.checks) >= 2


class TestLocalRegistry:
    def test_register_and_get(self, tmp_path: Path) -> None:
        registry = LocalRegistry(registry_dir=tmp_path / "registry")
        meta = AdapterMetadata(
            adapter_id="test-001",
            run_id="run-001",
            adapter_dir=str(tmp_path),
            metrics={"task_success": 0.5},
            config_hash="abc",
            dataset_hash="def",
            sha256="deadbeef",
        )
        registry.register(meta)
        entry = registry.get("test-001")
        assert entry is not None
        assert entry["adapter_id"] == "test-001"

    def test_get_by_alias(self, tmp_path: Path) -> None:
        registry = LocalRegistry(registry_dir=tmp_path / "registry")
        meta = AdapterMetadata(
            adapter_id="test-001",
            run_id="run-001",
            adapter_dir=str(tmp_path),
            metrics={},
            config_hash="abc",
            dataset_hash="def",
            sha256="deadbeef",
            alias="champion",
        )
        registry.register(meta)
        champ = registry.get_by_alias("champion")
        assert champ is not None
        assert champ["adapter_id"] == "test-001"

    def test_promote_demotes_old_champion(self, tmp_path: Path) -> None:
        registry = LocalRegistry(registry_dir=tmp_path / "registry")
        for i, alias in [(1, "champion"), (2, "candidate")]:
            registry.register(
                AdapterMetadata(
                    adapter_id=f"test-{i:03d}",
                    run_id=f"run-{i:03d}",
                    adapter_dir=str(tmp_path),
                    metrics={},
                    config_hash="abc",
                    dataset_hash="def",
                    sha256="deadbeef",
                    alias=alias,
                )
            )

        registry.promote("test-002")
        assert registry.get("test-002")["alias"] == "champion"
        assert registry.get("test-001")["alias"] == "archived"

    def test_list_all(self, tmp_path: Path) -> None:
        registry = LocalRegistry(registry_dir=tmp_path / "registry")
        for i in range(3):
            registry.register(
                AdapterMetadata(
                    adapter_id=f"test-{i:03d}",
                    run_id=f"run-{i:03d}",
                    adapter_dir=str(tmp_path),
                    metrics={},
                    config_hash="abc",
                    dataset_hash="def",
                    sha256="deadbeef",
                )
            )
        assert len(registry.list_all()) == 3

    def test_persistence(self, tmp_path: Path) -> None:
        reg_dir = tmp_path / "registry"
        registry1 = LocalRegistry(registry_dir=reg_dir)
        registry1.register(
            AdapterMetadata(
                adapter_id="test-001",
                run_id="run-001",
                adapter_dir=str(tmp_path),
                metrics={},
                config_hash="abc",
                dataset_hash="def",
                sha256="deadbeef",
            )
        )
        # Load from same dir
        registry2 = LocalRegistry(registry_dir=reg_dir)
        assert registry2.get("test-001") is not None

    def test_sha256_on_real_files(self, tmp_path: Path) -> None:
        # Create a fake safetensors file
        fake_file = tmp_path / "adapter_model.safetensors"
        fake_file.write_bytes(b"fake adapter weights for testing")
        sha = compute_adapter_sha256(tmp_path)
        assert len(sha) == 64  # SHA-256 hex digest
        # Should be deterministic
        assert sha == compute_adapter_sha256(tmp_path)
