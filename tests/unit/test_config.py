"""Tests for the Forge configuration system."""

from __future__ import annotations

from pathlib import Path

import yaml

from ml.core.config import ForgeConfig, SeedConfig


def test_default_config() -> None:
    """Default config loads without errors."""
    cfg = ForgeConfig()
    assert cfg.device == "cpu"
    assert cfg.seed.global_seed == 42
    assert cfg.model.name == "HuggingFaceTB/SmolLM2-135M-Instruct"


def test_config_hash_deterministic() -> None:
    """Same config always produces the same hash."""
    a = ForgeConfig()
    b = ForgeConfig()
    assert a.config_hash() == b.config_hash()


def test_config_hash_changes() -> None:
    """Different configs produce different hashes."""
    a = ForgeConfig()
    b = ForgeConfig(seed=SeedConfig(global_seed=99))
    assert a.config_hash() != b.config_hash()


def test_from_yaml(tmp_path: Path) -> None:
    """Config loads from YAML file."""
    cfg_data = {"seed": {"global_seed": 123}, "device": "cpu"}
    yaml_path = tmp_path / "config.yaml"
    yaml_path.write_text(yaml.dump(cfg_data))
    cfg = ForgeConfig.from_yaml(yaml_path)
    assert cfg.seed.global_seed == 123


def test_from_yaml_missing_file(tmp_path: Path) -> None:
    """Missing YAML file falls back to defaults."""
    cfg = ForgeConfig.from_yaml(tmp_path / "nope.yaml")
    assert cfg.seed.global_seed == 42


def test_env_override(monkeypatch: object) -> None:
    """Environment variables override defaults."""
    import os

    os.environ["FORGE_DEVICE"] = "cpu"
    try:
        cfg = ForgeConfig()
        assert cfg.device == "cpu"
    finally:
        del os.environ["FORGE_DEVICE"]
