"""Forge configuration system built on pydantic-settings.

Loads config from YAML files, environment variables (FORGE_ prefix), and CLI overrides.
All settings are validated and typed.
"""

from __future__ import annotations

import hashlib
import json
from pathlib import Path
from typing import Any, Literal

import yaml
from pydantic import BaseModel
from pydantic_settings import BaseSettings, SettingsConfigDict


class SeedConfig(BaseModel):
    """Reproducibility seeds."""

    global_seed: int = 42
    numpy_seed: int | None = None  # defaults to global_seed
    torch_seed: int | None = None  # defaults to global_seed


class ModelConfig(BaseModel):
    """Model specification."""

    name: str = "HuggingFaceTB/SmolLM2-135M-Instruct"
    revision: str = "main"
    license: str = "Apache-2.0"
    dtype: Literal["float32", "bfloat16"] = "float32"


class TrainingConfig(BaseModel):
    """Training hyperparameters."""

    learning_rate: float = 5e-5
    batch_size: int = 4
    max_steps: int = 100
    warmup_steps: int = 10
    lora_rank: int = 16
    lora_alpha: int = 32
    lora_dropout: float = 0.05
    gradient_accumulation_steps: int = 4
    max_seq_length: int = 512
    weight_decay: float = 0.01


class DataConfig(BaseModel):
    """Dataset paths and parameters."""

    data_dir: Path = Path("data")
    output_dir: Path = Path("results")
    cache_dir: Path = Path(".cache")


class ForgeConfig(BaseSettings):
    """Root configuration for all Forge components."""

    model_config = SettingsConfigDict(
        env_prefix="FORGE_",
        env_nested_delimiter="__",
        extra="ignore",
    )

    seed: SeedConfig = SeedConfig()
    model: ModelConfig = ModelConfig()
    training: TrainingConfig = TrainingConfig()
    data: DataConfig = DataConfig()
    device: Literal["cpu", "cuda"] = "cpu"
    log_level: Literal["DEBUG", "INFO", "WARNING", "ERROR"] = "INFO"

    @classmethod
    def from_yaml(cls, path: Path, **overrides: Any) -> ForgeConfig:
        """Load config from a YAML file with optional overrides."""
        if path.exists():
            with open(path) as f:
                data = yaml.safe_load(f) or {}
        else:
            data = {}
        data.update(overrides)
        return cls(**data)

    def config_hash(self) -> str:
        """Deterministic hash of this config for run tracking."""
        raw = json.dumps(self.model_dump(mode="json"), sort_keys=True)
        return hashlib.sha256(raw.encode()).hexdigest()[:12]
