"""Run metadata writer: captures everything needed to reproduce a result."""

from __future__ import annotations

import json
import platform
import subprocess
import time
from datetime import UTC, datetime
from pathlib import Path
from typing import TYPE_CHECKING, Any

from pydantic import BaseModel, Field

if TYPE_CHECKING:
    from ml.core.config import ForgeConfig


class RunMetadata(BaseModel):
    """Immutable record of a single experiment run."""

    run_id: str
    timestamp: str = Field(default_factory=lambda: datetime.now(UTC).isoformat())
    git_sha: str = ""
    config_hash: str = ""
    seed: int = 42
    model_name: str = ""
    model_revision: str = ""
    dataset_hash: str = ""
    hardware: dict[str, Any] = Field(default_factory=dict)
    metrics: dict[str, Any] = Field(default_factory=dict)
    duration_seconds: float = 0.0
    extra: dict[str, Any] = Field(default_factory=dict)


def get_git_sha() -> str:
    """Get current git commit SHA."""
    try:
        result = subprocess.run(
            ["git", "rev-parse", "HEAD"],
            capture_output=True,
            text=True,
            check=True,
            timeout=5,
        )
        return result.stdout.strip()
    except (subprocess.CalledProcessError, FileNotFoundError, subprocess.TimeoutExpired):
        return "unknown"


def get_hardware_info() -> dict[str, Any]:
    """Collect hardware info for reproducibility.

    Captures CPU info always, plus torch/CUDA/GPU details when available.
    """
    import os

    info: dict[str, Any] = {
        "platform": platform.platform(),
        "processor": platform.processor(),
        "python_version": platform.python_version(),
        "cpu_count": os.cpu_count(),
    }

    try:
        import torch

        info["torch_version"] = torch.__version__
        info["cuda_available"] = torch.cuda.is_available()
        if torch.cuda.is_available():
            info["cuda_version"] = torch.version.cuda
            info["gpu_name"] = torch.cuda.get_device_name(0)
            info["gpu_count"] = torch.cuda.device_count()
    except ImportError:
        pass

    # Detect cloud runtime
    from ml.core.runtime import detect_runtime

    runtime = detect_runtime()
    if runtime == "colab":
        info["runtime"] = "google_colab"
        info["torch_source"] = "colab_preinstalled"
    elif runtime == "kaggle":
        info["runtime"] = "kaggle"
        info["torch_source"] = "kaggle_preinstalled"
    else:
        info["runtime"] = "local"

    return info


def create_run_metadata(
    run_id: str,
    config: ForgeConfig,
    dataset_hash: str = "",
    model_name: str | None = None,
) -> RunMetadata:
    """Create metadata for a new run.

    model_name overrides config.model.name when the actual model differs
    (e.g. Colab jobs using Qwen while config defaults to SmolLM2).
    """
    return RunMetadata(
        run_id=run_id,
        git_sha=get_git_sha(),
        config_hash=config.config_hash(),
        seed=config.seed.global_seed,
        model_name=model_name or config.model.name,
        model_revision=config.model.revision,
        dataset_hash=dataset_hash,
        hardware=get_hardware_info(),
    )


class RunTimer:
    """Context manager that times a run and writes metadata to results/."""

    def __init__(self, metadata: RunMetadata, output_dir: Path | None = None) -> None:
        self.metadata = metadata
        self.output_dir = output_dir or Path("results")
        self._start: float = 0.0

    def __enter__(self) -> RunMetadata:
        self._start = time.monotonic()
        return self.metadata

    def __exit__(self, *exc: Any) -> None:
        self.metadata.duration_seconds = round(time.monotonic() - self._start, 3)
        self.output_dir.mkdir(parents=True, exist_ok=True)
        path = self.output_dir / f"{self.metadata.run_id}.json"
        path.write_text(json.dumps(self.metadata.model_dump(mode="json"), indent=2))
