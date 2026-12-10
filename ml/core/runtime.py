"""Runtime detection and results path management.

Auto-detects Colab, Kaggle, or local environments and provides a
consistent RESULTS_ROOT for adapters, checkpoints, and results.
"""

from __future__ import annotations

import os
from pathlib import Path


def detect_runtime() -> str:
    """Detect the current runtime environment."""
    if "COLAB_RELEASE_TAG" in os.environ or "COLAB_GPU" in os.environ:
        return "colab"
    if "KAGGLE_KERNEL_RUN_TYPE" in os.environ or os.path.exists("/kaggle"):
        return "kaggle"
    return "local"


def get_results_root(override: str | None = None) -> Path:
    """Get the results root directory for the current runtime.

    Colab  → /content/drive/MyDrive/forge_results (persistent via Drive)
    Kaggle → /kaggle/working/forge_results (wiped between sessions)
    Local  → ./results
    """
    if override:
        root = Path(override)
    else:
        runtime = detect_runtime()
        if runtime == "colab":
            root = Path("/content/drive/MyDrive/forge_results")
        elif runtime == "kaggle":
            root = Path("/kaggle/working/forge_results")
        else:
            root = Path("results")

    root.mkdir(parents=True, exist_ok=True)
    return root


def get_adapters_dir(results_root: Path | None = None) -> Path:
    """Get the adapters subdirectory under results root."""
    root = results_root or get_results_root()
    d = root / "adapters"
    d.mkdir(parents=True, exist_ok=True)
    return d


def is_job_done(job_id: str, results_root: Path | None = None) -> bool:
    """Check if a job's results JSON exists."""
    root = results_root or get_results_root()
    return (root / f"{job_id}.json").exists()
