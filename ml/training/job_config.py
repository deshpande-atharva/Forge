"""Training job configuration: compute steps from epochs and dataset size.

Shared by the Colab and Kaggle runners to ensure consistent training
parameters across all jobs.
"""

from __future__ import annotations

import math
from dataclasses import dataclass


@dataclass
class TrainingJobConfig:
    """Computed training parameters for a single job."""

    dataset_size: int
    batch_size: int
    gradient_accumulation_steps: int
    epochs: float
    steps: int
    effective_batch: int

    def print_summary(self, job_id: str) -> None:
        print(
            f"  {job_id}: {self.dataset_size} examples, "
            f"effective_batch={self.effective_batch}, "
            f"{self.epochs} epochs = {self.steps} steps"
        )


def compute_training_steps(
    dataset_size: int,
    batch_size: int = 8,
    gradient_accumulation_steps: int = 4,
    epochs: float = 1.0,
) -> TrainingJobConfig:
    """Compute max_steps from epochs and dataset size.

    steps = ceil(epochs * dataset_size / effective_batch)
    """
    effective_batch = batch_size * gradient_accumulation_steps
    steps = math.ceil(epochs * dataset_size / effective_batch)
    return TrainingJobConfig(
        dataset_size=dataset_size,
        batch_size=batch_size,
        gradient_accumulation_steps=gradient_accumulation_steps,
        epochs=epochs,
        steps=steps,
        effective_batch=effective_batch,
    )


def get_job_training_config(
    job_config: dict,
    dataset_sizes: dict[str, int],
) -> TrainingJobConfig:
    """Get training config for a specific job, using YAML defaults.

    dataset_sizes maps dataset names to their row counts:
      {"v1": 3007, "v2_only": 435, "v2_replay": 880, "full_retrain": 3442, "sweep_subsample": 1000}
    """
    defaults = job_config.get("training_defaults", {})
    bs = defaults.get("batch_size", 8)
    ga = defaults.get("gradient_accumulation_steps", 4)
    epochs = defaults.get("epochs", 1)
    return lambda ds_size: compute_training_steps(ds_size, bs, ga, epochs)
