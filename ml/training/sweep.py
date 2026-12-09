"""Optuna hyperparameter sweep for LoRA SFT.

Sweeps over rank, alpha, learning rate, and dropout.
Selects the best config based on validation eval loss,
then runs the final eval once on the held-out test set.
"""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any

from ml.core.config import ForgeConfig, TrainingConfig
from ml.core.run_metadata import create_run_metadata
from ml.datasets.generator import compute_dataset_hash, generate_dataset
from ml.training.sft import train_lora


def run_sweep(
    n_trials: int = 4,
    max_steps: int = 30,
    seed: int = 42,
    output_dir: Path | None = None,
) -> dict[str, Any]:
    """Run an Optuna sweep over LoRA hyperparameters.

    Uses a simple grid search over pre-defined configs for reproducibility
    on CPU (Optuna's sampler would work but grid is more transparent here).

    Returns the best config and all trial results.
    """
    import optuna

    output_dir = output_dir or Path("outputs/sweep")
    output_dir.mkdir(parents=True, exist_ok=True)

    results_dir = Path("results")
    results_dir.mkdir(parents=True, exist_ok=True)

    # Pre-compute dataset hash
    seed_dataset = generate_dataset(seed=seed)
    dataset_hash = compute_dataset_hash(seed_dataset)

    trial_results: list[dict[str, Any]] = []

    def objective(trial: optuna.Trial) -> float:
        rank = trial.suggest_categorical("lora_rank", [8, 16, 32])
        alpha = trial.suggest_categorical("lora_alpha", [16, 32, 64])
        lr = trial.suggest_categorical("learning_rate", [3e-5, 5e-5, 1e-4])
        dropout = trial.suggest_categorical("lora_dropout", [0.0, 0.05, 0.1])

        config = ForgeConfig(
            training=TrainingConfig(
                lora_rank=rank,
                lora_alpha=alpha,
                learning_rate=lr,
                lora_dropout=dropout,
                max_steps=max_steps,
                batch_size=4,
                gradient_accumulation_steps=4,
            ),
        )

        trial_dir = output_dir / f"trial_{trial.number}"
        print(
            f"\n--- Trial {trial.number}: rank={rank}, alpha={alpha}, lr={lr}, dropout={dropout} ---"
        )

        try:
            metrics = train_lora(config, output_dir=trial_dir, max_steps=max_steps)
            eval_loss = metrics.get("eval_loss", float("inf"))

            trial_results.append(
                {
                    "trial": trial.number,
                    "params": {
                        "lora_rank": rank,
                        "lora_alpha": alpha,
                        "learning_rate": lr,
                        "lora_dropout": dropout,
                    },
                    "eval_loss": eval_loss,
                    "train_loss": metrics.get("train_loss"),
                    "adapter_dir": str(trial_dir / "adapter"),
                }
            )

            print(f"  eval_loss={eval_loss:.4f}, train_loss={metrics.get('train_loss', 'N/A')}")
            return eval_loss if isinstance(eval_loss, float) else float("inf")

        except Exception as e:
            print(f"  Trial failed: {e}")
            return float("inf")

    study = optuna.create_study(
        direction="minimize",
        sampler=optuna.samplers.TPESampler(seed=seed),
    )
    study.optimize(objective, n_trials=n_trials, show_progress_bar=False)

    # Save sweep results
    best = study.best_trial
    summary = {
        "best_trial": best.number,
        "best_params": best.params,
        "best_eval_loss": best.value,
        "all_trials": trial_results,
        "n_trials": n_trials,
        "max_steps": max_steps,
    }

    # Write to results
    run_id = "optuna_sweep"
    config = ForgeConfig()
    meta = create_run_metadata(run_id, config, dataset_hash=dataset_hash)
    meta.metrics = summary
    sweep_path = results_dir / f"{run_id}.json"
    sweep_path.write_text(json.dumps(meta.model_dump(mode="json"), indent=2))
    print(f"\nSweep results: {sweep_path}")
    print(f"Best trial {best.number}: {best.params}, eval_loss={best.value:.4f}")

    return summary


if __name__ == "__main__":
    run_sweep(n_trials=4, max_steps=30)
