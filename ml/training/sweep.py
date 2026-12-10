"""Optuna hyperparameter sweep for LoRA SFT.

Sweeps over rank, alpha, learning rate, and dropout.
Selects the best config based on validation task success (100-example
sample), recording validation loss too.
"""

from __future__ import annotations

import json
import random
import time
from pathlib import Path
from typing import Any

from ml.core.config import ForgeConfig, TrainingConfig
from ml.core.run_metadata import create_run_metadata
from ml.datasets.generator import compute_dataset_hash, generate_dataset
from ml.training.sft import train_lora


def _eval_task_success_sample(
    adapter_dir: str,
    model_name: str,
    n_samples: int = 100,
    seed: int = 42,
) -> float:
    """Evaluate task success on a validation sample using the adapter.

    Returns task success rate (0.0-1.0).
    """
    from ml.datasets.augmentor import generate_augmented_dataset
    from ml.datasets.dedup import dedup_examples
    from ml.evaluation.inference import InferenceEngine
    from ml.evaluation.metrics import evaluate_example
    from ml.evaluation.model_baselines import _build_messages, parse_tool_calls

    _, eval_raw, _ = generate_augmented_dataset(seed=seed)
    eval_deduped, _ = dedup_examples(eval_raw)

    # Stratified sample
    rng = random.Random(seed + 999)
    sample = rng.sample(eval_deduped, min(n_samples, len(eval_deduped)))

    engine = InferenceEngine(model_name, adapter_path=adapter_dir)
    messages_list = [_build_messages(ex) for ex in sample]
    responses = engine.generate_batch(messages_list, batch_size=16)

    successes = 0
    for ex, resp in zip(sample, responses):
        calls, resp_type = parse_tool_calls(resp)
        result = evaluate_example(ex, calls, resp_type)
        successes += int(result.task_success == 1.0)

    return successes / len(sample)


def run_sweep(
    n_trials: int = 3,
    max_steps: int = 50,
    seed: int = 42,
    output_dir: Path | None = None,
    model_name: str | None = None,
) -> dict[str, Any]:
    """Run an Optuna sweep over LoRA hyperparameters.

    Selects the best config by validation task success (100-example sample),
    recording both task success and validation loss.
    """
    import optuna

    output_dir = output_dir or Path("outputs/sweep")
    output_dir.mkdir(parents=True, exist_ok=True)

    results_dir = Path("results")
    results_dir.mkdir(parents=True, exist_ok=True)

    seed_dataset = generate_dataset(seed=seed)
    dataset_hash = compute_dataset_hash(seed_dataset)

    resolved_model = model_name or "Qwen/Qwen2.5-0.5B-Instruct"

    trial_results: list[dict[str, Any]] = []

    def objective(trial: optuna.Trial) -> float:
        rank = trial.suggest_categorical("lora_rank", [8, 16, 32])
        alpha = trial.suggest_categorical("lora_alpha", [16, 32, 64])
        lr = trial.suggest_categorical("learning_rate", [3e-5, 5e-5, 1e-4])
        dropout = trial.suggest_categorical("lora_dropout", [0.0, 0.05, 0.1])

        config = ForgeConfig(
            model={"name": resolved_model},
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
            t0 = time.monotonic()
            metrics = train_lora(config, output_dir=trial_dir, max_steps=max_steps)
            train_time = time.monotonic() - t0
            eval_loss = metrics.get("eval_loss", float("inf"))

            # Evaluate task success on validation sample
            adapter_dir = str(trial_dir / "adapter")
            val_task_success = _eval_task_success_sample(
                adapter_dir, resolved_model, n_samples=100, seed=seed
            )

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
                    "val_task_success": val_task_success,
                    "train_time_seconds": round(train_time, 1),
                    "epochs": metrics.get("epochs"),
                    "steps": metrics.get("train_steps"),
                    "dataset_size": metrics.get("dataset_size"),
                    "adapter_dir": adapter_dir,
                }
            )

            print(
                f"  eval_loss={eval_loss:.4f}, val_task_success={val_task_success:.2%}, "
                f"train_time={train_time:.0f}s"
            )

            # Optuna maximizes negative loss or minimizes loss;
            # we want to maximize task success
            return -val_task_success  # negative because Optuna minimizes by default

        except Exception as e:
            print(f"  Trial failed: {e}")
            return 0.0  # worst possible (Optuna minimizes, so 0 = no success)

    study = optuna.create_study(
        direction="minimize",  # minimizing -task_success = maximizing task_success
        sampler=optuna.samplers.TPESampler(seed=seed),
    )
    study.optimize(objective, n_trials=n_trials, show_progress_bar=False)

    # Find best by task_success
    best_trial = max(trial_results, key=lambda t: t.get("val_task_success", 0))

    summary = {
        "best_trial": best_trial["trial"],
        "best_params": best_trial["params"],
        "best_eval_loss": best_trial["eval_loss"],
        "best_val_task_success": best_trial["val_task_success"],
        "all_trials": trial_results,
        "n_trials": n_trials,
        "max_steps": max_steps,
        "model_name": resolved_model,
    }

    run_id = "optuna_sweep"
    config = ForgeConfig()
    meta = create_run_metadata(run_id, config, dataset_hash=dataset_hash)
    meta.metrics = summary
    meta.model_name = resolved_model
    sweep_path = results_dir / f"{run_id}.json"
    sweep_path.write_text(json.dumps(meta.model_dump(mode="json"), indent=2))

    print(f"\nBest trial {best_trial['trial']}: {best_trial['params']}")
    print(f"  val_task_success={best_trial['val_task_success']:.2%}")
    print(f"  eval_loss={best_trial['eval_loss']:.4f}")
    print(f"Sweep results: {sweep_path}")

    return summary


if __name__ == "__main__":
    run_sweep(n_trials=3, max_steps=50)
