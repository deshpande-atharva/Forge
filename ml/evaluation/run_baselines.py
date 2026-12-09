"""Run baseline evaluations on the full augmented eval set.

Usage: uv run python -m ml.evaluation.run_baselines [--model]

Baselines:
1. rule_based: keyword matching (fast, no model)
2. random: random tool selection (fast, no model)
3. first_tool: always picks first tool (fast, no model)
4. zero_shot: base SmolLM2-135M-Instruct with no fine-tuning (slow, needs model)

Pass --model to include the zero_shot baseline (requires model download).
"""

from __future__ import annotations

import sys
from pathlib import Path
from typing import Any

from ml.core.config import ForgeConfig
from ml.core.run_metadata import RunTimer, create_run_metadata
from ml.datasets.augmentor import generate_augmented_dataset
from ml.datasets.generator import compute_dataset_hash, generate_dataset
from ml.datasets.models import ExampleCategory, TrainingExample
from ml.evaluation.baselines import first_tool_predict, random_predict, rule_based_predict
from ml.evaluation.metrics import EvalResult, MetricSummary, compute_metrics, evaluate_example


def _run_baseline(
    name: str,
    predict_fn: Any,
    eval_examples: list[TrainingExample],
) -> list[EvalResult]:
    """Run a baseline on all eval examples."""
    results = []
    for i, ex in enumerate(eval_examples):
        predicted_calls, response_type = predict_fn(ex)
        result = evaluate_example(ex, predicted_calls, response_type)
        results.append(result)
        if (i + 1) % 100 == 0:
            print(f"    {i + 1}/{len(eval_examples)}...")
    return results


def _metrics_to_dict(metrics: list[MetricSummary]) -> dict[str, Any]:
    """Convert metrics to a serializable dict."""
    return {
        m.name: {
            "value": m.value,
            "ci_95_lower": m.ci_lower,
            "ci_95_upper": m.ci_upper,
            "n": m.n,
        }
        for m in metrics
    }


def _run_and_save(
    baseline_name: str,
    predict_fn: Any,
    eval_set: list[TrainingExample],
    config: ForgeConfig,
    dataset_hash: str,
    output_dir: Path,
) -> None:
    """Run one baseline and save results."""
    run_id = f"baseline_{baseline_name}"
    meta = create_run_metadata(run_id, config, dataset_hash=dataset_hash)

    with RunTimer(meta, output_dir=output_dir):
        print(f"\nRunning {baseline_name} baseline on {len(eval_set)} examples...")
        results = _run_baseline(baseline_name, predict_fn, eval_set)

        aggregate = compute_metrics(results)
        meta.metrics["aggregate"] = _metrics_to_dict(aggregate)

        per_category: dict[str, Any] = {}
        for cat in ExampleCategory:
            cat_metrics = compute_metrics(results, category=cat.value)
            if cat_metrics:
                per_category[cat.value] = _metrics_to_dict(cat_metrics)
        meta.metrics["per_category"] = per_category
        meta.metrics["eval_count"] = len(eval_set)

        task_success = next((m for m in aggregate if m.name == "task_success"), None)
        tool_acc = next((m for m in aggregate if m.name == "tool_selection_accuracy"), None)
        if task_success and tool_acc:
            print(
                f"  Task success: {task_success.value:.2%} "
                f"[{task_success.ci_lower:.2%}, {task_success.ci_upper:.2%}]"
            )
            print(
                f"  Tool selection: {tool_acc.value:.2%} "
                f"[{tool_acc.ci_lower:.2%}, {tool_acc.ci_upper:.2%}]"
            )

    print(f"  Results written to {output_dir}/{run_id}.json")


def main() -> None:
    config = ForgeConfig()
    include_model = "--model" in sys.argv

    # Use augmented dataset
    print("Generating augmented dataset...")
    _train, eval_set, _v2_eval = generate_augmented_dataset(seed=config.seed.global_seed)

    # Also compute hash from seed dataset for metadata
    seed_dataset = generate_dataset(seed=config.seed.global_seed)
    dataset_hash = compute_dataset_hash(seed_dataset)

    print(f"Eval set: {len(eval_set)} examples")
    output_dir = Path("results")

    # Fast baselines (no model needed)
    fast_baselines: dict[str, Any] = {
        "rule_based": rule_based_predict,
        "random": random_predict,
        "first_tool": first_tool_predict,
    }

    for name, fn in fast_baselines.items():
        _run_and_save(name, fn, eval_set, config, dataset_hash, output_dir)

    if include_model:
        print("\n--- Model-based baselines (requires model download) ---")
        from ml.evaluation.model_baselines import zero_shot_predict

        _run_and_save("zero_shot", zero_shot_predict, eval_set, config, dataset_hash, output_dir)

    print("\nDone.")


if __name__ == "__main__":
    main()
