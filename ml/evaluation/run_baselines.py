"""Run baseline evaluations and write results to results/*.json.

Usage: uv run python -m ml.evaluation.run_baselines
"""

from __future__ import annotations

from pathlib import Path
from typing import Any

from ml.core.config import ForgeConfig
from ml.core.run_metadata import RunTimer, create_run_metadata
from ml.datasets.generator import compute_dataset_hash, generate_dataset
from ml.datasets.models import ExampleCategory, TrainingExample
from ml.datasets.splitter import split_by_template
from ml.evaluation.baselines import first_tool_predict, random_predict, rule_based_predict
from ml.evaluation.metrics import EvalResult, MetricSummary, compute_metrics, evaluate_example


def _run_baseline(
    name: str,
    predict_fn: Any,
    eval_examples: list[TrainingExample],
) -> list[EvalResult]:
    """Run a baseline on all eval examples."""
    results = []
    for ex in eval_examples:
        predicted_calls, response_type = predict_fn(ex)
        result = evaluate_example(ex, predicted_calls, response_type)
        results.append(result)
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


def main() -> None:
    config = ForgeConfig()
    dataset = generate_dataset(seed=config.seed.global_seed)
    _train, eval_set = split_by_template(dataset)
    dataset_hash = compute_dataset_hash(dataset)

    print(f"Eval set: {len(eval_set)} examples")
    print(f"Dataset hash: {dataset_hash}")

    baselines = {
        "rule_based": rule_based_predict,
        "random": random_predict,
        "first_tool": first_tool_predict,
    }

    output_dir = Path("results")

    for baseline_name, predict_fn in baselines.items():
        run_id = f"baseline_{baseline_name}"
        meta = create_run_metadata(run_id, config, dataset_hash=dataset_hash)

        with RunTimer(meta, output_dir=output_dir):
            print(f"\nRunning {baseline_name} baseline...")
            results = _run_baseline(baseline_name, predict_fn, eval_set)

            # Aggregate metrics
            aggregate = compute_metrics(results)
            meta.metrics["aggregate"] = _metrics_to_dict(aggregate)

            # Per-category metrics
            per_category = {}
            for cat in ExampleCategory:
                cat_metrics = compute_metrics(results, category=cat.value)
                if cat_metrics:
                    per_category[cat.value] = _metrics_to_dict(cat_metrics)
            meta.metrics["per_category"] = per_category

            # Summary line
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

    print("\nDone. All baseline results in results/")


if __name__ == "__main__":
    main()
