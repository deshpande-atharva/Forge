"""Run baseline evaluations on deduped eval splits.

Usage:
  uv run python -m ml.evaluation.run_baselines          # fast baselines only
  uv run python -m ml.evaluation.run_baselines --model   # include zero-shot model

Runs each baseline on:
  - test: the deduped held-out eval split (all categories, all domains)
  - v2_test: the separate v2 incident eval set
"""

from __future__ import annotations

import hashlib
import json
import sys
from pathlib import Path
from typing import Any

from ml.core.config import ForgeConfig
from ml.core.run_metadata import RunTimer, create_run_metadata
from ml.datasets.augmentor import generate_augmented_dataset
from ml.datasets.dedup import dedup_examples
from ml.datasets.generator import compute_dataset_hash, generate_dataset
from ml.datasets.models import ExampleCategory, TrainingExample
from ml.evaluation.baselines import first_tool_predict, random_predict, rule_based_predict
from ml.evaluation.metrics import EvalResult, MetricSummary, compute_metrics, evaluate_example


def _compute_split_hash(examples: list[TrainingExample]) -> str:
    """Deterministic hash of an eval split for traceability."""
    raw = json.dumps([e.id for e in examples], sort_keys=True)
    return hashlib.sha256(raw.encode()).hexdigest()[:16]


def _run_baseline(
    predict_fn: Any,
    eval_examples: list[TrainingExample],
    log_interval: int = 100,
) -> list[EvalResult]:
    """Run a baseline on all eval examples.

    predict_fn returns either (calls, resp_type) for fast baselines
    or (calls, resp_type, raw_output) for model baselines.
    """
    results = []
    for i, ex in enumerate(eval_examples):
        output = predict_fn(ex)
        if len(output) == 3:
            predicted_calls, response_type, raw_output = output
        else:
            predicted_calls, response_type = output
            raw_output = ""
        result = evaluate_example(ex, predicted_calls, response_type, raw_model_output=raw_output)
        results.append(result)
        if log_interval and (i + 1) % log_interval == 0:
            print(f"    {i + 1}/{len(eval_examples)}...")
    return results


def _metrics_to_dict(metrics: list[MetricSummary]) -> dict[str, Any]:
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
    split_name: str,
    split_examples: list[TrainingExample],
    config: ForgeConfig,
    dataset_hash: str,
    output_dir: Path,
) -> None:
    """Run one baseline on one split and save results."""
    split_hash = _compute_split_hash(split_examples)
    run_id = f"baseline_{baseline_name}_{split_name}"
    meta = create_run_metadata(run_id, config, dataset_hash=dataset_hash)

    with RunTimer(meta, output_dir=output_dir):
        print(f"\n  {baseline_name} on {split_name} ({len(split_examples)} examples)...")
        results = _run_baseline(predict_fn, split_examples)

        aggregate = compute_metrics(results)
        meta.metrics["aggregate"] = _metrics_to_dict(aggregate)

        per_category: dict[str, Any] = {}
        for cat in ExampleCategory:
            cat_metrics = compute_metrics(results, category=cat.value)
            if cat_metrics:
                per_category[cat.value] = _metrics_to_dict(cat_metrics)
        meta.metrics["per_category"] = per_category
        meta.metrics["split_name"] = split_name
        meta.metrics["split_count"] = len(split_examples)
        meta.metrics["split_hash"] = split_hash

        # Raw per-example records for offline rescoring
        from dataclasses import asdict

        meta.extra["raw_records"] = [asdict(r) for r in results]

        task_success = next((m for m in aggregate if m.name == "task_success"), None)
        tool_acc = next((m for m in aggregate if m.name == "tool_selection_accuracy"), None)
        schema = next((m for m in aggregate if m.name == "schema_validity"), None)
        if task_success:
            print(
                f"    task_success: {task_success.value:.2%} "
                f"[{task_success.ci_lower:.2%}, {task_success.ci_upper:.2%}]"
            )
        if tool_acc:
            print(
                f"    tool_selection: {tool_acc.value:.2%} "
                f"[{tool_acc.ci_lower:.2%}, {tool_acc.ci_upper:.2%}]"
            )
        if schema:
            print(f"    schema_validity: {schema.value:.2%}")

    print(f"    -> {output_dir}/{run_id}.json")


def main() -> None:
    config = ForgeConfig()
    include_model = "--model" in sys.argv

    # Generate and dedup to get the real eval splits
    print("Generating augmented dataset...")
    _train, raw_eval, v2_eval = generate_augmented_dataset(seed=config.seed.global_seed)
    test_set, _removed = dedup_examples(raw_eval)
    print(f"Splits: test={len(test_set)} (deduped from {len(raw_eval)}), v2_test={len(v2_eval)}")

    seed_dataset = generate_dataset(seed=config.seed.global_seed)
    dataset_hash = compute_dataset_hash(seed_dataset)
    output_dir = Path("results")

    # Fast baselines
    fast_baselines: dict[str, Any] = {
        "rule_based": rule_based_predict,
        "random": random_predict,
        "first_tool": first_tool_predict,
    }

    for name, fn in fast_baselines.items():
        for split_name, split_data in [("test", test_set), ("v2_test", v2_eval)]:
            _run_and_save(name, fn, split_name, split_data, config, dataset_hash, output_dir)

    if include_model:
        print("\n--- Model-based baselines ---")
        from ml.evaluation.model_baselines import zero_shot_predict

        for split_name, split_data in [("test", test_set), ("v2_test", v2_eval)]:
            _run_and_save(
                "zero_shot",
                zero_shot_predict,
                split_name,
                split_data,
                config,
                dataset_hash,
                output_dir,
            )

    print("\nDone.")


if __name__ == "__main__":
    main()
