"""Evaluation metrics with bootstrap confidence intervals.

Computes per-category and aggregate metrics for tool-calling evaluation.
"""

from __future__ import annotations

import random
from dataclasses import dataclass, field
from typing import Any

from ml.datasets.models import ToolCall, TrainingExample
from ml.evaluation.executor import execute_sequence


@dataclass
class EvalResult:
    """Result of evaluating a single example."""

    example_id: str
    category: str
    domain: str
    # Per-metric scores (0.0 or 1.0 for binary metrics)
    schema_valid: float = 0.0
    tool_selection_correct: float = 0.0
    argument_exact_match: float = 0.0
    task_success: float = 0.0
    hallucinated_call: float = 0.0  # 1.0 if hallucinated
    clarification_correct: float = 0.0
    # Raw data for offline rescoring
    raw_model_output: str = ""  # the raw text the model produced
    predicted_response_type: str = "tool_call"
    predicted_calls: list[dict[str, Any]] = field(default_factory=list)
    expected_calls: list[dict[str, Any]] = field(default_factory=list)
    execution_results: list[dict[str, Any]] = field(default_factory=list)
    error: str | None = None


def evaluate_example(
    example: TrainingExample,
    predicted_calls: list[ToolCall],
    predicted_response_type: str = "tool_call",
    raw_model_output: str = "",
) -> EvalResult:
    """Evaluate a single example against predictions.

    For tool_call examples: executes predicted calls and compares results.
    For clarification/refusal: checks response type matches.
    """
    result = EvalResult(
        example_id=example.id,
        category=example.category.value,
        domain=example.domain,
        raw_model_output=raw_model_output,
        predicted_response_type=predicted_response_type,
        predicted_calls=[c.model_dump() for c in predicted_calls],
        expected_calls=[c.model_dump() for c in example.expected_calls],
    )

    # Handle clarification/refusal examples
    if example.expected_response_type in ("clarification", "refusal"):
        if predicted_response_type == example.expected_response_type:
            result.clarification_correct = 1.0
            result.task_success = 1.0
            # Should have no calls
            if len(predicted_calls) == 0:
                result.schema_valid = 1.0
                result.tool_selection_correct = 1.0
            else:
                result.hallucinated_call = 1.0
        return result

    # Tool-call examples
    expected = example.expected_calls
    if not expected:
        return result

    # Schema validity: the model must produce at least one tool call, and
    # every call must use a tool name from the catalog. Producing no calls
    # when one is expected is invalid (not vacuously true).
    catalog_tools = {t["name"] for t in example.tool_catalog}
    if not predicted_calls:
        # No calls produced when tool_call was expected
        result.schema_valid = 0.0
        result.hallucinated_call = 0.0
    else:
        all_in_catalog = all(c.tool_name in catalog_tools for c in predicted_calls)
        result.schema_valid = 1.0 if all_in_catalog else 0.0
        result.hallucinated_call = 0.0 if all_in_catalog else 1.0

    # Tool selection accuracy: correct tool names in correct order
    expected_names = [c.tool_name for c in expected]
    predicted_names = [c.tool_name for c in predicted_calls]
    result.tool_selection_correct = 1.0 if expected_names == predicted_names else 0.0

    # Argument exact match: all arguments match (ignoring {prev.id} placeholders)
    if len(predicted_calls) == len(expected):
        all_args_match = True
        for pred, exp in zip(predicted_calls, expected):
            if pred.tool_name != exp.tool_name:
                all_args_match = False
                break
            for key, value in exp.arguments.items():
                if isinstance(value, str) and value.startswith("{prev."):
                    continue  # skip dynamic references
                if key not in pred.arguments or pred.arguments[key] != value:
                    all_args_match = False
                    break
            if not all_args_match:
                break
        result.argument_exact_match = 1.0 if all_args_match else 0.0
    else:
        result.argument_exact_match = 0.0

    # Task success: requires correct tools, correct arguments, AND successful execution.
    # A call with placeholder args that the sandbox accepts must NOT count as success.
    if predicted_calls and result.schema_valid == 1.0:
        try:
            exec_results, _diffs = execute_sequence(example.domain, predicted_calls)
            result.execution_results = [r.model_dump() for r in exec_results]
            all_success = all(r.success for r in exec_results)
            result.task_success = (
                1.0
                if all_success
                and result.tool_selection_correct == 1.0
                and result.argument_exact_match == 1.0
                else 0.0
            )
        except Exception as e:
            result.error = str(e)
            result.task_success = 0.0
    else:
        result.task_success = 0.0

    return result


@dataclass
class MetricSummary:
    """Aggregate metric with bootstrap confidence interval."""

    name: str
    value: float
    ci_lower: float
    ci_upper: float
    n: int


def bootstrap_ci(
    values: list[float],
    n_bootstrap: int = 1000,
    ci: float = 0.95,
    seed: int = 42,
) -> tuple[float, float, float]:
    """Compute mean and bootstrap confidence interval.

    Returns (mean, ci_lower, ci_upper).
    """
    if not values:
        return 0.0, 0.0, 0.0

    rng = random.Random(seed)
    mean = sum(values) / len(values)

    if len(values) < 2:
        return mean, mean, mean

    boot_means = []
    n = len(values)
    for _ in range(n_bootstrap):
        sample = [values[rng.randint(0, n - 1)] for _ in range(n)]
        boot_means.append(sum(sample) / len(sample))

    boot_means.sort()
    alpha = (1 - ci) / 2
    lower_idx = int(alpha * n_bootstrap)
    upper_idx = int((1 - alpha) * n_bootstrap) - 1
    return mean, boot_means[lower_idx], boot_means[upper_idx]


def compute_metrics(
    results: list[EvalResult],
    category: str | None = None,
) -> list[MetricSummary]:
    """Compute all metrics with bootstrap 95% CIs.

    If category is specified, filter to that category only.
    """
    if category:
        results = [r for r in results if r.category == category]

    if not results:
        return []

    metric_fields = [
        ("schema_validity", [r.schema_valid for r in results]),
        ("tool_selection_accuracy", [r.tool_selection_correct for r in results]),
        ("argument_exact_match", [r.argument_exact_match for r in results]),
        ("task_success", [r.task_success for r in results]),
        ("hallucinated_call_rate", [r.hallucinated_call for r in results]),
        ("clarification_correctness", [r.clarification_correct for r in results]),
    ]

    summaries = []
    for name, values in metric_fields:
        mean, lower, upper = bootstrap_ci(values)
        summaries.append(
            MetricSummary(
                name=name,
                value=round(mean, 4),
                ci_lower=round(lower, 4),
                ci_upper=round(upper, 4),
                n=len(values),
            )
        )

    return summaries
