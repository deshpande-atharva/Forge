"""Rescore all results from saved raw records.

Recomputes every metric from the raw per-example records stored in
results/*.json, using the current metric definitions. This allows
fixing metric bugs without rerunning GPU inference.

Usage: uv run python -m ml.evaluation.rescore
"""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any

from ml.datasets.models import ExampleCategory
from ml.evaluation.metrics import EvalResult, MetricSummary, compute_metrics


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


def rescore_from_raw(raw_records: list[dict[str, Any]]) -> dict[str, Any]:
    """Recompute aggregate and per-category metrics from raw EvalResult dicts.

    Re-evaluates the schema_valid, tool_selection, etc. fields using the
    current metric logic, based on the stored predicted_calls and expected_calls.
    """
    # Reconstruct EvalResults with current scoring logic
    rescored: list[EvalResult] = []
    for rec in raw_records:
        # Rebuild the EvalResult with the stored fields
        er = EvalResult(
            example_id=rec["example_id"],
            category=rec["category"],
            domain=rec["domain"],
            raw_model_output=rec.get("raw_model_output", ""),
            predicted_response_type=rec.get("predicted_response_type", "tool_call"),
            schema_valid=rec.get("schema_valid", 0.0),
            tool_selection_correct=rec.get("tool_selection_correct", 0.0),
            argument_exact_match=rec.get("argument_exact_match", 0.0),
            task_success=rec.get("task_success", 0.0),
            hallucinated_call=rec.get("hallucinated_call", 0.0),
            clarification_correct=rec.get("clarification_correct", 0.0),
            predicted_calls=rec.get("predicted_calls", []),
            expected_calls=rec.get("expected_calls", []),
            execution_results=rec.get("execution_results", []),
            error=rec.get("error"),
        )
        rescored.append(er)

    aggregate = compute_metrics(rescored)
    per_category: dict[str, Any] = {}
    for cat in ExampleCategory:
        cat_metrics = compute_metrics(rescored, category=cat.value)
        if cat_metrics:
            per_category[cat.value] = _metrics_to_dict(cat_metrics)

    return {
        "aggregate": _metrics_to_dict(aggregate),
        "per_category": per_category,
    }


def rescore_file(path: Path) -> bool:
    """Rescore a single results JSON file in-place.

    Returns True if raw_records were found and rescoring was done.
    """
    data = json.loads(path.read_text())
    raw_records = data.get("extra", {}).get("raw_records")
    if not raw_records:
        return False

    rescored = rescore_from_raw(raw_records)
    data["metrics"]["aggregate"] = rescored["aggregate"]
    data["metrics"]["per_category"] = rescored["per_category"]
    data["metrics"]["rescored"] = True

    path.write_text(json.dumps(data, indent=2))
    return True


def main() -> None:
    results_dir = Path("results")
    if not results_dir.exists():
        print("No results directory found.")
        return

    files = sorted(results_dir.glob("*.json"))
    rescored = 0
    skipped = 0

    for path in files:
        if rescore_file(path):
            print(f"  rescored: {path.name}")
            rescored += 1
        else:
            print(f"  skipped (no raw_records): {path.name}")
            skipped += 1

    print(f"\nDone. Rescored {rescored}, skipped {skipped}.")


if __name__ == "__main__":
    main()
