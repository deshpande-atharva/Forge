"""Great Expectations-style validation for training datasets.

Validates structural and semantic properties of the dataset to catch
data quality issues before training.
"""

from __future__ import annotations

from collections import Counter
from dataclasses import dataclass, field
from typing import Any

from ml.datasets.models import TrainingExample


@dataclass
class ValidationResult:
    """Result of a single validation check."""

    name: str
    passed: bool
    details: str = ""
    value: Any = None
    threshold: Any = None


@dataclass
class DatasetValidationReport:
    """Full validation report for a dataset."""

    results: list[ValidationResult] = field(default_factory=list)
    passed: bool = True

    def add(self, result: ValidationResult) -> None:
        self.results.append(result)
        if not result.passed:
            self.passed = False

    def summary(self) -> str:
        lines = [f"Dataset Validation: {'PASSED' if self.passed else 'FAILED'}"]
        for r in self.results:
            status = "PASS" if r.passed else "FAIL"
            lines.append(f"  [{status}] {r.name}: {r.details}")
        return "\n".join(lines)


def validate_dataset(
    examples: list[TrainingExample],
    min_size: int = 100,
    min_categories: int = 10,
    max_category_ratio: float = 0.6,
    min_domains: int = 2,
) -> DatasetValidationReport:
    """Run all validation checks on a dataset."""
    report = DatasetValidationReport()

    # 1. Minimum size
    report.add(
        ValidationResult(
            name="min_size",
            passed=len(examples) >= min_size,
            details=f"{len(examples)} examples (min: {min_size})",
            value=len(examples),
            threshold=min_size,
        )
    )

    # 2. All categories present
    cats = {ex.category for ex in examples}
    report.add(
        ValidationResult(
            name="all_categories",
            passed=len(cats) >= min_categories,
            details=f"{len(cats)} categories (min: {min_categories})",
            value=len(cats),
            threshold=min_categories,
        )
    )

    # 3. No single category dominates
    cat_counts = Counter(ex.category.value for ex in examples)
    max_cat_pct = max(cat_counts.values()) / len(examples) if examples else 0
    report.add(
        ValidationResult(
            name="category_balance",
            passed=max_cat_pct <= max_category_ratio,
            details=f"Largest category: {max_cat_pct:.1%} (max: {max_category_ratio:.0%})",
            value=round(max_cat_pct, 3),
            threshold=max_category_ratio,
        )
    )

    # 4. Multiple domains
    domains = {ex.domain for ex in examples}
    report.add(
        ValidationResult(
            name="domain_diversity",
            passed=len(domains) >= min_domains,
            details=f"{len(domains)} domains: {sorted(domains)}",
            value=len(domains),
            threshold=min_domains,
        )
    )

    # 5. Unique IDs
    ids = [ex.id for ex in examples]
    n_unique = len(set(ids))
    report.add(
        ValidationResult(
            name="unique_ids",
            passed=n_unique == len(ids),
            details=f"{n_unique} unique / {len(ids)} total",
            value=n_unique,
            threshold=len(ids),
        )
    )

    # 6. All tool_call examples have expected_calls
    bad_calls = [
        ex.id
        for ex in examples
        if ex.expected_response_type == "tool_call" and len(ex.expected_calls) == 0
    ]
    report.add(
        ValidationResult(
            name="tool_call_has_calls",
            passed=len(bad_calls) == 0,
            details=f"{len(bad_calls)} tool_call examples missing calls",
            value=len(bad_calls),
            threshold=0,
        )
    )

    # 7. All refusal/clarification examples have no expected_calls
    bad_refusals = [
        ex.id
        for ex in examples
        if ex.expected_response_type in ("refusal", "clarification") and len(ex.expected_calls) > 0
    ]
    report.add(
        ValidationResult(
            name="refusal_no_calls",
            passed=len(bad_refusals) == 0,
            details=f"{len(bad_refusals)} refusal/clarification examples with calls",
            value=len(bad_refusals),
            threshold=0,
        )
    )

    # 8. All examples have non-empty tool catalogs
    empty_catalogs = [ex.id for ex in examples if len(ex.tool_catalog) == 0]
    report.add(
        ValidationResult(
            name="non_empty_catalogs",
            passed=len(empty_catalogs) == 0,
            details=f"{len(empty_catalogs)} examples with empty catalogs",
            value=len(empty_catalogs),
            threshold=0,
        )
    )

    # 9. All examples have non-empty user_request
    empty_requests = [ex.id for ex in examples if not ex.user_request.strip()]
    report.add(
        ValidationResult(
            name="non_empty_requests",
            passed=len(empty_requests) == 0,
            details=f"{len(empty_requests)} examples with empty requests",
            value=len(empty_requests),
            threshold=0,
        )
    )

    # 10. Tool names in expected_calls exist in the catalog
    bad_tools = []
    for ex in examples:
        catalog_names = {t["name"] for t in ex.tool_catalog}
        for call in ex.expected_calls:
            if call.tool_name not in catalog_names:
                bad_tools.append(f"{ex.id}:{call.tool_name}")
    report.add(
        ValidationResult(
            name="valid_tool_names",
            passed=len(bad_tools) == 0,
            details=f"{len(bad_tools)} calls referencing tools not in catalog",
            value=len(bad_tools),
            threshold=0,
        )
    )

    return report
