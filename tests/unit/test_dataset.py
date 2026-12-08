"""Tests for dataset generation, splitting, and validation."""

from __future__ import annotations

from collections import Counter

from ml.datasets.generator import compute_dataset_hash, generate_dataset
from ml.datasets.models import ExampleCategory
from ml.datasets.splitter import split_by_template


class TestDatasetGeneration:
    def setup_method(self) -> None:
        self.examples = generate_dataset(seed=42)

    def test_generates_examples(self) -> None:
        assert len(self.examples) > 0

    def test_all_categories_covered(self) -> None:
        categories = {ex.category for ex in self.examples}
        for cat in ExampleCategory:
            assert cat in categories, f"Missing category: {cat}"

    def test_unique_ids(self) -> None:
        ids = [ex.id for ex in self.examples]
        assert len(ids) == len(set(ids)), "Duplicate IDs found"

    def test_all_have_catalogs(self) -> None:
        for ex in self.examples:
            assert len(ex.tool_catalog) > 0, f"Example {ex.id} has empty catalog"

    def test_tool_call_examples_have_calls(self) -> None:
        for ex in self.examples:
            if ex.expected_response_type == "tool_call":
                assert len(ex.expected_calls) > 0, f"Example {ex.id} has no expected calls"

    def test_refusal_examples_have_no_calls(self) -> None:
        for ex in self.examples:
            if ex.expected_response_type == "refusal":
                assert len(ex.expected_calls) == 0, f"Refusal {ex.id} should have no calls"

    def test_clarification_examples_have_no_calls(self) -> None:
        for ex in self.examples:
            if ex.expected_response_type == "clarification":
                assert len(ex.expected_calls) == 0, f"Clarification {ex.id} should have no calls"
                assert ex.expected_clarification, f"Clarification {ex.id} needs clarification text"

    def test_deterministic(self) -> None:
        """Same seed produces same dataset."""
        a = generate_dataset(seed=42)
        b = generate_dataset(seed=42)
        assert len(a) == len(b)
        for ea, eb in zip(a, b):
            assert ea.id == eb.id

    def test_hash_deterministic(self) -> None:
        a = compute_dataset_hash(generate_dataset(seed=42))
        b = compute_dataset_hash(generate_dataset(seed=42))
        assert a == b

    def test_category_counts(self) -> None:
        counts = Counter(ex.category for ex in self.examples)
        # Every category should have at least 2 examples
        for cat in ExampleCategory:
            assert counts[cat] >= 2, f"Category {cat} has only {counts[cat]} examples"


class TestDatasetSplitting:
    def setup_method(self) -> None:
        self.examples = generate_dataset(seed=42)

    def test_no_template_overlap(self) -> None:
        """No template_id appears in both train and eval."""
        train, eval_set = split_by_template(self.examples)
        train_templates = {ex.template_id for ex in train}
        eval_templates = {ex.template_id for ex in eval_set}
        overlap = train_templates & eval_templates
        assert len(overlap) == 0, f"Template overlap: {overlap}"

    def test_all_examples_accounted(self) -> None:
        train, eval_set = split_by_template(self.examples)
        assert len(train) + len(eval_set) == len(self.examples)

    def test_eval_has_examples(self) -> None:
        _, eval_set = split_by_template(self.examples)
        assert len(eval_set) > 0

    def test_every_category_in_eval(self) -> None:
        """Each category has at least one example in eval."""
        _, eval_set = split_by_template(self.examples)
        eval_cats = {ex.category for ex in eval_set}
        for cat in ExampleCategory:
            assert cat in eval_cats, f"Category {cat} missing from eval set"

    def test_no_id_overlap(self) -> None:
        train, eval_set = split_by_template(self.examples)
        train_ids = {ex.id for ex in train}
        eval_ids = {ex.id for ex in eval_set}
        assert len(train_ids & eval_ids) == 0
