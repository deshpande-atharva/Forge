"""Tests for the parametric dataset augmentation engine."""

from __future__ import annotations

from ml.datasets.augmentor import generate_augmented_dataset
from ml.datasets.models import ExampleCategory


class TestAugmentedDataset:
    def setup_method(self) -> None:
        self.train, self.eval_set, self.v2_eval = generate_augmented_dataset(seed=42)

    def test_train_size(self) -> None:
        assert len(self.train) >= 3000

    def test_eval_size(self) -> None:
        assert len(self.eval_set) >= 400

    def test_v2_eval_size(self) -> None:
        assert len(self.v2_eval) >= 150

    def test_all_categories_in_train(self) -> None:
        cats = {ex.category for ex in self.train}
        for cat in ExampleCategory:
            assert cat in cats, f"Missing {cat} in train"

    def test_all_categories_in_eval(self) -> None:
        cats = {ex.category for ex in self.eval_set}
        for cat in ExampleCategory:
            assert cat in cats, f"Missing {cat} in eval"

    def test_no_template_overlap(self) -> None:
        train_tids = {ex.template_id for ex in self.train}
        eval_tids = {ex.template_id for ex in self.eval_set}
        assert len(train_tids & eval_tids) == 0

    def test_no_id_overlap(self) -> None:
        train_ids = {ex.id for ex in self.train}
        eval_ids = {ex.id for ex in self.eval_set}
        v2_ids = {ex.id for ex in self.v2_eval}
        assert len(train_ids & eval_ids) == 0
        assert len(train_ids & v2_ids) == 0

    def test_unique_ids(self) -> None:
        all_ids = [ex.id for ex in self.train + self.eval_set + self.v2_eval]
        assert len(all_ids) == len(set(all_ids))

    def test_deterministic(self) -> None:
        t2, e2, v2 = generate_augmented_dataset(seed=42)
        assert len(t2) == len(self.train)
        assert [ex.id for ex in t2] == [ex.id for ex in self.train]

    def test_all_domains_in_train(self) -> None:
        domains = {ex.domain for ex in self.train}
        assert "incident_v1" in domains
        assert "incident_v2" in domains
        assert "commerce" in domains

    def test_v2_eval_all_incident_v2(self) -> None:
        for ex in self.v2_eval:
            assert ex.domain == "incident_v2"

    def test_tool_call_examples_have_calls(self) -> None:
        for ex in self.train + self.eval_set:
            if ex.expected_response_type == "tool_call":
                assert len(ex.expected_calls) > 0, f"{ex.id} has no calls"

    def test_refusal_examples_no_calls(self) -> None:
        for ex in self.train + self.eval_set:
            if ex.expected_response_type == "refusal":
                assert len(ex.expected_calls) == 0, f"{ex.id} refusal has calls"
