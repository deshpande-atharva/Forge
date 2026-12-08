"""Tests for contract-change recovery data generation."""

from __future__ import annotations

from ml.datasets.models import ExampleCategory
from ml.training.recovery import (
    build_recovery_datasets,
    build_v2_eval_set,
    generate_v2_targeted_data,
    get_v1_v2_diff,
)


class TestRecovery:
    def test_v1_v2_diff_has_breaking_changes(self) -> None:
        diff = get_v1_v2_diff()
        assert diff.breaking_count > 0

    def test_generate_v2_targeted_data(self) -> None:
        diff = get_v1_v2_diff()
        data = generate_v2_targeted_data(diff)
        assert len(data) > 0
        # Should have both schema_evolution and hard_negative categories
        categories = {ex.category for ex in data}
        assert ExampleCategory.SCHEMA_EVOLUTION in categories
        assert ExampleCategory.HARD_NEGATIVE in categories

    def test_v2_targeted_uses_v2_tools(self) -> None:
        diff = get_v1_v2_diff()
        data = generate_v2_targeted_data(diff)
        for ex in data:
            assert ex.domain == "incident_v2"
            # All expected calls should use v2 tool names
            for call in ex.expected_calls:
                assert "ticket" not in call.tool_name, (
                    f"v2 data should not use v1 tool name: {call.tool_name}"
                )

    def test_hard_negatives_use_v1_language(self) -> None:
        """Hard negatives should have v1-style language but v2 tool calls."""
        diff = get_v1_v2_diff()
        data = generate_v2_targeted_data(diff)
        hard_negs = [ex for ex in data if ex.category == ExampleCategory.HARD_NEGATIVE]
        assert len(hard_negs) > 0
        # At least one should mention v1 concepts like "ticket" or "comment"
        v1_mentions = [
            ex
            for ex in hard_negs
            if "ticket" in ex.user_request.lower() or "comment" in ex.user_request.lower()
        ]
        assert len(v1_mentions) > 0

    def test_build_recovery_datasets(self) -> None:
        datasets = build_recovery_datasets()
        assert "v2_only" in datasets
        assert "v2_replay" in datasets
        assert "full_retrain" in datasets
        assert len(datasets["v2_only"]) > 0
        assert len(datasets["v2_replay"]) > len(datasets["v2_only"])
        assert len(datasets["full_retrain"]) > len(datasets["v2_replay"])

    def test_v2_eval_set(self) -> None:
        eval_set = build_v2_eval_set()
        assert len(eval_set) >= 5
        for ex in eval_set:
            assert ex.domain == "incident_v2"
            assert len(ex.expected_calls) > 0

    def test_unique_ids(self) -> None:
        diff = get_v1_v2_diff()
        data = generate_v2_targeted_data(diff)
        ids = [ex.id for ex in data]
        assert len(ids) == len(set(ids))
