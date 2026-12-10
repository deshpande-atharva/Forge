"""Tests for the shared inference engine.

Verifies batched and unbatched generation produce identical outputs on CPU.
Uses SmolLM2-135M since it's the smallest model available.
"""

from __future__ import annotations

import pytest

from ml.datasets.augmentor import generate_augmented_dataset
from ml.datasets.dedup import dedup_examples
from ml.evaluation.inference import InferenceEngine
from ml.evaluation.model_baselines import (
    _build_messages,
    init_engine,
    parse_tool_calls,
    zero_shot_predict,
    zero_shot_predict_batch,
)


@pytest.fixture(scope="module")
def engine() -> InferenceEngine:
    """Load SmolLM2-135M once for all tests in this module."""
    return init_engine("HuggingFaceTB/SmolLM2-135M-Instruct", device="cpu")


@pytest.fixture(scope="module")
def examples() -> list:
    """Get 5 eval examples."""
    _, raw_eval, _ = generate_augmented_dataset(seed=42)
    test_set, _ = dedup_examples(raw_eval)
    return test_set[:5]


@pytest.mark.slow
class TestBatchedInference:
    def test_engine_on_cpu(self, engine: InferenceEngine) -> None:
        """Engine loads on CPU with correct device."""
        assert engine.device == "cpu"
        param_device = str(next(engine.model.parameters()).device)
        assert "cpu" in param_device

    def test_single_generation(self, engine: InferenceEngine, examples: list) -> None:
        """Single generation produces non-empty output."""
        ex = examples[0]
        messages = _build_messages(ex)
        response = engine.generate_single(messages)
        assert isinstance(response, str)
        assert len(response) > 0

    def test_batched_equals_unbatched(self, engine: InferenceEngine, examples: list) -> None:
        """Batched and unbatched paths produce identical outputs."""
        # Single predictions
        singles = []
        for ex in examples:
            calls, resp_type, raw = zero_shot_predict(ex)
            singles.append(raw)

        # Batched prediction
        batch_results = zero_shot_predict_batch(examples, batch_size=len(examples))
        batched = [raw for _, _, raw in batch_results]

        # Compare outputs
        for i, (s, b) in enumerate(zip(singles, batched)):
            assert s == b, (
                f"Example {i} mismatch:\n  single: {s[:100]!r}\n  batch:  {b[:100]!r}"
            )

    def test_prompt_token_stats(self, engine: InferenceEngine, examples: list) -> None:
        messages_list = [_build_messages(ex) for ex in examples]
        stats = engine.prompt_token_stats(messages_list)
        assert stats["count"] == len(examples)
        assert stats["median"] > 0
        assert stats["max"] >= stats["median"]


class TestParsing:
    """Parsing tests that don't need a model."""

    def test_parse_empty(self) -> None:
        assert parse_tool_calls("") == ([], "tool_call")

    def test_parse_valid_json(self) -> None:
        calls, resp = parse_tool_calls('{"tool": "get_ticket", "arguments": {"ticket_id": "TKT-1"}}')
        assert len(calls) == 1
        assert calls[0].tool_name == "get_ticket"
        assert resp == "tool_call"

    def test_parse_array(self) -> None:
        text = '[{"tool": "a", "arguments": {}}, {"tool": "b", "arguments": {}}]'
        calls, resp = parse_tool_calls(text)
        assert len(calls) == 2
        assert resp == "tool_call"

    def test_parse_refusal(self) -> None:
        calls, resp = parse_tool_calls("I cannot do that")
        assert calls == []
        assert resp == "refusal"

    def test_parse_clarification(self) -> None:
        calls, resp = parse_tool_calls("Could you provide more details?")
        assert calls == []
        assert resp == "clarification"

    def test_parse_prose_no_json(self) -> None:
        calls, resp = parse_tool_calls("Here is some code to solve your problem")
        assert calls == []
        assert resp == "tool_call"

    def test_parse_malformed_json(self) -> None:
        calls, resp = parse_tool_calls('{"tool": broken}')
        assert calls == []
