"""Tests that eval prompts are never truncated and outputs are diverse."""

from __future__ import annotations

from transformers import AutoTokenizer

from ml.datasets.augmentor import generate_augmented_dataset
from ml.datasets.dedup import dedup_examples
from ml.evaluation.inference import MAX_INPUT_TOKENS, check_output_diversity
from ml.evaluation.model_baselines import _build_messages


class TestPromptFits:
    """Every eval prompt must fit within MAX_INPUT_TOKENS for Qwen2.5-0.5B."""

    def setup_method(self) -> None:
        self.tok = AutoTokenizer.from_pretrained(
            "Qwen/Qwen2.5-0.5B-Instruct", trust_remote_code=False
        )
        _, raw_eval, self.v2_eval = generate_augmented_dataset(seed=42)
        self.test_set, _ = dedup_examples(raw_eval)

    def _prompt_length(self, messages: list[dict[str, str]]) -> int:
        prompt = self.tok.apply_chat_template(messages, tokenize=False, add_generation_prompt=True)
        return len(self.tok(prompt, truncation=False)["input_ids"])

    def test_test_split_no_truncation(self) -> None:
        """No test-split prompt exceeds MAX_INPUT_TOKENS."""
        for ex in self.test_set:
            msgs = _build_messages(ex)
            length = self._prompt_length(msgs)
            assert length <= MAX_INPUT_TOKENS, (
                f"Prompt for {ex.id} is {length} tokens, exceeds {MAX_INPUT_TOKENS}. "
                f"domain={ex.domain}, catalog_size={len(ex.tool_catalog)}"
            )

    def test_v2_test_split_no_truncation(self) -> None:
        """No v2_test-split prompt exceeds MAX_INPUT_TOKENS."""
        for ex in self.v2_eval:
            msgs = _build_messages(ex)
            length = self._prompt_length(msgs)
            assert length <= MAX_INPUT_TOKENS, (
                f"Prompt for {ex.id} is {length} tokens, exceeds {MAX_INPUT_TOKENS}. "
                f"domain={ex.domain}, catalog_size={len(ex.tool_catalog)}"
            )


class TestOutputDiversity:
    def test_diverse_outputs_pass(self) -> None:
        """Normal diverse outputs should pass and return stats."""
        outputs = [f"output_{i}" for i in range(100)]
        stats = check_output_diversity(outputs)
        assert stats["duplicate_fraction"] < 0.05

    def test_truncation_pattern_fails(self) -> None:
        """All identical outputs (truncation) must raise."""
        import pytest

        outputs = ["truncated catalog text..."] * 160
        with pytest.raises(RuntimeError, match="identical"):
            check_output_diversity(outputs)

    def test_high_duplicate_fraction_fails(self) -> None:
        """>30% identical non-refusal outputs must raise."""
        import pytest

        # 35 identical + 65 unique = 35% duplicate
        outputs = ["same tool call"] * 35 + [f"output_{i}" for i in range(65)]
        with pytest.raises(RuntimeError, match="diversity"):
            check_output_diversity(outputs)

    def test_2_of_20_duplicates_passes(self) -> None:
        """2/20 identical outputs should NOT trigger (n < 50 skips check)."""
        outputs = ['{"tool": "create_ticket", "arguments": {}}'] * 2 + [
            f"output_{i}" for i in range(18)
        ]
        stats = check_output_diversity(outputs)
        # n < 50, so check is skipped entirely
        assert stats["total"] == 20

    def test_small_batch_skipped(self) -> None:
        """Batches under 50 examples skip the check entirely."""
        outputs = ["same"] * 30
        stats = check_output_diversity(outputs)
        assert stats["total"] == 30

    def test_repeated_refusals_pass(self) -> None:
        """Refusal responses that repeat should NOT trigger the check."""
        refusal = "I cannot fulfill this request."
        # 40 refusals + 60 unique = refusals are excluded from duplicate check
        outputs = [refusal] * 40 + [f"output_{i}" for i in range(60)]
        stats = check_output_diversity(outputs)
        # Should pass because refusals are filtered out
        assert stats["non_refusal_count"] == 60

    def test_moderate_duplicates_pass(self) -> None:
        """20% duplicate rate on 100 examples should pass (under 30%)."""
        outputs = ["common output"] * 20 + [f"output_{i}" for i in range(80)]
        stats = check_output_diversity(outputs)
        assert stats["duplicate_fraction"] <= 0.30
