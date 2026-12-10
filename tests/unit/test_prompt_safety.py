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
        outputs = [f"output_{i}" for i in range(100)]
        check_output_diversity(outputs)  # should not raise

    def test_identical_outputs_fail(self) -> None:
        outputs = ["same output"] * 100
        import pytest

        with pytest.raises(RuntimeError, match="diversity"):
            check_output_diversity(outputs)

    def test_small_batch_skipped(self) -> None:
        outputs = ["same"] * 5
        check_output_diversity(outputs)  # small batches skip the check
