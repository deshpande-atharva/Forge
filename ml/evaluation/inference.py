"""Shared inference engine for all model-based evaluation.

Handles model loading, device placement, batched generation, and
tokenization. Used by zero-shot, json-prompt, and adapter eval paths.
"""

from __future__ import annotations

from typing import Any

import torch

# Max input tokens. Must fit the longest prompt (v2_test ~1409 tokens).
# Qwen2.5-0.5B supports 32k; SmolLM2-135M supports 2048.
MAX_INPUT_TOKENS = 2048


class InferenceEngine:
    """Batched inference engine with proper GPU support."""

    def __init__(
        self,
        model_name: str,
        device: str | None = None,
        dtype: str = "auto",
        adapter_path: str | None = None,
    ) -> None:
        from transformers import AutoModelForCausalLM, AutoTokenizer

        self.model_name = model_name
        self.device = device or ("cuda" if torch.cuda.is_available() else "cpu")

        if dtype == "auto":
            torch_dtype = torch.float16 if self.device == "cuda" else torch.float32
        elif dtype == "float16":
            torch_dtype = torch.float16
        else:
            torch_dtype = torch.float32

        print(f"Loading {model_name} on {self.device} ({torch_dtype})...")

        self.tokenizer = AutoTokenizer.from_pretrained(model_name, trust_remote_code=False)
        self.tokenizer.padding_side = "left"
        if self.tokenizer.pad_token is None:
            self.tokenizer.pad_token = self.tokenizer.eos_token
            self.tokenizer.pad_token_id = self.tokenizer.eos_token_id

        load_kwargs: dict[str, Any] = {
            "trust_remote_code": False,
            "torch_dtype": torch_dtype,
        }
        if self.device == "cuda":
            load_kwargs["device_map"] = "cuda"
            load_kwargs["attn_implementation"] = "sdpa"

        self.model = AutoModelForCausalLM.from_pretrained(model_name, **load_kwargs)

        if adapter_path:
            from peft import PeftModel

            self.model = PeftModel.from_pretrained(self.model, adapter_path)
            print(f"  Loaded adapter from {adapter_path}")

        self.model.eval()

        if self.device == "cpu":
            self.model = self.model.to("cpu")

        param_device = str(next(self.model.parameters()).device)
        assert self.device in param_device, (
            f"Model on {param_device}, expected {self.device}. "
            "Check device_map and torch.cuda.is_available()."
        )
        print(f"  Model on {param_device}, dtype={next(self.model.parameters()).dtype}")

    def _apply_template(self, messages: list[dict[str, str]]) -> str:
        """Apply chat template, returning the full prompt string."""
        return self.tokenizer.apply_chat_template(
            messages, tokenize=False, add_generation_prompt=True
        )

    def _tokenize_no_truncation(self, prompt: str) -> int:
        """Return token count without truncation, for diagnostics."""
        return len(self.tokenizer(prompt, truncation=False)["input_ids"])

    def generate_single(
        self,
        messages: list[dict[str, str]],
        max_new_tokens: int = 128,
    ) -> str:
        """Generate a single response."""
        prompt = self._apply_template(messages)
        inputs = self.tokenizer(
            prompt,
            return_tensors="pt",
            truncation=True,
            max_length=MAX_INPUT_TOKENS,
        ).to(self.device)

        with torch.no_grad():
            outputs = self.model.generate(
                **inputs,
                max_new_tokens=max_new_tokens,
                do_sample=False,
                pad_token_id=self.tokenizer.pad_token_id,
                eos_token_id=self.tokenizer.eos_token_id,
            )

        generated = outputs[0][inputs["input_ids"].shape[1] :]
        return self.tokenizer.decode(generated, skip_special_tokens=True).strip()

    def generate_batch(
        self,
        messages_list: list[list[dict[str, str]]],
        max_new_tokens: int = 128,
        batch_size: int = 16,
    ) -> list[str]:
        """Generate responses for a batch of chat message lists."""
        all_responses: list[str] = []

        for start in range(0, len(messages_list), batch_size):
            chunk = messages_list[start : start + batch_size]

            prompts = [self._apply_template(msgs) for msgs in chunk]

            inputs = self.tokenizer(
                prompts,
                return_tensors="pt",
                padding=True,
                truncation=True,
                max_length=MAX_INPUT_TOKENS,
            ).to(self.device)

            with torch.no_grad():
                outputs = self.model.generate(
                    **inputs,
                    max_new_tokens=max_new_tokens,
                    do_sample=False,
                    pad_token_id=self.tokenizer.pad_token_id,
                    eos_token_id=self.tokenizer.eos_token_id,
                )

            for output in outputs:
                generated = output[inputs["input_ids"].shape[1] :]
                text = self.tokenizer.decode(generated, skip_special_tokens=True).strip()
                all_responses.append(text)

        return all_responses

    def check_prompt_fits(
        self,
        messages_list: list[list[dict[str, str]]],
    ) -> dict[str, Any]:
        """Check that all prompts fit within MAX_INPUT_TOKENS.

        Returns stats and a list of any truncated prompt IDs.
        """
        lengths = []
        truncated = []
        for i, msgs in enumerate(messages_list):
            prompt = self._apply_template(msgs)
            n_tokens = self._tokenize_no_truncation(prompt)
            lengths.append(n_tokens)
            if n_tokens > MAX_INPUT_TOKENS:
                truncated.append(i)

        lengths.sort()
        n = len(lengths)
        return {
            "count": n,
            "median": lengths[n // 2] if n else 0,
            "max": lengths[-1] if n else 0,
            "min": lengths[0] if n else 0,
            "truncated_count": len(truncated),
            "truncated_indices": truncated[:20],  # first 20 for brevity
        }


def check_output_diversity(outputs: list[str]) -> dict[str, Any]:
    """Check output diversity and return stats. Raises on truncation patterns.

    Rules:
    - Only evaluated when n >= 50
    - Fails if the most common non-refusal output exceeds 30% of outputs
    - Fails if every output is identical
    - Refusal/clarification responses are excluded from the duplicate check
      since they legitimately repeat

    Returns a dict with duplicate_fraction for recording in metadata.
    """
    from collections import Counter

    stats: dict[str, Any] = {
        "total": len(outputs),
        "unique": len(set(outputs)),
        "duplicate_fraction": 0.0,
    }

    if len(outputs) < 50:
        return stats

    # Filter out expected-repeat patterns (refusals, clarifications)
    refusal_patterns = ["cannot", "can't", "unable", "not available", "don't have"]
    clarif_patterns = ["could you", "please provide", "need more", "what would"]

    def _is_expected_repeat(text: str) -> bool:
        lower = text.lower()
        return any(p in lower for p in refusal_patterns + clarif_patterns)

    non_refusal = [o for o in outputs if not _is_expected_repeat(o)]

    if not non_refusal:
        return stats

    counts = Counter(non_refusal)
    most_common_count = counts.most_common(1)[0][1]
    frac = most_common_count / len(non_refusal)
    stats["duplicate_fraction"] = round(frac, 4)
    stats["most_common_count"] = most_common_count
    stats["non_refusal_count"] = len(non_refusal)

    # Fail: every output identical (clear truncation)
    if len(set(outputs)) == 1 and len(outputs) > 1:
        raise RuntimeError(
            f"All {len(outputs)} outputs are identical. "
            f"This indicates prompt truncation or degenerate generation. "
            f"Output: {outputs[0][:100]!r}..."
        )

    # Fail: most common non-refusal output exceeds 30%
    if frac > 0.30:
        most_common_text = counts.most_common(1)[0][0][:100]
        raise RuntimeError(
            f"Output diversity check failed: {most_common_count}/{len(non_refusal)} "
            f"non-refusal outputs ({frac:.0%}) are identical. "
            f"Most common: {most_common_text!r}..."
        )

    return stats
