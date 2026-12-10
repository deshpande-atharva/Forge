"""Shared inference engine for all model-based evaluation.

Handles model loading, device placement, batched generation, and
tokenization. Used by zero-shot, json-prompt, and adapter eval paths.
"""

from __future__ import annotations

from typing import Any

import torch


class InferenceEngine:
    """Batched inference engine with proper GPU support.

    Usage:
        engine = InferenceEngine("Qwen/Qwen2.5-0.5B-Instruct")
        outputs = engine.generate_batch(prompts, max_new_tokens=128)
    """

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

        # Resolve dtype
        if dtype == "auto":
            torch_dtype = torch.float16 if self.device == "cuda" else torch.float32
        elif dtype == "float16":
            torch_dtype = torch.float16
        else:
            torch_dtype = torch.float32

        print(f"Loading {model_name} on {self.device} ({torch_dtype})...")

        self.tokenizer = AutoTokenizer.from_pretrained(
            model_name, trust_remote_code=False
        )
        # Left-pad for batched generation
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

        self.model = AutoModelForCausalLM.from_pretrained(
            model_name, **load_kwargs
        )

        # Load adapter if provided
        if adapter_path:
            from peft import PeftModel
            self.model = PeftModel.from_pretrained(self.model, adapter_path)
            print(f"  Loaded adapter from {adapter_path}")

        self.model.eval()

        # Move to device if not already there (device_map handles CUDA)
        if self.device == "cpu":
            self.model = self.model.to("cpu")

        # Verify device
        param_device = str(next(self.model.parameters()).device)
        assert self.device in param_device, (
            f"Model on {param_device}, expected {self.device}. "
            "Check device_map and torch.cuda.is_available()."
        )
        print(f"  Model on {param_device}, dtype={next(self.model.parameters()).dtype}")

    def generate_single(
        self,
        messages: list[dict[str, str]],
        max_new_tokens: int = 128,
    ) -> str:
        """Generate a single response from chat messages."""
        prompt = self.tokenizer.apply_chat_template(
            messages, tokenize=False, add_generation_prompt=True
        )
        inputs = self.tokenizer(
            prompt, return_tensors="pt", truncation=True, max_length=512
        ).to(self.device)

        with torch.no_grad():
            outputs = self.model.generate(
                **inputs,
                max_new_tokens=max_new_tokens,
                do_sample=False,
                pad_token_id=self.tokenizer.pad_token_id,
                eos_token_id=self.tokenizer.eos_token_id,
            )

        generated = outputs[0][inputs["input_ids"].shape[1]:]
        return self.tokenizer.decode(generated, skip_special_tokens=True).strip()

    def generate_batch(
        self,
        messages_list: list[list[dict[str, str]]],
        max_new_tokens: int = 128,
        batch_size: int = 16,
    ) -> list[str]:
        """Generate responses for a batch of chat message lists.

        Left-pads inputs for batched generation. Processes in chunks of
        batch_size to manage memory.
        """
        all_responses: list[str] = []

        for start in range(0, len(messages_list), batch_size):
            chunk = messages_list[start: start + batch_size]

            # Build prompts
            prompts = [
                self.tokenizer.apply_chat_template(
                    msgs, tokenize=False, add_generation_prompt=True
                )
                for msgs in chunk
            ]

            # Tokenize with left padding
            inputs = self.tokenizer(
                prompts,
                return_tensors="pt",
                padding=True,
                truncation=True,
                max_length=512,
            ).to(self.device)

            with torch.no_grad():
                outputs = self.model.generate(
                    **inputs,
                    max_new_tokens=max_new_tokens,
                    do_sample=False,
                    pad_token_id=self.tokenizer.pad_token_id,
                    eos_token_id=self.tokenizer.eos_token_id,
                )

            # Decode each output, stripping the prompt+padding prefix
            for output in outputs:
                generated = output[inputs["input_ids"].shape[1]:]
                text = self.tokenizer.decode(generated, skip_special_tokens=True).strip()
                all_responses.append(text)

        return all_responses

    def prompt_token_stats(
        self,
        messages_list: list[list[dict[str, str]]],
    ) -> dict[str, int]:
        """Compute prompt token statistics for diagnostics."""
        lengths = []
        for msgs in messages_list:
            prompt = self.tokenizer.apply_chat_template(
                msgs, tokenize=False, add_generation_prompt=True
            )
            tokens = self.tokenizer(prompt, truncation=True, max_length=512)
            lengths.append(len(tokens["input_ids"]))

        lengths.sort()
        n = len(lengths)
        return {
            "count": n,
            "median": lengths[n // 2] if n else 0,
            "max": lengths[-1] if n else 0,
            "min": lengths[0] if n else 0,
            "p95": lengths[int(n * 0.95)] if n else 0,
        }
