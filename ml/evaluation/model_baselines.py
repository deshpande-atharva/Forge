"""Model-based baselines using SmolLM2-135M-Instruct.

Runs the base model (no fine-tuning) on eval examples to establish
the zero-shot baseline. Optimized for CPU speed:
- max_new_tokens=128 (tool calls are ~30-50 tokens)
- Greedy decoding with KV cache (default in generate())
- EOS token stopping
- Truncated prompt at 512 tokens
"""

from __future__ import annotations

import json
import re
from typing import Any

from ml.datasets.models import ToolCall, TrainingExample
from ml.training.formatter import format_tool_catalog

# Lazy-loaded model and tokenizer
_model: Any = None
_tokenizer: Any = None


def _load_model(model_name: str = "HuggingFaceTB/SmolLM2-135M-Instruct") -> tuple[Any, Any]:
    """Load model and tokenizer once, cache for reuse."""
    global _model, _tokenizer
    if _model is not None:
        return _model, _tokenizer

    import torch
    from transformers import AutoModelForCausalLM, AutoTokenizer

    print(f"Loading {model_name}...")
    _tokenizer = AutoTokenizer.from_pretrained(model_name, trust_remote_code=False)
    if _tokenizer.pad_token is None:
        _tokenizer.pad_token = _tokenizer.eos_token
    _model = AutoModelForCausalLM.from_pretrained(
        model_name,
        dtype=torch.float32,
        trust_remote_code=False,
    )
    _model.eval()
    print("Model loaded.")
    return _model, _tokenizer


def _generate_response(messages: list[dict[str, str]], max_new_tokens: int = 128) -> str:
    """Generate a response from the model given chat messages.

    Optimized for speed: greedy decoding, KV cache, early EOS stopping.
    """
    import torch

    model, tokenizer = _load_model()

    prompt = tokenizer.apply_chat_template(
        messages,
        tokenize=False,
        add_generation_prompt=True,
    )
    inputs = tokenizer(prompt, return_tensors="pt", truncation=True, max_length=512)

    with torch.no_grad():
        outputs = model.generate(
            **inputs,
            max_new_tokens=max_new_tokens,
            do_sample=False,
            pad_token_id=tokenizer.pad_token_id,
            eos_token_id=tokenizer.eos_token_id,
        )

    generated = outputs[0][inputs["input_ids"].shape[1] :]
    return tokenizer.decode(generated, skip_special_tokens=True).strip()


def _parse_tool_calls(text: str) -> tuple[list[ToolCall], str]:
    """Try to parse tool calls from model output."""
    text = text.strip()

    # Try JSON object
    json_match = re.search(r"\{.*\}", text, re.DOTALL)
    array_match = re.search(r"\[.*\]", text, re.DOTALL)

    if json_match:
        try:
            parsed = json.loads(json_match.group())
            if isinstance(parsed, dict) and "tool" in parsed:
                return [
                    ToolCall(
                        tool_name=parsed["tool"],
                        arguments=parsed.get("arguments", {}),
                    )
                ], "tool_call"
        except (json.JSONDecodeError, KeyError):
            pass

    if array_match:
        try:
            parsed = json.loads(array_match.group())
            if isinstance(parsed, list) and all(isinstance(x, dict) for x in parsed):
                calls = []
                for item in parsed:
                    if "tool" in item:
                        calls.append(
                            ToolCall(
                                tool_name=item["tool"],
                                arguments=item.get("arguments", {}),
                            )
                        )
                if calls:
                    return calls, "tool_call"
        except (json.JSONDecodeError, KeyError):
            pass

    # Refusal / clarification detection
    lower = text.lower()
    if any(w in lower for w in ["cannot", "can't", "unable", "don't have", "not available"]):
        return [], "refusal"
    if any(w in lower for w in ["could you", "please provide", "what", "which", "need more"]):
        return [], "clarification"

    return [], "tool_call"


def zero_shot_predict(example: TrainingExample) -> tuple[list[ToolCall], str, str]:
    """Zero-shot baseline: base model with no fine-tuning.

    Returns (calls, response_type, raw_model_output).
    """
    system_prompt = format_tool_catalog(example.tool_catalog)
    messages = [
        {"role": "system", "content": system_prompt},
        {"role": "user", "content": example.user_request},
    ]
    response = _generate_response(messages)
    calls, resp_type = _parse_tool_calls(response)
    return calls, resp_type, response
