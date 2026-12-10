"""JSON-prompt baseline: prompt-engineering for JSON tool-call output.

Uses a tighter system prompt that explicitly demands JSON format and
lists available tools with their parameter names. This is NOT true
constrained/structured decoding (which uses grammar-guided generation
via outlines or xgrammar). Real constrained decoding is DEFERRED.
"""

from __future__ import annotations

import json
import re
from typing import Any

from ml.datasets.models import ToolCall, TrainingExample

_model: Any = None
_tokenizer: Any = None


def _load_model(model_name: str = "Qwen/Qwen2.5-0.5B-Instruct") -> tuple[Any, Any]:
    """Load model and tokenizer, cached."""
    global _model, _tokenizer
    if _model is not None:
        return _model, _tokenizer

    import torch
    from transformers import AutoModelForCausalLM, AutoTokenizer

    print(f"Loading {model_name} for structured decoding...")
    _tokenizer = AutoTokenizer.from_pretrained(model_name, trust_remote_code=False)
    if _tokenizer.pad_token is None:
        _tokenizer.pad_token = _tokenizer.eos_token
    _model = AutoModelForCausalLM.from_pretrained(
        model_name,
        dtype=torch.float32,
        trust_remote_code=False,
    )
    _model.eval()
    return _model, _tokenizer


def _build_constrained_prompt(example: TrainingExample) -> str:
    """Build a prompt that strongly encourages JSON output."""
    tools_json = json.dumps(
        [
            {
                "name": t["name"],
                "params": list(t.get("inputSchema", {}).get("properties", {}).keys()),
            }
            for t in example.tool_catalog
        ],
    )

    system = (
        "You are a tool-calling assistant. You MUST respond with ONLY a JSON object.\n"
        f"Available tools: {tools_json}\n"
        'Response format: {{"tool": "<tool_name>", "arguments": {{<args>}}}}\n'
        "For multiple calls: [{...}, {...}]\n"
        'If you cannot help, respond: {"tool": "none", "arguments": {}}'
    )

    return system


def json_prompt_predict(example: TrainingExample) -> tuple[list[ToolCall], str, str]:
    """JSON-prompt baseline: prompt-constrained JSON output.

    Uses a tighter prompt that demands JSON format, then parses the output.
    Returns (calls, response_type, raw_model_output).
    Without outlines, we rely on the prompt constraint + parsing.
    """
    import torch

    model, tokenizer = _load_model()

    system = _build_constrained_prompt(example)
    messages = [
        {"role": "system", "content": system},
        {"role": "user", "content": example.user_request},
    ]

    prompt = tokenizer.apply_chat_template(messages, tokenize=False, add_generation_prompt=True)
    inputs = tokenizer(prompt, return_tensors="pt", truncation=True, max_length=512)

    with torch.no_grad():
        outputs = model.generate(
            **inputs,
            max_new_tokens=128,
            do_sample=False,
            pad_token_id=tokenizer.pad_token_id,
            eos_token_id=tokenizer.eos_token_id,
        )

    generated = outputs[0][inputs["input_ids"].shape[1] :]
    text = tokenizer.decode(generated, skip_special_tokens=True).strip()

    # Parse JSON from output
    calls, resp_type = _parse_response(text)
    return calls, resp_type, text


def _parse_response(text: str) -> tuple[list[ToolCall], str]:
    """Parse tool calls from model output text."""
    json_match = re.search(r"\{.*\}", text, re.DOTALL)
    array_match = re.search(r"\[.*\]", text, re.DOTALL)

    if array_match:
        try:
            parsed = json.loads(array_match.group())
            if isinstance(parsed, list):
                calls = []
                for item in parsed:
                    if isinstance(item, dict) and "tool" in item and item["tool"] != "none":
                        calls.append(
                            ToolCall(
                                tool_name=item["tool"],
                                arguments=item.get("arguments", {}),
                            )
                        )
                if calls:
                    return calls, "tool_call"
        except json.JSONDecodeError:
            pass

    if json_match:
        try:
            parsed = json.loads(json_match.group())
            if isinstance(parsed, dict) and "tool" in parsed:
                if parsed["tool"] == "none":
                    return [], "refusal"
                return [
                    ToolCall(
                        tool_name=parsed["tool"],
                        arguments=parsed.get("arguments", {}),
                    )
                ], "tool_call"
        except json.JSONDecodeError:
            pass

    lower = text.lower()
    if any(w in lower for w in ["cannot", "can't", "unable"]):
        return [], "refusal"
    return [], "tool_call"
