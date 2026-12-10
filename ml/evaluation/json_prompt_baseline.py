"""JSON-prompt baseline: prompt-engineering for JSON tool-call output.

Uses a tighter system prompt that explicitly demands JSON format and
lists available tools with their parameter names. This is NOT true
constrained/structured decoding (which uses grammar-guided generation
via outlines or xgrammar). Real constrained decoding is DEFERRED.

Shares the InferenceEngine with model_baselines for GPU/batching.
"""

from __future__ import annotations

import json

from ml.datasets.models import ToolCall, TrainingExample
from ml.evaluation.inference import InferenceEngine
from ml.evaluation.model_baselines import get_engine, parse_tool_calls

# Optional separate engine (if model differs from zero-shot)
_engine: InferenceEngine | None = None


def init_json_prompt_engine(
    model_name: str = "Qwen/Qwen2.5-0.5B-Instruct",
    device: str | None = None,
) -> InferenceEngine:
    """Initialize engine for json-prompt baseline (can share with zero-shot)."""
    global _engine
    _engine = InferenceEngine(model_name=model_name, device=device)
    return _engine


def _get_engine() -> InferenceEngine:
    """Get json-prompt engine, falling back to the shared one."""
    if _engine is not None:
        return _engine
    return get_engine()


def _build_json_prompt(example: TrainingExample) -> list[dict[str, str]]:
    """Build messages with a JSON-focused system prompt."""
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
    return [
        {"role": "system", "content": system},
        {"role": "user", "content": example.user_request},
    ]


def json_prompt_predict(example: TrainingExample) -> tuple[list[ToolCall], str, str]:
    """JSON-prompt: single-example prediction."""
    engine = _get_engine()
    messages = _build_json_prompt(example)
    response = engine.generate_single(messages)

    # Parse with "none" tool handling
    calls, resp_type = _parse_json_response(response)
    return calls, resp_type, response


def json_prompt_predict_batch(
    examples: list[TrainingExample],
    batch_size: int = 16,
) -> list[tuple[list[ToolCall], str, str]]:
    """JSON-prompt: batched prediction."""
    from ml.evaluation.inference import check_output_diversity

    engine = _get_engine()
    messages_list = [_build_json_prompt(ex) for ex in examples]

    stats = engine.check_prompt_fits(messages_list)
    if stats["truncated_count"] > 0:
        raise RuntimeError(
            f"{stats['truncated_count']}/{stats['count']} prompts truncated. Max: {stats['max']} tokens."
        )

    responses = engine.generate_batch(messages_list, batch_size=batch_size)
    check_output_diversity(responses)

    results = []
    for response in responses:
        calls, resp_type = _parse_json_response(response)
        results.append((calls, resp_type, response))
    return results


def _parse_json_response(text: str) -> tuple[list[ToolCall], str]:
    """Parse with extra handling for {"tool": "none"} refusal pattern."""
    import re

    text = text.strip()
    if not text:
        return [], "tool_call"

    # Check for explicit "none" refusal first
    json_match = re.search(r"\{.*\}", text, re.DOTALL)
    if json_match:
        try:
            parsed = json.loads(json_match.group())
            if isinstance(parsed, dict) and parsed.get("tool") == "none":
                return [], "refusal"
        except json.JSONDecodeError:
            pass

    # Fall through to standard parsing
    return parse_tool_calls(text)
