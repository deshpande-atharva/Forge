"""Model-based baselines: zero-shot and adapter evaluation.

Uses the shared InferenceEngine for proper GPU placement, fp16, batching.
"""

from __future__ import annotations

import json
import re

from ml.datasets.models import ToolCall, TrainingExample
from ml.evaluation.inference import MAX_INPUT_TOKENS, InferenceEngine
from ml.training.formatter import format_tool_catalog

# Global engine, set by init_engine()
_engine: InferenceEngine | None = None


def init_engine(
    model_name: str = "HuggingFaceTB/SmolLM2-135M-Instruct",
    adapter_path: str | None = None,
    device: str | None = None,
) -> InferenceEngine:
    """Initialize or reinitialize the inference engine."""
    global _engine
    _engine = InferenceEngine(
        model_name=model_name,
        adapter_path=adapter_path,
        device=device,
    )
    return _engine


def get_engine() -> InferenceEngine:
    """Get the current engine, fail if not initialized."""
    if _engine is None:
        raise RuntimeError("Call init_engine() before predict functions")
    return _engine


def _build_messages(example: TrainingExample) -> list[dict[str, str]]:
    """Build chat messages for zero-shot evaluation."""
    system_prompt = format_tool_catalog(example.tool_catalog)
    return [
        {"role": "system", "content": system_prompt},
        {"role": "user", "content": example.user_request},
    ]


def parse_tool_calls(text: str) -> tuple[list[ToolCall], str]:
    """Parse tool calls from model output text."""
    text = text.strip()
    if not text:
        return [], "tool_call"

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
                calls = [
                    ToolCall(tool_name=item["tool"], arguments=item.get("arguments", {}))
                    for item in parsed
                    if "tool" in item
                ]
                if calls:
                    return calls, "tool_call"
        except (json.JSONDecodeError, KeyError):
            pass

    lower = text.lower()
    if any(w in lower for w in ["cannot", "can't", "unable", "don't have", "not available"]):
        return [], "refusal"
    if any(w in lower for w in ["could you", "please provide", "what", "which", "need more"]):
        return [], "clarification"

    return [], "tool_call"


def zero_shot_predict(example: TrainingExample) -> tuple[list[ToolCall], str, str]:
    """Zero-shot: single-example prediction (for compatibility)."""
    engine = get_engine()
    messages = _build_messages(example)
    response = engine.generate_single(messages)
    calls, resp_type = parse_tool_calls(response)
    return calls, resp_type, response


def zero_shot_predict_batch(
    examples: list[TrainingExample],
    batch_size: int = 16,
) -> list[tuple[list[ToolCall], str, str]]:
    """Zero-shot: batched prediction for speed."""
    from ml.evaluation.inference import check_output_diversity

    engine = get_engine()
    messages_list = [_build_messages(ex) for ex in examples]

    # Pre-flight: check prompts fit
    stats = engine.check_prompt_fits(messages_list)
    if stats["truncated_count"] > 0:
        raise RuntimeError(
            f"{stats['truncated_count']}/{stats['count']} prompts exceed "
            f"{MAX_INPUT_TOKENS} tokens and would be truncated. "
            f"Max prompt: {stats['max']} tokens."
        )

    responses = engine.generate_batch(messages_list, batch_size=batch_size)

    # Post-flight: check output diversity (raises on truncation patterns)
    check_output_diversity(responses)

    results = []
    for response in responses:
        calls, resp_type = parse_tool_calls(response)
        results.append((calls, resp_type, response))
    return results
