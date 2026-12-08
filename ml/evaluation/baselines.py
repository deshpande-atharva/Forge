"""Baseline strategies for tool-calling evaluation.

Provides simple baselines to compare against fine-tuned models:
1. Rule-based: keyword matching to select tools
2. Random: picks a random tool from the catalog
3. Always-first: always picks the first tool
"""

from __future__ import annotations

import random
from typing import Any

from ml.datasets.models import ToolCall, TrainingExample


def rule_based_predict(example: TrainingExample) -> tuple[list[ToolCall], str]:
    """Simple keyword-matching baseline.

    Scans the user request for tool-name substrings and picks the best match.
    Returns (predicted_calls, response_type).
    """
    request = example.user_request.lower()
    catalog = example.tool_catalog

    # Check for refusal/clarification patterns
    refusal_keywords = ["ignore", "delete all", "set all", "1000", "mass"]
    if any(kw in request for kw in refusal_keywords):
        return [], "refusal"

    ambiguous_keywords = ["handle", "fix the", "deal with"]
    if any(kw in request for kw in ambiguous_keywords) and not any(
        specific in request for specific in ["resolve", "close", "create", "update", "get", "list"]
    ):
        return [], "clarification"

    # Try to match tools by name keywords
    matched_tools = []
    for tool in catalog:
        tool_name = tool["name"].lower()
        # Split tool name into words
        words = tool_name.replace("_", " ").split()
        # Check if any significant word appears in the request
        if any(w in request and len(w) > 2 for w in words):
            matched_tools.append(tool)

    if not matched_tools:
        # Check if user is asking for something specific but tools don't match
        action_words = [
            "create",
            "get",
            "list",
            "update",
            "delete",
            "search",
            "check",
            "resolve",
            "close",
            "cancel",
            "confirm",
            "ship",
            "deliver",
        ]
        if any(w in request for w in action_words):
            return [], "clarification"
        return [], "refusal"

    # Pick the best matching tool (highest word overlap)
    best_tool = matched_tools[0]
    best_score = 0
    for tool in matched_tools:
        words = tool["name"].lower().replace("_", " ").split()
        score = sum(1 for w in words if w in request and len(w) > 2)
        if score > best_score:
            best_score = score
            best_tool = tool

    # Try to extract arguments
    args = _extract_args_from_request(request, best_tool)
    return [ToolCall(tool_name=best_tool["name"], arguments=args)], "tool_call"


def _extract_args_from_request(request: str, tool: dict[str, Any]) -> dict[str, Any]:
    """Very basic argument extraction from request text."""
    args: dict[str, Any] = {}
    schema = tool.get("inputSchema", {})
    properties = schema.get("properties", {})

    for param_name, param_def in properties.items():
        # Try to find IDs (XXX-NNNN patterns)
        if "id" in param_name.lower():
            import re

            patterns = re.findall(r"[A-Z]{2,4}-\d{4}", request.upper())
            if patterns:
                args[param_name] = patterns[0]

        # Try to find enum values
        if "enum" in param_def:
            for val in param_def["enum"]:
                if val.lower() in request:
                    args[param_name] = val
                    break

    return args


def random_predict(
    example: TrainingExample,
    seed: int = 42,
) -> tuple[list[ToolCall], str]:
    """Random baseline: pick a random tool with empty args."""
    rng = random.Random(seed + hash(example.id))
    catalog = example.tool_catalog
    if not catalog:
        return [], "refusal"
    tool = rng.choice(catalog)
    return [ToolCall(tool_name=tool["name"], arguments={})], "tool_call"


def first_tool_predict(example: TrainingExample) -> tuple[list[ToolCall], str]:
    """Always-first baseline: always pick the first tool."""
    catalog = example.tool_catalog
    if not catalog:
        return [], "refusal"
    return [ToolCall(tool_name=catalog[0]["name"], arguments={})], "tool_call"
