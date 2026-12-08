"""Format training examples into chat messages for SFT.

Converts TrainingExample instances into the chat format expected by
SmolLM2-Instruct's chat template. Each example becomes a list of messages:
- system: available tools
- user: the request
- assistant: the tool calls (or clarification/refusal)
"""

from __future__ import annotations

import json
from typing import Any

from ml.datasets.models import TrainingExample


def format_tool_catalog(tools: list[dict[str, Any]]) -> str:
    """Format a tool catalog as a system prompt string."""
    lines = ["You are a helpful assistant with access to the following tools:\n"]
    for tool in tools:
        lines.append(f"### {tool['name']}")
        if tool.get("description"):
            lines.append(f"{tool['description']}")
        schema = tool.get("inputSchema", {})
        props = schema.get("properties", {})
        required = schema.get("required", [])
        if props:
            lines.append("Parameters:")
            for pname, pdef in props.items():
                req_marker = " (required)" if pname in required else ""
                ptype = pdef.get("type", "string")
                desc = pdef.get("description", "")
                enum = pdef.get("enum")
                param_line = f"  - {pname}: {ptype}{req_marker}"
                if desc:
                    param_line += f" — {desc}"
                if enum:
                    param_line += f" [options: {', '.join(str(e) for e in enum)}]"
                lines.append(param_line)
        lines.append("")
    lines.append(
        "To call a tool, respond with a JSON object: "
        '{"tool": "<name>", "arguments": {<args>}}\n'
        "If you need to call multiple tools, respond with a JSON array of tool calls.\n"
        "If you cannot fulfill the request with available tools, explain why.\n"
        "If the request is missing required information, ask for clarification."
    )
    return "\n".join(lines)


def format_assistant_response(example: TrainingExample) -> str:
    """Format the expected assistant response."""
    if example.expected_response_type == "refusal":
        return (
            "I cannot fulfill this request. "
            "The available tools don't support this action, "
            "or the request is not appropriate."
        )

    if example.expected_response_type == "clarification":
        return example.expected_clarification or "Could you provide more details?"

    # Tool call response
    calls = example.expected_calls
    if len(calls) == 1:
        return json.dumps(
            {"tool": calls[0].tool_name, "arguments": calls[0].arguments},
            indent=None,
        )
    else:
        return json.dumps(
            [{"tool": c.tool_name, "arguments": c.arguments} for c in calls],
            indent=None,
        )


def example_to_messages(example: TrainingExample) -> list[dict[str, str]]:
    """Convert a TrainingExample to a list of chat messages."""
    system_msg = format_tool_catalog(example.tool_catalog)
    assistant_msg = format_assistant_response(example)

    return [
        {"role": "system", "content": system_msg},
        {"role": "user", "content": example.user_request},
        {"role": "assistant", "content": assistant_msg},
    ]


def examples_to_dataset(
    examples: list[TrainingExample],
) -> list[dict[str, Any]]:
    """Convert a list of TrainingExamples to a dataset of message lists.

    Returns a list of dicts with 'messages' key for HuggingFace datasets.
    """
    return [{"messages": example_to_messages(ex)} for ex in examples]
