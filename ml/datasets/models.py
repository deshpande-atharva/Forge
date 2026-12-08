"""Data models for training and evaluation examples."""

from __future__ import annotations

from enum import Enum
from typing import Any

from pydantic import BaseModel, Field


class ExampleCategory(str, Enum):
    SINGLE_TOOL = "single_tool"
    SEQUENTIAL_MULTI = "sequential_multi"
    PARALLEL = "parallel"
    MISSING_PARAM = "missing_param"
    UNAVAILABLE_TOOL = "unavailable_tool"
    HARD_NEGATIVE = "hard_negative"
    AMBIGUOUS = "ambiguous"
    ADVERSARIAL = "adversarial"
    LONG_CATALOG = "long_catalog"
    SCHEMA_EVOLUTION = "schema_evolution"


class ToolCall(BaseModel):
    """A single tool call with its arguments."""

    tool_name: str
    arguments: dict[str, Any]


class ToolResult(BaseModel):
    """Result of executing a tool call."""

    tool_name: str
    success: bool
    result: Any = None
    error: str | None = None


class TrainingExample(BaseModel):
    """A single training/eval example."""

    id: str
    category: ExampleCategory
    domain: str  # incident_v1, incident_v2, commerce
    user_request: str
    tool_catalog: list[dict[str, Any]]  # MCP tool definitions available
    expected_calls: list[ToolCall]  # gold tool call sequence
    expected_state_changes: list[dict[str, Any]] = Field(default_factory=list)
    expected_response_type: str = "tool_call"  # tool_call, clarification, refusal
    expected_clarification: str | None = None
    tags: list[str] = Field(default_factory=list)
    difficulty: str = "medium"  # easy, medium, hard
    template_id: str = ""  # tracks which template generated this
