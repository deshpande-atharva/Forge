"""Data models for the normalized tool catalog and change reports."""

from __future__ import annotations

from enum import Enum
from typing import Any

from pydantic import BaseModel, Field


class ParamType(str, Enum):
    STRING = "string"
    INTEGER = "integer"
    NUMBER = "number"
    BOOLEAN = "boolean"
    ARRAY = "array"
    OBJECT = "object"


class ToolParameter(BaseModel):
    """Normalized parameter definition."""

    name: str
    param_type: ParamType
    description: str = ""
    required: bool = False
    enum_values: list[str] | None = None
    default: Any = None
    items_type: str | None = None  # for arrays


class NormalizedTool(BaseModel):
    """A tool in the normalized catalog."""

    name: str
    description: str = ""
    parameters: list[ToolParameter] = Field(default_factory=list)
    source: str = ""  # openapi, mcp, json_schema
    domain: str = ""  # incident_v1, commerce, etc.


class ToolCatalog(BaseModel):
    """Collection of normalized tools for a domain version."""

    domain: str
    version: str
    tools: list[NormalizedTool] = Field(default_factory=list)

    def get_tool(self, name: str) -> NormalizedTool | None:
        """Find a tool by name."""
        for t in self.tools:
            if t.name == name:
                return t
        return None

    def tool_names(self) -> set[str]:
        """All tool names in this catalog."""
        return {t.name for t in self.tools}


class ChangeType(str, Enum):
    TOOL_ADDED = "tool_added"
    TOOL_REMOVED = "tool_removed"
    TOOL_RENAMED = "tool_renamed"
    PARAM_ADDED = "param_added"
    PARAM_REMOVED = "param_removed"
    PARAM_TYPE_CHANGED = "param_type_changed"
    PARAM_REQUIRED_CHANGED = "param_required_changed"
    PARAM_ENUM_CHANGED = "param_enum_changed"
    DESCRIPTION_CHANGED = "description_changed"


class ContractChange(BaseModel):
    """A single detected change between versions."""

    change_type: ChangeType
    breaking: bool
    tool_name: str
    param_name: str | None = None
    old_value: Any = None
    new_value: Any = None
    description: str = ""


class BreakingChangeReport(BaseModel):
    """Full report of changes between two catalog versions."""

    old_domain: str
    old_version: str
    new_domain: str
    new_version: str
    changes: list[ContractChange] = Field(default_factory=list)
    breaking_count: int = 0
    non_breaking_count: int = 0

    def breaking_changes(self) -> list[ContractChange]:
        return [c for c in self.changes if c.breaking]

    def summary(self) -> str:
        lines = [
            f"Contract diff: {self.old_domain}@{self.old_version} → "
            f"{self.new_domain}@{self.new_version}",
            f"Total changes: {len(self.changes)}",
            f"Breaking: {self.breaking_count}, Non-breaking: {self.non_breaking_count}",
            "",
        ]
        for c in self.changes:
            marker = "BREAKING" if c.breaking else "info"
            lines.append(
                f"  [{marker}] {c.change_type.value}: {c.tool_name}"
                + (f".{c.param_name}" if c.param_name else "")
                + (f" — {c.description}" if c.description else "")
            )
        return "\n".join(lines)
