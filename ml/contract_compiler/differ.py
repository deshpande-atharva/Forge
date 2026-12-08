"""Semantic diff engine for tool catalogs.

Compares two ToolCatalogs and produces a BreakingChangeReport detailing
all additions, removals, renames, and parameter-level changes.
"""

from __future__ import annotations

from difflib import SequenceMatcher

from ml.contract_compiler.models import (
    BreakingChangeReport,
    ChangeType,
    ContractChange,
    NormalizedTool,
    ToolCatalog,
)


def _similarity(a: str, b: str) -> float:
    """String similarity ratio between 0 and 1."""
    return SequenceMatcher(None, a.lower(), b.lower()).ratio()


def _find_likely_rename(
    tool: NormalizedTool,
    candidates: list[NormalizedTool],
    threshold: float = 0.4,
) -> NormalizedTool | None:
    """Find the most likely renamed version of a tool in the candidate list.

    Uses a combination of name similarity and parameter overlap.
    """
    best_match = None
    best_score = threshold

    old_param_names = {p.name for p in tool.parameters}

    for candidate in candidates:
        # Name similarity
        name_sim = _similarity(tool.name, candidate.name)

        # Parameter overlap (Jaccard)
        new_param_names = {p.name for p in candidate.parameters}
        if old_param_names or new_param_names:
            intersection = old_param_names & new_param_names
            union = old_param_names | new_param_names
            param_sim = len(intersection) / len(union) if union else 0
        else:
            param_sim = 1.0  # both empty

        # Description similarity
        desc_sim = _similarity(tool.description, candidate.description)

        # Weighted score
        score = 0.3 * name_sim + 0.4 * param_sim + 0.3 * desc_sim

        if score > best_score:
            best_score = score
            best_match = candidate

    return best_match


def _diff_parameters(
    old_tool: NormalizedTool,
    new_tool: NormalizedTool,
) -> list[ContractChange]:
    """Compare parameters between old and new versions of a tool."""
    changes: list[ContractChange] = []
    old_params = {p.name: p for p in old_tool.parameters}
    new_params = {p.name: p for p in new_tool.parameters}

    # Removed params
    for name in old_params:
        if name not in new_params:
            changes.append(
                ContractChange(
                    change_type=ChangeType.PARAM_REMOVED,
                    breaking=True,
                    tool_name=new_tool.name,
                    param_name=name,
                    old_value=old_params[name].param_type.value,
                    description=f"Parameter '{name}' removed",
                )
            )

    # Added params
    for name in new_params:
        if name not in old_params:
            p = new_params[name]
            is_breaking = p.required and p.default is None
            changes.append(
                ContractChange(
                    change_type=ChangeType.PARAM_ADDED,
                    breaking=is_breaking,
                    tool_name=new_tool.name,
                    param_name=name,
                    new_value=p.param_type.value,
                    description=f"{'Required' if is_breaking else 'Optional'} parameter '{name}' added",
                )
            )

    # Changed params
    for name in old_params:
        if name not in new_params:
            continue
        old_p = old_params[name]
        new_p = new_params[name]

        if old_p.param_type != new_p.param_type:
            changes.append(
                ContractChange(
                    change_type=ChangeType.PARAM_TYPE_CHANGED,
                    breaking=True,
                    tool_name=new_tool.name,
                    param_name=name,
                    old_value=old_p.param_type.value,
                    new_value=new_p.param_type.value,
                    description=f"Type changed from {old_p.param_type.value} to {new_p.param_type.value}",
                )
            )

        if old_p.required != new_p.required:
            is_breaking = new_p.required and not old_p.required
            changes.append(
                ContractChange(
                    change_type=ChangeType.PARAM_REQUIRED_CHANGED,
                    breaking=is_breaking,
                    tool_name=new_tool.name,
                    param_name=name,
                    old_value=old_p.required,
                    new_value=new_p.required,
                    description=f"Required changed: {old_p.required} → {new_p.required}",
                )
            )

        if old_p.enum_values != new_p.enum_values:
            # Breaking if old values removed
            old_set = set(old_p.enum_values or [])
            new_set = set(new_p.enum_values or [])
            removed = old_set - new_set
            is_breaking = len(removed) > 0
            changes.append(
                ContractChange(
                    change_type=ChangeType.PARAM_ENUM_CHANGED,
                    breaking=is_breaking,
                    tool_name=new_tool.name,
                    param_name=name,
                    old_value=sorted(old_set) if old_set else None,
                    new_value=sorted(new_set) if new_set else None,
                    description="Enum values changed"
                    + (f", removed: {sorted(removed)}" if removed else ""),
                )
            )

    return changes


def diff_catalogs(old: ToolCatalog, new: ToolCatalog) -> BreakingChangeReport:
    """Compare two tool catalogs and produce a breaking-change report."""
    changes: list[ContractChange] = []

    old_names = old.tool_names()
    new_names = new.tool_names()

    removed_names = old_names - new_names
    added_names = new_names - old_names
    common_names = old_names & new_names

    # Detect renames among removed → added pairs
    renamed_old_to_new: dict[str, str] = {}
    remaining_added = list(added_names)

    for removed_name in removed_names:
        old_tool = old.get_tool(removed_name)
        assert old_tool is not None
        added_tools = [new.get_tool(n) for n in remaining_added]
        added_tools_valid = [t for t in added_tools if t is not None]
        match = _find_likely_rename(old_tool, added_tools_valid)
        if match:
            renamed_old_to_new[removed_name] = match.name
            remaining_added.remove(match.name)

    # Report renames
    for old_name, new_name in renamed_old_to_new.items():
        changes.append(
            ContractChange(
                change_type=ChangeType.TOOL_RENAMED,
                breaking=True,
                tool_name=old_name,
                new_value=new_name,
                description=f"Tool renamed: {old_name} → {new_name}",
            )
        )
        # Also diff the parameters of the renamed tool
        old_tool = old.get_tool(old_name)
        new_tool = new.get_tool(new_name)
        assert old_tool is not None and new_tool is not None
        changes.extend(_diff_parameters(old_tool, new_tool))

    # Truly removed tools (not renamed)
    for name in removed_names - set(renamed_old_to_new.keys()):
        changes.append(
            ContractChange(
                change_type=ChangeType.TOOL_REMOVED,
                breaking=True,
                tool_name=name,
                description=f"Tool '{name}' removed",
            )
        )

    # Truly added tools (not renamed)
    for name in remaining_added:
        changes.append(
            ContractChange(
                change_type=ChangeType.TOOL_ADDED,
                breaking=False,
                tool_name=name,
                description=f"Tool '{name}' added",
            )
        )

    # Compare common tools
    for name in common_names:
        old_tool = old.get_tool(name)
        new_tool = new.get_tool(name)
        assert old_tool is not None and new_tool is not None

        # Description changes
        if old_tool.description != new_tool.description:
            changes.append(
                ContractChange(
                    change_type=ChangeType.DESCRIPTION_CHANGED,
                    breaking=False,
                    tool_name=name,
                    old_value=old_tool.description,
                    new_value=new_tool.description,
                    description="Tool description changed",
                )
            )

        # Parameter diff
        changes.extend(_diff_parameters(old_tool, new_tool))

    breaking_count = sum(1 for c in changes if c.breaking)
    return BreakingChangeReport(
        old_domain=old.domain,
        old_version=old.version,
        new_domain=new.domain,
        new_version=new.version,
        changes=changes,
        breaking_count=breaking_count,
        non_breaking_count=len(changes) - breaking_count,
    )
