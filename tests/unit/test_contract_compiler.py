"""Tests for the contract compiler — normalization and diff engine."""

from __future__ import annotations

from pathlib import Path

from ml.contract_compiler.differ import diff_catalogs
from ml.contract_compiler.models import (
    ChangeType,
    NormalizedTool,
    ParamType,
    ToolCatalog,
    ToolParameter,
)
from ml.contract_compiler.normalizer import (
    load_openapi_catalog,
    normalize_mcp_tools,
)
from services.sandbox.mcp_tools import (
    commerce_v1_tools,
    incident_v1_tools,
    incident_v2_tools,
)

# ── Normalization ───────────────────────────────────────────


class TestMCPNormalization:
    def test_incident_v1_tools(self) -> None:
        catalog = normalize_mcp_tools(incident_v1_tools(), domain="incident", version="1.0.0")
        assert len(catalog.tools) == 8
        assert catalog.tool_names() == {
            "create_ticket",
            "get_ticket",
            "list_tickets",
            "update_ticket",
            "resolve_ticket",
            "close_ticket",
            "add_comment",
            "list_comments",
        }

    def test_incident_v2_tools(self) -> None:
        catalog = normalize_mcp_tools(incident_v2_tools(), domain="incident", version="2.0.0")
        assert len(catalog.tools) == 9
        assert "create_incident" in catalog.tool_names()
        assert "escalate_incident" in catalog.tool_names()

    def test_commerce_tools(self) -> None:
        catalog = normalize_mcp_tools(commerce_v1_tools(), domain="commerce", version="1.0.0")
        assert len(catalog.tools) == 16

    def test_parameter_extraction(self) -> None:
        catalog = normalize_mcp_tools(incident_v1_tools(), domain="incident", version="1.0.0")
        create = catalog.get_tool("create_ticket")
        assert create is not None
        param_names = {p.name for p in create.parameters}
        assert "title" in param_names
        assert "severity" in param_names
        # Check required
        title_param = next(p for p in create.parameters if p.name == "title")
        assert title_param.required is True
        # Check enum
        sev_param = next(p for p in create.parameters if p.name == "severity")
        assert sev_param.enum_values == ["sev1", "sev2", "sev3"]

    def test_v2_has_team_required(self) -> None:
        catalog = normalize_mcp_tools(incident_v2_tools(), domain="incident", version="2.0.0")
        create = catalog.get_tool("create_incident")
        assert create is not None
        team_param = next(p for p in create.parameters if p.name == "team")
        assert team_param.required is True


class TestOpenAPINormalization:
    def test_load_incident_v1(self) -> None:
        path = Path("packages/api_contracts/openapi/incident_v1_openapi.json")
        if not path.exists():
            return  # skip if specs not exported yet
        catalog = load_openapi_catalog(path)
        assert len(catalog.tools) > 0
        # Should have tools for ticket operations
        names = catalog.tool_names()
        assert any("ticket" in n or "create" in n for n in names)

    def test_load_commerce(self) -> None:
        path = Path("packages/api_contracts/openapi/commerce_v1_openapi.json")
        if not path.exists():
            return
        catalog = load_openapi_catalog(path)
        assert len(catalog.tools) > 0


# ── Diff Engine ─────────────────────────────────────────────


class TestDiffEngine:
    def _make_v1_catalog(self) -> ToolCatalog:
        return normalize_mcp_tools(incident_v1_tools(), domain="incident", version="1.0.0")

    def _make_v2_catalog(self) -> ToolCatalog:
        return normalize_mcp_tools(incident_v2_tools(), domain="incident", version="2.0.0")

    def test_incident_v1_v2_diff(self) -> None:
        """The headline diff: v1 → v2 should detect breaking changes."""
        report = diff_catalogs(self._make_v1_catalog(), self._make_v2_catalog())
        assert report.breaking_count > 0
        # Should detect renames
        renames = [c for c in report.changes if c.change_type == ChangeType.TOOL_RENAMED]
        assert len(renames) > 0
        # create_ticket → create_incident should be detected
        rename_names = {(c.tool_name, c.new_value) for c in renames}
        assert ("create_ticket", "create_incident") in rename_names

    def test_identical_catalogs(self) -> None:
        """Diffing a catalog with itself should produce no changes."""
        v1 = self._make_v1_catalog()
        report = diff_catalogs(v1, v1)
        assert len(report.changes) == 0

    def test_added_tool(self) -> None:
        """New tools are detected as non-breaking additions."""
        old = ToolCatalog(
            domain="test",
            version="1.0",
            tools=[
                NormalizedTool(name="foo", parameters=[]),
            ],
        )
        new = ToolCatalog(
            domain="test",
            version="2.0",
            tools=[
                NormalizedTool(name="foo", parameters=[]),
                NormalizedTool(name="bar", parameters=[]),
            ],
        )
        report = diff_catalogs(old, new)
        added = [c for c in report.changes if c.change_type == ChangeType.TOOL_ADDED]
        assert len(added) == 1
        assert added[0].tool_name == "bar"
        assert not added[0].breaking

    def test_removed_tool(self) -> None:
        """Removed tools are breaking changes."""
        old = ToolCatalog(
            domain="test",
            version="1.0",
            tools=[
                NormalizedTool(name="foo", parameters=[]),
                NormalizedTool(name="bar", parameters=[]),
            ],
        )
        new = ToolCatalog(
            domain="test",
            version="2.0",
            tools=[
                NormalizedTool(name="foo", parameters=[]),
            ],
        )
        report = diff_catalogs(old, new)
        removed = [c for c in report.changes if c.change_type == ChangeType.TOOL_REMOVED]
        assert len(removed) == 1
        assert removed[0].breaking

    def test_added_required_param_is_breaking(self) -> None:
        old = ToolCatalog(
            domain="test",
            version="1.0",
            tools=[
                NormalizedTool(
                    name="foo",
                    parameters=[
                        ToolParameter(name="a", param_type=ParamType.STRING, required=True),
                    ],
                ),
            ],
        )
        new = ToolCatalog(
            domain="test",
            version="2.0",
            tools=[
                NormalizedTool(
                    name="foo",
                    parameters=[
                        ToolParameter(name="a", param_type=ParamType.STRING, required=True),
                        ToolParameter(name="b", param_type=ParamType.STRING, required=True),
                    ],
                ),
            ],
        )
        report = diff_catalogs(old, new)
        param_added = [c for c in report.changes if c.change_type == ChangeType.PARAM_ADDED]
        assert len(param_added) == 1
        assert param_added[0].breaking

    def test_added_optional_param_is_not_breaking(self) -> None:
        old = ToolCatalog(
            domain="test",
            version="1.0",
            tools=[
                NormalizedTool(name="foo", parameters=[]),
            ],
        )
        new = ToolCatalog(
            domain="test",
            version="2.0",
            tools=[
                NormalizedTool(
                    name="foo",
                    parameters=[
                        ToolParameter(name="opt", param_type=ParamType.STRING, required=False),
                    ],
                ),
            ],
        )
        report = diff_catalogs(old, new)
        param_added = [c for c in report.changes if c.change_type == ChangeType.PARAM_ADDED]
        assert len(param_added) == 1
        assert not param_added[0].breaking

    def test_enum_values_removed_is_breaking(self) -> None:
        old = ToolCatalog(
            domain="test",
            version="1.0",
            tools=[
                NormalizedTool(
                    name="foo",
                    parameters=[
                        ToolParameter(
                            name="status", param_type=ParamType.STRING, enum_values=["a", "b", "c"]
                        ),
                    ],
                ),
            ],
        )
        new = ToolCatalog(
            domain="test",
            version="2.0",
            tools=[
                NormalizedTool(
                    name="foo",
                    parameters=[
                        ToolParameter(
                            name="status", param_type=ParamType.STRING, enum_values=["a", "b"]
                        ),
                    ],
                ),
            ],
        )
        report = diff_catalogs(old, new)
        enum_changes = [c for c in report.changes if c.change_type == ChangeType.PARAM_ENUM_CHANGED]
        assert len(enum_changes) == 1
        assert enum_changes[0].breaking

    def test_report_summary(self) -> None:
        report = diff_catalogs(self._make_v1_catalog(), self._make_v2_catalog())
        summary = report.summary()
        assert "Breaking:" in summary
        assert "BREAKING" in summary

    def test_param_type_change_is_breaking(self) -> None:
        old = ToolCatalog(
            domain="test",
            version="1.0",
            tools=[
                NormalizedTool(
                    name="foo",
                    parameters=[
                        ToolParameter(name="count", param_type=ParamType.STRING),
                    ],
                ),
            ],
        )
        new = ToolCatalog(
            domain="test",
            version="2.0",
            tools=[
                NormalizedTool(
                    name="foo",
                    parameters=[
                        ToolParameter(name="count", param_type=ParamType.INTEGER),
                    ],
                ),
            ],
        )
        report = diff_catalogs(old, new)
        type_changes = [c for c in report.changes if c.change_type == ChangeType.PARAM_TYPE_CHANGED]
        assert len(type_changes) == 1
        assert type_changes[0].breaking
