"""Normalize OpenAPI specs and MCP tool definitions into a unified ToolCatalog."""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any

from ml.contract_compiler.models import NormalizedTool, ParamType, ToolCatalog, ToolParameter


def _json_schema_type_to_param_type(schema_type: str) -> ParamType:
    """Map JSON Schema type to ParamType."""
    mapping = {
        "string": ParamType.STRING,
        "integer": ParamType.INTEGER,
        "number": ParamType.NUMBER,
        "boolean": ParamType.BOOLEAN,
        "array": ParamType.ARRAY,
        "object": ParamType.OBJECT,
    }
    return mapping.get(schema_type, ParamType.STRING)


def _extract_params_from_schema(
    schema: dict[str, Any],
    required_names: list[str] | None = None,
) -> list[ToolParameter]:
    """Extract parameters from a JSON Schema properties dict."""
    if required_names is None:
        required_names = schema.get("required", [])
    properties = schema.get("properties", {})
    params = []
    for name, prop in properties.items():
        param_type = _json_schema_type_to_param_type(prop.get("type", "string"))
        params.append(
            ToolParameter(
                name=name,
                param_type=param_type,
                description=prop.get("description", ""),
                required=name in required_names,
                enum_values=prop.get("enum"),
                default=prop.get("default"),
                items_type=prop.get("items", {}).get("type")
                if param_type == ParamType.ARRAY
                else None,
            )
        )
    return params


def normalize_mcp_tools(
    tools: list[dict[str, Any]],
    domain: str = "",
    version: str = "",
) -> ToolCatalog:
    """Normalize a list of MCP tool definitions into a ToolCatalog."""
    normalized = []
    for tool_def in tools:
        schema = tool_def.get("inputSchema", {})
        required = schema.get("required", [])
        params = _extract_params_from_schema(schema, required)
        normalized.append(
            NormalizedTool(
                name=tool_def["name"],
                description=tool_def.get("description", ""),
                parameters=params,
                source="mcp",
                domain=domain,
            )
        )
    return ToolCatalog(domain=domain, version=version, tools=normalized)


def normalize_openapi_spec(
    spec: dict[str, Any],
    domain: str = "",
    version: str = "",
) -> ToolCatalog:
    """Normalize an OpenAPI spec into a ToolCatalog.

    Maps each operation to a tool. Tool name is derived from operationId
    or the path + method.
    """
    normalized = []
    paths = spec.get("paths", {})

    for path, methods in paths.items():
        # Skip control endpoints
        if path.startswith("/_"):
            continue
        for method, operation in methods.items():
            if method not in ("get", "post", "put", "patch", "delete"):
                continue

            # Derive tool name from operationId or path
            op_id = operation.get("operationId", "")
            if not op_id:
                # Generate from path: /api/v1/incidents/tickets/{ticket_id} → get_ticket
                parts = [
                    p
                    for p in path.split("/")
                    if p and not p.startswith("{") and not p.startswith("api")
                ]
                # Remove version prefix
                parts = [p for p in parts if not p.startswith("v")]
                op_id = f"{method}_{'_'.join(parts)}"

            # Extract path parameters
            params: list[ToolParameter] = []
            for param in operation.get("parameters", []):
                schema = param.get("schema", {})
                params.append(
                    ToolParameter(
                        name=param["name"],
                        param_type=_json_schema_type_to_param_type(schema.get("type", "string")),
                        description=param.get("description", ""),
                        required=param.get("required", False),
                        enum_values=schema.get("enum"),
                    )
                )

            # Extract request body schema
            request_body = operation.get("requestBody", {})
            content = request_body.get("content", {})
            json_content = content.get("application/json", {})
            body_schema = json_content.get("schema", {})

            # Resolve $ref if present
            if "$ref" in body_schema:
                ref_path = body_schema["$ref"].lstrip("#/").split("/")
                resolved = spec
                for part in ref_path:
                    resolved = resolved.get(part, {})
                body_schema = resolved

            if body_schema.get("properties"):
                body_params = _extract_params_from_schema(body_schema)
                params.extend(body_params)

            normalized.append(
                NormalizedTool(
                    name=op_id,
                    description=operation.get("summary", operation.get("description", "")),
                    parameters=params,
                    source="openapi",
                    domain=domain,
                )
            )

    return ToolCatalog(domain=domain, version=version, tools=normalized)


def load_openapi_catalog(path: Path, domain: str = "", version: str = "") -> ToolCatalog:
    """Load and normalize an OpenAPI spec from a JSON file."""
    spec = json.loads(path.read_text())
    if not domain:
        domain = path.stem.replace("_openapi", "")
    if not version:
        version = spec.get("info", {}).get("version", "unknown")
    return normalize_openapi_spec(spec, domain=domain, version=version)
