"""Sandbox executor for evaluating tool call sequences.

Takes a sequence of tool calls and executes them against a fresh sandbox instance,
returning the results and final state diff for comparison against gold labels.
"""

from __future__ import annotations

from typing import Any

from fastapi.testclient import TestClient

from ml.datasets.models import ToolCall, ToolResult
from services.sandbox.app import create_commerce_app, create_incident_v1_app, create_incident_v2_app

# Map from tool name to (HTTP method, URL template, body_fields)
# URL template uses {arg_name} for path params
_INCIDENT_V1_ROUTES: dict[str, tuple[str, str, list[str]]] = {
    "create_ticket": ("POST", "/api/v1/incidents/tickets", ["title", "severity", "assignee"]),
    "get_ticket": ("GET", "/api/v1/incidents/tickets/{ticket_id}", []),
    "list_tickets": ("GET", "/api/v1/incidents/tickets", []),
    "update_ticket": (
        "PATCH",
        "/api/v1/incidents/tickets/{ticket_id}",
        ["title", "severity", "status", "assignee"],
    ),
    "resolve_ticket": ("POST", "/api/v1/incidents/tickets/{ticket_id}/resolve", []),
    "close_ticket": ("POST", "/api/v1/incidents/tickets/{ticket_id}/close", []),
    "add_comment": ("POST", "/api/v1/incidents/tickets/{ticket_id}/comments", ["author", "body"]),
    "list_comments": ("GET", "/api/v1/incidents/tickets/{ticket_id}/comments", []),
}

_INCIDENT_V2_ROUTES: dict[str, tuple[str, str, list[str]]] = {
    "create_incident": (
        "POST",
        "/api/v2/incidents/incidents",
        ["title", "priority", "team", "assignee", "tags"],
    ),
    "get_incident": ("GET", "/api/v2/incidents/incidents/{incident_id}", []),
    "list_incidents": ("GET", "/api/v2/incidents/incidents", []),
    "update_incident": (
        "PATCH",
        "/api/v2/incidents/incidents/{incident_id}",
        ["title", "priority", "team", "status", "assignee", "tags"],
    ),
    "escalate_incident": ("POST", "/api/v2/incidents/incidents/{incident_id}/escalate", []),
    "resolve_incident": ("POST", "/api/v2/incidents/incidents/{incident_id}/resolve", []),
    "start_postmortem": ("POST", "/api/v2/incidents/incidents/{incident_id}/postmortem", []),
    "add_timeline_entry": (
        "POST",
        "/api/v2/incidents/incidents/{incident_id}/timeline",
        ["author", "message", "entry_type"],
    ),
    "list_timeline": ("GET", "/api/v2/incidents/incidents/{incident_id}/timeline", []),
}

_COMMERCE_ROUTES: dict[str, tuple[str, str, list[str]]] = {
    "create_product": (
        "POST",
        "/api/v1/commerce/products",
        ["name", "category", "price", "stock", "description"],
    ),
    "get_product": ("GET", "/api/v1/commerce/products/{product_id}", []),
    "list_products": ("GET", "/api/v1/commerce/products", []),
    "update_product": (
        "PATCH",
        "/api/v1/commerce/products/{product_id}",
        ["name", "price", "stock", "description"],
    ),
    "check_stock": ("GET", "/api/v1/commerce/products/{product_id}/stock", []),
    "search_products": ("GET", "/api/v1/commerce/products/search/", []),
    "create_customer": ("POST", "/api/v1/commerce/customers", ["name", "email", "tier"]),
    "get_customer": ("GET", "/api/v1/commerce/customers/{customer_id}", []),
    "list_customers": ("GET", "/api/v1/commerce/customers", []),
    "create_order": (
        "POST",
        "/api/v1/commerce/orders",
        ["customer_id", "items", "shipping_address"],
    ),
    "get_order": ("GET", "/api/v1/commerce/orders/{order_id}", []),
    "list_orders": ("GET", "/api/v1/commerce/orders", []),
    "cancel_order": ("POST", "/api/v1/commerce/orders/{order_id}/cancel", []),
    "confirm_order": ("POST", "/api/v1/commerce/orders/{order_id}/confirm", []),
    "ship_order": ("POST", "/api/v1/commerce/orders/{order_id}/ship", []),
    "deliver_order": ("POST", "/api/v1/commerce/orders/{order_id}/deliver", []),
}

_DOMAIN_ROUTES = {
    "incident_v1": _INCIDENT_V1_ROUTES,
    "incident_v2": _INCIDENT_V2_ROUTES,
    "commerce": _COMMERCE_ROUTES,
}

_DOMAIN_APPS = {
    "incident_v1": create_incident_v1_app,
    "incident_v2": create_incident_v2_app,
    "commerce": create_commerce_app,
}


def _resolve_url(url_template: str, args: dict[str, Any]) -> tuple[str, dict[str, Any]]:
    """Replace path parameters in URL template, return URL and remaining args."""
    remaining = dict(args)
    url = url_template
    for key in list(remaining.keys()):
        placeholder = f"{{{key}}}"
        if placeholder in url:
            url = url.replace(placeholder, str(remaining.pop(key)))
    return url, remaining


def execute_tool_call(
    client: TestClient,
    domain: str,
    call: ToolCall,
) -> ToolResult:
    """Execute a single tool call against a sandbox."""
    routes = _DOMAIN_ROUTES.get(domain, {})
    # For mixed domain, try all route tables
    if domain == "mixed":
        for d_routes in _DOMAIN_ROUTES.values():
            if call.tool_name in d_routes:
                routes = d_routes
                break

    if call.tool_name not in routes:
        return ToolResult(
            tool_name=call.tool_name,
            success=False,
            error=f"Unknown tool: {call.tool_name}",
        )

    method, url_template, body_fields = routes[call.tool_name]
    url, remaining_args = _resolve_url(url_template, call.arguments)

    try:
        if method == "GET":
            # Remaining args become query params
            resp = client.get(url, params=remaining_args)
        elif method in ("POST", "PATCH", "PUT"):
            # Build body from body_fields, rest as query params
            body = {}
            query = {}
            for k, v in remaining_args.items():
                if k in body_fields:
                    body[k] = v
                else:
                    query[k] = v
            if body:
                resp = client.request(method, url, json=body, params=query)
            elif query:
                resp = client.request(method, url, params=query)
            else:
                resp = client.request(method, url)
        else:
            return ToolResult(
                tool_name=call.tool_name, success=False, error=f"Unsupported method: {method}"
            )

        if resp.status_code < 400:
            return ToolResult(tool_name=call.tool_name, success=True, result=resp.json())
        else:
            return ToolResult(
                tool_name=call.tool_name,
                success=False,
                error=f"HTTP {resp.status_code}: {resp.text}",
            )

    except Exception as e:
        return ToolResult(tool_name=call.tool_name, success=False, error=str(e))


def execute_sequence(
    domain: str,
    calls: list[ToolCall],
) -> tuple[list[ToolResult], list[dict[str, Any]]]:
    """Execute a sequence of tool calls against a fresh sandbox.

    Returns (results, state_diffs).
    """
    # Determine which app to use
    if domain == "mixed":
        # For mixed domain, we need both apps; use incident_v1 + commerce
        # Create apps and merge routes
        app_v1 = create_incident_v1_app()
        app_commerce = create_commerce_app()
        results = []
        for call in calls:
            if call.tool_name in _INCIDENT_V1_ROUTES:
                client = TestClient(app_v1)
                result = execute_tool_call(client, "incident_v1", call)
            else:
                client = TestClient(app_commerce)
                result = execute_tool_call(client, "commerce", call)
            results.append(result)
        # Combine diffs
        diffs_v1 = TestClient(app_v1).get("/_state_diff").json()
        diffs_commerce = TestClient(app_commerce).get("/_state_diff").json()
        return results, diffs_v1 + diffs_commerce

    app_factory = _DOMAIN_APPS.get(domain)
    if not app_factory:
        return [ToolResult(tool_name="", success=False, error=f"Unknown domain: {domain}")], []

    app = app_factory()
    client = TestClient(app)
    client.post("/_reset")  # ensure clean state

    results = []
    for call in calls:
        result = execute_tool_call(client, domain, call)
        results.append(result)

    diffs = client.get("/_state_diff").json()
    return results, diffs
