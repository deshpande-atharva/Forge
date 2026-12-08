"""MCP tool definitions for sandbox domains.

Exports tool catalogs in the Model Context Protocol format for each domain version.
"""

from __future__ import annotations

from typing import Any


def incident_v1_tools() -> list[dict[str, Any]]:
    """MCP tool definitions for incident management v1."""
    return [
        {
            "name": "create_ticket",
            "description": "Create a new incident ticket",
            "inputSchema": {
                "type": "object",
                "properties": {
                    "title": {"type": "string", "description": "Ticket title"},
                    "severity": {
                        "type": "string",
                        "enum": ["sev1", "sev2", "sev3"],
                        "description": "Severity level",
                    },
                    "assignee": {
                        "type": "string",
                        "description": "Username to assign to (optional)",
                    },
                },
                "required": ["title", "severity"],
            },
        },
        {
            "name": "get_ticket",
            "description": "Get a ticket by its ID",
            "inputSchema": {
                "type": "object",
                "properties": {
                    "ticket_id": {"type": "string", "description": "Ticket ID (e.g. TKT-0001)"},
                },
                "required": ["ticket_id"],
            },
        },
        {
            "name": "list_tickets",
            "description": "List all tickets with optional filters",
            "inputSchema": {
                "type": "object",
                "properties": {
                    "status": {
                        "type": "string",
                        "enum": ["open", "in_progress", "resolved", "closed"],
                    },
                    "severity": {"type": "string", "enum": ["sev1", "sev2", "sev3"]},
                    "assignee": {"type": "string"},
                },
            },
        },
        {
            "name": "update_ticket",
            "description": "Update fields on an existing ticket",
            "inputSchema": {
                "type": "object",
                "properties": {
                    "ticket_id": {"type": "string"},
                    "title": {"type": "string"},
                    "severity": {"type": "string", "enum": ["sev1", "sev2", "sev3"]},
                    "status": {
                        "type": "string",
                        "enum": ["open", "in_progress", "resolved", "closed"],
                    },
                    "assignee": {"type": "string"},
                },
                "required": ["ticket_id"],
            },
        },
        {
            "name": "resolve_ticket",
            "description": "Resolve a ticket",
            "inputSchema": {
                "type": "object",
                "properties": {
                    "ticket_id": {"type": "string"},
                },
                "required": ["ticket_id"],
            },
        },
        {
            "name": "close_ticket",
            "description": "Close a ticket",
            "inputSchema": {
                "type": "object",
                "properties": {
                    "ticket_id": {"type": "string"},
                },
                "required": ["ticket_id"],
            },
        },
        {
            "name": "add_comment",
            "description": "Add a comment to a ticket",
            "inputSchema": {
                "type": "object",
                "properties": {
                    "ticket_id": {"type": "string"},
                    "author": {"type": "string"},
                    "body": {"type": "string", "description": "Comment text"},
                },
                "required": ["ticket_id", "author", "body"],
            },
        },
        {
            "name": "list_comments",
            "description": "List all comments on a ticket",
            "inputSchema": {
                "type": "object",
                "properties": {
                    "ticket_id": {"type": "string"},
                },
                "required": ["ticket_id"],
            },
        },
    ]


def incident_v2_tools() -> list[dict[str, Any]]:
    """MCP tool definitions for incident management v2."""
    return [
        {
            "name": "create_incident",
            "description": "Create a new incident with priority and team assignment",
            "inputSchema": {
                "type": "object",
                "properties": {
                    "title": {"type": "string", "description": "Incident title"},
                    "priority": {
                        "type": "string",
                        "enum": ["P1", "P2", "P3", "P4"],
                        "description": "Priority level",
                    },
                    "team": {"type": "string", "description": "Responsible team (required)"},
                    "assignee": {"type": "string"},
                    "tags": {
                        "type": "array",
                        "items": {"type": "string"},
                        "description": "Tags for categorization",
                    },
                },
                "required": ["title", "priority", "team"],
            },
        },
        {
            "name": "get_incident",
            "description": "Get an incident by its ID",
            "inputSchema": {
                "type": "object",
                "properties": {
                    "incident_id": {"type": "string"},
                },
                "required": ["incident_id"],
            },
        },
        {
            "name": "list_incidents",
            "description": "List incidents with optional filters",
            "inputSchema": {
                "type": "object",
                "properties": {
                    "status": {
                        "type": "string",
                        "enum": [
                            "detected",
                            "investigating",
                            "mitigating",
                            "resolved",
                            "postmortem",
                        ],
                    },
                    "priority": {"type": "string", "enum": ["P1", "P2", "P3", "P4"]},
                    "team": {"type": "string"},
                    "assignee": {"type": "string"},
                    "tag": {"type": "string"},
                },
            },
        },
        {
            "name": "update_incident",
            "description": "Update fields on an existing incident",
            "inputSchema": {
                "type": "object",
                "properties": {
                    "incident_id": {"type": "string"},
                    "title": {"type": "string"},
                    "priority": {"type": "string", "enum": ["P1", "P2", "P3", "P4"]},
                    "team": {"type": "string"},
                    "status": {
                        "type": "string",
                        "enum": [
                            "detected",
                            "investigating",
                            "mitigating",
                            "resolved",
                            "postmortem",
                        ],
                    },
                    "assignee": {"type": "string"},
                    "tags": {"type": "array", "items": {"type": "string"}},
                },
                "required": ["incident_id"],
            },
        },
        {
            "name": "escalate_incident",
            "description": "Escalate an incident to another team",
            "inputSchema": {
                "type": "object",
                "properties": {
                    "incident_id": {"type": "string"},
                    "target_team": {"type": "string", "description": "Team to escalate to"},
                },
                "required": ["incident_id", "target_team"],
            },
        },
        {
            "name": "resolve_incident",
            "description": "Resolve an incident",
            "inputSchema": {
                "type": "object",
                "properties": {
                    "incident_id": {"type": "string"},
                },
                "required": ["incident_id"],
            },
        },
        {
            "name": "start_postmortem",
            "description": "Start a postmortem for a resolved incident",
            "inputSchema": {
                "type": "object",
                "properties": {
                    "incident_id": {"type": "string"},
                },
                "required": ["incident_id"],
            },
        },
        {
            "name": "add_timeline_entry",
            "description": "Add a timeline entry to an incident",
            "inputSchema": {
                "type": "object",
                "properties": {
                    "incident_id": {"type": "string"},
                    "author": {"type": "string"},
                    "message": {"type": "string"},
                    "entry_type": {
                        "type": "string",
                        "enum": ["comment", "status_change", "escalation"],
                        "default": "comment",
                    },
                },
                "required": ["incident_id", "author", "message"],
            },
        },
        {
            "name": "list_timeline",
            "description": "List timeline entries for an incident",
            "inputSchema": {
                "type": "object",
                "properties": {
                    "incident_id": {"type": "string"},
                },
                "required": ["incident_id"],
            },
        },
    ]


def commerce_v1_tools() -> list[dict[str, Any]]:
    """MCP tool definitions for commerce domain."""
    return [
        {
            "name": "create_product",
            "description": "Create a new product in the catalog",
            "inputSchema": {
                "type": "object",
                "properties": {
                    "name": {"type": "string"},
                    "category": {
                        "type": "string",
                        "enum": ["electronics", "clothing", "books", "home", "sports"],
                    },
                    "price": {"type": "number", "description": "Price in dollars"},
                    "stock": {"type": "integer", "description": "Initial stock quantity"},
                    "description": {"type": "string"},
                },
                "required": ["name", "category", "price", "stock"],
            },
        },
        {
            "name": "get_product",
            "description": "Get a product by ID",
            "inputSchema": {
                "type": "object",
                "properties": {"product_id": {"type": "string"}},
                "required": ["product_id"],
            },
        },
        {
            "name": "list_products",
            "description": "List products with optional filters",
            "inputSchema": {
                "type": "object",
                "properties": {
                    "category": {
                        "type": "string",
                        "enum": ["electronics", "clothing", "books", "home", "sports"],
                    },
                    "min_price": {"type": "number"},
                    "max_price": {"type": "number"},
                    "in_stock": {"type": "boolean"},
                },
            },
        },
        {
            "name": "update_product",
            "description": "Update a product's fields",
            "inputSchema": {
                "type": "object",
                "properties": {
                    "product_id": {"type": "string"},
                    "name": {"type": "string"},
                    "price": {"type": "number"},
                    "stock": {"type": "integer"},
                    "description": {"type": "string"},
                },
                "required": ["product_id"],
            },
        },
        {
            "name": "check_stock",
            "description": "Check stock availability for a product",
            "inputSchema": {
                "type": "object",
                "properties": {"product_id": {"type": "string"}},
                "required": ["product_id"],
            },
        },
        {
            "name": "search_products",
            "description": "Search products by name or description",
            "inputSchema": {
                "type": "object",
                "properties": {"q": {"type": "string", "description": "Search query"}},
                "required": ["q"],
            },
        },
        {
            "name": "create_customer",
            "description": "Create a new customer",
            "inputSchema": {
                "type": "object",
                "properties": {
                    "name": {"type": "string"},
                    "email": {"type": "string", "format": "email"},
                    "tier": {
                        "type": "string",
                        "enum": ["standard", "premium", "vip"],
                        "default": "standard",
                    },
                },
                "required": ["name", "email"],
            },
        },
        {
            "name": "get_customer",
            "description": "Get customer by ID",
            "inputSchema": {
                "type": "object",
                "properties": {"customer_id": {"type": "string"}},
                "required": ["customer_id"],
            },
        },
        {
            "name": "list_customers",
            "description": "List customers with optional tier filter",
            "inputSchema": {
                "type": "object",
                "properties": {
                    "tier": {"type": "string", "enum": ["standard", "premium", "vip"]},
                },
            },
        },
        {
            "name": "create_order",
            "description": "Create a new order. Validates stock and decrements it.",
            "inputSchema": {
                "type": "object",
                "properties": {
                    "customer_id": {"type": "string"},
                    "items": {
                        "type": "array",
                        "items": {
                            "type": "object",
                            "properties": {
                                "product_id": {"type": "string"},
                                "quantity": {"type": "integer", "minimum": 1},
                            },
                            "required": ["product_id", "quantity"],
                        },
                    },
                    "shipping_address": {"type": "string"},
                },
                "required": ["customer_id", "items"],
            },
        },
        {
            "name": "get_order",
            "description": "Get order by ID",
            "inputSchema": {
                "type": "object",
                "properties": {"order_id": {"type": "string"}},
                "required": ["order_id"],
            },
        },
        {
            "name": "list_orders",
            "description": "List orders with optional filters",
            "inputSchema": {
                "type": "object",
                "properties": {
                    "customer_id": {"type": "string"},
                    "status": {
                        "type": "string",
                        "enum": [
                            "pending",
                            "confirmed",
                            "shipped",
                            "delivered",
                            "cancelled",
                            "refunded",
                        ],
                    },
                },
            },
        },
        {
            "name": "cancel_order",
            "description": "Cancel an order and restore stock",
            "inputSchema": {
                "type": "object",
                "properties": {"order_id": {"type": "string"}},
                "required": ["order_id"],
            },
        },
        {
            "name": "confirm_order",
            "description": "Confirm a pending order",
            "inputSchema": {
                "type": "object",
                "properties": {"order_id": {"type": "string"}},
                "required": ["order_id"],
            },
        },
        {
            "name": "ship_order",
            "description": "Ship a confirmed order",
            "inputSchema": {
                "type": "object",
                "properties": {"order_id": {"type": "string"}},
                "required": ["order_id"],
            },
        },
        {
            "name": "deliver_order",
            "description": "Mark a shipped order as delivered",
            "inputSchema": {
                "type": "object",
                "properties": {"order_id": {"type": "string"}},
                "required": ["order_id"],
            },
        },
    ]
