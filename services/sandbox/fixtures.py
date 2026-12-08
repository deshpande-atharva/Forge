"""Seeded fixtures for sandbox domains.

Provides deterministic initial state for both incident-management and commerce domains.
"""

from __future__ import annotations

from services.sandbox.state import StateStore


def seed_incident_v1(store: StateStore) -> None:
    """Seed incident management v1 with 3 tickets."""
    tickets = [
        {
            "id": "TKT-0001",
            "title": "Database connection pool exhausted",
            "severity": "sev1",
            "status": "open",
            "assignee": "alice",
            "created_at": "2026-01-15T10:00:00+00:00",
            "updated_at": "2026-01-15T10:00:00+00:00",
            "comments": [],
        },
        {
            "id": "TKT-0002",
            "title": "Login page CSS broken on mobile",
            "severity": "sev3",
            "status": "in_progress",
            "assignee": "bob",
            "created_at": "2026-01-15T10:01:00+00:00",
            "updated_at": "2026-01-15T10:05:00+00:00",
            "comments": [
                {
                    "id": "CMT-0001",
                    "ticket_id": "TKT-0002",
                    "author": "bob",
                    "body": "Reproduced on iPhone 14. Working on a fix.",
                    "created_at": "2026-01-15T10:05:00+00:00",
                },
            ],
        },
        {
            "id": "TKT-0003",
            "title": "API rate limiter not enforcing burst limits",
            "severity": "sev2",
            "status": "open",
            "assignee": None,
            "created_at": "2026-01-15T10:02:00+00:00",
            "updated_at": "2026-01-15T10:02:00+00:00",
            "comments": [],
        },
    ]
    for t in tickets:
        store.put("tickets", t["id"], t)
    store._counter = 3
    store.save_fixtures()
    store.clear_diffs()


def seed_incident_v2(store: StateStore) -> None:
    """Seed incident management v2 with 3 incidents."""
    incidents = [
        {
            "id": "INC-0001",
            "title": "Database connection pool exhausted",
            "priority": "P1",
            "team": "platform",
            "status": "detected",
            "assignee": "alice",
            "created_at": "2026-01-15T10:00:00+00:00",
            "updated_at": "2026-01-15T10:00:00+00:00",
            "timeline": [],
            "tags": ["database", "critical"],
        },
        {
            "id": "INC-0002",
            "title": "Login page CSS broken on mobile",
            "priority": "P3",
            "team": "frontend",
            "status": "investigating",
            "assignee": "bob",
            "created_at": "2026-01-15T10:01:00+00:00",
            "updated_at": "2026-01-15T10:05:00+00:00",
            "timeline": [
                {
                    "id": "TL-0001",
                    "incident_id": "INC-0002",
                    "author": "bob",
                    "message": "Reproduced on iPhone 14. Working on a fix.",
                    "entry_type": "comment",
                    "created_at": "2026-01-15T10:05:00+00:00",
                },
            ],
            "tags": ["frontend", "mobile"],
        },
        {
            "id": "INC-0003",
            "title": "API rate limiter not enforcing burst limits",
            "priority": "P2",
            "team": "platform",
            "status": "detected",
            "assignee": None,
            "created_at": "2026-01-15T10:02:00+00:00",
            "updated_at": "2026-01-15T10:02:00+00:00",
            "timeline": [],
            "tags": ["api", "rate-limiting"],
        },
    ]
    for inc in incidents:
        store.put("incidents", inc["id"], inc)
    store._counter = 3
    store.save_fixtures()
    store.clear_diffs()


def seed_commerce(store: StateStore) -> None:
    """Seed commerce domain with products, customers, and one order."""
    products = [
        {
            "id": "PRD-0001",
            "name": "Wireless Keyboard",
            "category": "electronics",
            "price": 59.99,
            "stock": 150,
            "description": "Bluetooth mechanical keyboard",
        },
        {
            "id": "PRD-0002",
            "name": "Running Shoes",
            "category": "sports",
            "price": 89.99,
            "stock": 75,
            "description": "Lightweight trail runners",
        },
        {
            "id": "PRD-0003",
            "name": "Python Cookbook",
            "category": "books",
            "price": 44.99,
            "stock": 200,
            "description": "Recipes for mastering Python",
        },
        {
            "id": "PRD-0004",
            "name": "Cotton T-Shirt",
            "category": "clothing",
            "price": 19.99,
            "stock": 300,
            "description": "Plain white cotton tee",
        },
    ]
    customers = [
        {
            "id": "CST-0001",
            "name": "Jane Smith",
            "email": "jane@example.com",
            "tier": "premium",
            "created_at": "2025-06-01T00:00:00+00:00",
        },
        {
            "id": "CST-0002",
            "name": "John Doe",
            "email": "john@example.com",
            "tier": "standard",
            "created_at": "2025-09-15T00:00:00+00:00",
        },
    ]
    orders = [
        {
            "id": "ORD-0001",
            "customer_id": "CST-0001",
            "items": [{"product_id": "PRD-0001", "quantity": 1}],
            "status": "confirmed",
            "total": 59.99,
            "created_at": "2026-01-10T14:00:00+00:00",
            "updated_at": "2026-01-10T14:30:00+00:00",
            "shipping_address": "123 Main St, Springfield",
        },
    ]
    for p in products:
        store.put("products", p["id"], p)
    for c in customers:
        store.put("customers", c["id"], c)
    for o in orders:
        store.put("orders", o["id"], o)
    store._counter = 7  # 4 products + 2 customers + 1 order
    store.save_fixtures()
    store.clear_diffs()
