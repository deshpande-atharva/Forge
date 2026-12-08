"""Tests for sandbox environments — incident v1, v2, and commerce."""

from __future__ import annotations

from fastapi.testclient import TestClient

from services.sandbox.app import create_commerce_app, create_incident_v1_app, create_incident_v2_app

# ── Incident V1 ────────────────────────────────────────────


class TestIncidentV1:
    def setup_method(self) -> None:
        self.app = create_incident_v1_app()
        self.client = TestClient(self.app)

    def test_list_fixtures(self) -> None:
        resp = self.client.get("/api/v1/incidents/tickets")
        assert resp.status_code == 200
        tickets = resp.json()
        assert len(tickets) == 3

    def test_get_ticket(self) -> None:
        resp = self.client.get("/api/v1/incidents/tickets/TKT-0001")
        assert resp.status_code == 200
        assert resp.json()["severity"] == "sev1"

    def test_get_ticket_not_found(self) -> None:
        resp = self.client.get("/api/v1/incidents/tickets/TKT-9999")
        assert resp.status_code == 404

    def test_create_ticket(self) -> None:
        resp = self.client.post(
            "/api/v1/incidents/tickets",
            json={
                "title": "New issue",
                "severity": "sev2",
            },
        )
        assert resp.status_code == 201
        data = resp.json()
        assert data["id"].startswith("TKT-")
        assert data["status"] == "open"

    def test_update_ticket(self) -> None:
        resp = self.client.patch(
            "/api/v1/incidents/tickets/TKT-0001",
            json={
                "assignee": "charlie",
            },
        )
        assert resp.status_code == 200
        assert resp.json()["assignee"] == "charlie"

    def test_resolve_ticket(self) -> None:
        resp = self.client.post("/api/v1/incidents/tickets/TKT-0001/resolve")
        assert resp.status_code == 200
        assert resp.json()["status"] == "resolved"

    def test_close_ticket(self) -> None:
        resp = self.client.post("/api/v1/incidents/tickets/TKT-0001/close")
        assert resp.status_code == 200
        assert resp.json()["status"] == "closed"

    def test_add_comment(self) -> None:
        resp = self.client.post(
            "/api/v1/incidents/tickets/TKT-0001/comments",
            json={
                "author": "alice",
                "body": "Looking into it",
            },
        )
        assert resp.status_code == 201
        assert resp.json()["author"] == "alice"

    def test_list_comments(self) -> None:
        # TKT-0002 has one fixture comment
        resp = self.client.get("/api/v1/incidents/tickets/TKT-0002/comments")
        assert resp.status_code == 200
        assert len(resp.json()) == 1

    def test_filter_by_status(self) -> None:
        resp = self.client.get("/api/v1/incidents/tickets?status=open")
        assert all(t["status"] == "open" for t in resp.json())

    def test_reset(self) -> None:
        self.client.post(
            "/api/v1/incidents/tickets",
            json={
                "title": "Temp",
                "severity": "sev3",
            },
        )
        self.client.post("/_reset")
        resp = self.client.get("/api/v1/incidents/tickets")
        assert len(resp.json()) == 3

    def test_state_diff(self) -> None:
        self.client.post(
            "/api/v1/incidents/tickets",
            json={
                "title": "Tracked",
                "severity": "sev1",
            },
        )
        resp = self.client.get("/_state_diff")
        diffs = resp.json()
        assert len(diffs) >= 1
        assert diffs[-1]["action"] == "created"


# ── Incident V2 ────────────────────────────────────────────


class TestIncidentV2:
    def setup_method(self) -> None:
        self.app = create_incident_v2_app()
        self.client = TestClient(self.app)

    def test_list_fixtures(self) -> None:
        resp = self.client.get("/api/v2/incidents/incidents")
        assert resp.status_code == 200
        assert len(resp.json()) == 3

    def test_create_incident(self) -> None:
        resp = self.client.post(
            "/api/v2/incidents/incidents",
            json={
                "title": "New incident",
                "priority": "P2",
                "team": "backend",
            },
        )
        assert resp.status_code == 201
        data = resp.json()
        assert data["team"] == "backend"
        assert data["priority"] == "P2"
        assert data["status"] == "detected"

    def test_escalate(self) -> None:
        resp = self.client.post(
            "/api/v2/incidents/incidents/INC-0001/escalate?target_team=sre",
        )
        assert resp.status_code == 200
        data = resp.json()
        assert data["team"] == "sre"
        assert any(e["entry_type"] == "escalation" for e in data["timeline"])

    def test_resolve_and_postmortem(self) -> None:
        self.client.post("/api/v2/incidents/incidents/INC-0001/resolve")
        resp = self.client.post("/api/v2/incidents/incidents/INC-0001/postmortem")
        assert resp.status_code == 200
        assert resp.json()["status"] == "postmortem"

    def test_add_timeline_entry(self) -> None:
        resp = self.client.post(
            "/api/v2/incidents/incidents/INC-0001/timeline",
            json={
                "author": "alice",
                "message": "Investigating root cause",
            },
        )
        assert resp.status_code == 201
        assert resp.json()["entry_type"] == "comment"

    def test_filter_by_team(self) -> None:
        resp = self.client.get("/api/v2/incidents/incidents?team=platform")
        data = resp.json()
        assert len(data) == 2
        assert all(i["team"] == "platform" for i in data)

    def test_filter_by_tag(self) -> None:
        resp = self.client.get("/api/v2/incidents/incidents?tag=database")
        data = resp.json()
        assert len(data) == 1

    def test_reset(self) -> None:
        self.client.post(
            "/api/v2/incidents/incidents",
            json={
                "title": "Temp",
                "priority": "P4",
                "team": "test",
            },
        )
        self.client.post("/_reset")
        resp = self.client.get("/api/v2/incidents/incidents")
        assert len(resp.json()) == 3


# ── Commerce ───────────────────────────────────────────────


class TestCommerce:
    def setup_method(self) -> None:
        self.app = create_commerce_app()
        self.client = TestClient(self.app)

    def test_list_products(self) -> None:
        resp = self.client.get("/api/v1/commerce/products")
        assert resp.status_code == 200
        assert len(resp.json()) == 4

    def test_get_product(self) -> None:
        resp = self.client.get("/api/v1/commerce/products/PRD-0001")
        assert resp.status_code == 200
        assert resp.json()["name"] == "Wireless Keyboard"

    def test_create_product(self) -> None:
        resp = self.client.post(
            "/api/v1/commerce/products",
            json={
                "name": "Desk Lamp",
                "category": "home",
                "price": 29.99,
                "stock": 50,
            },
        )
        assert resp.status_code == 201
        assert resp.json()["category"] == "home"

    def test_update_product(self) -> None:
        resp = self.client.patch(
            "/api/v1/commerce/products/PRD-0001",
            json={
                "price": 49.99,
            },
        )
        assert resp.status_code == 200
        assert resp.json()["price"] == 49.99

    def test_check_stock(self) -> None:
        resp = self.client.get("/api/v1/commerce/products/PRD-0001/stock")
        assert resp.json()["in_stock"] is True

    def test_search_products(self) -> None:
        resp = self.client.get("/api/v1/commerce/products/search/?q=keyboard")
        assert len(resp.json()) == 1

    def test_filter_products_by_category(self) -> None:
        resp = self.client.get("/api/v1/commerce/products?category=electronics")
        assert all(p["category"] == "electronics" for p in resp.json())

    def test_create_customer(self) -> None:
        resp = self.client.post(
            "/api/v1/commerce/customers",
            json={
                "name": "Alice",
                "email": "alice@test.com",
            },
        )
        assert resp.status_code == 201
        assert resp.json()["tier"] == "standard"

    def test_list_customers(self) -> None:
        resp = self.client.get("/api/v1/commerce/customers")
        assert len(resp.json()) == 2

    def test_create_order(self) -> None:
        resp = self.client.post(
            "/api/v1/commerce/orders",
            json={
                "customer_id": "CST-0001",
                "items": [{"product_id": "PRD-0003", "quantity": 2}],
                "shipping_address": "456 Oak Ave",
            },
        )
        assert resp.status_code == 201
        data = resp.json()
        assert data["total"] == 89.98
        assert data["status"] == "pending"
        # Stock decremented
        stock = self.client.get("/api/v1/commerce/products/PRD-0003/stock").json()
        assert stock["stock"] == 198

    def test_order_insufficient_stock(self) -> None:
        resp = self.client.post(
            "/api/v1/commerce/orders",
            json={
                "customer_id": "CST-0001",
                "items": [{"product_id": "PRD-0001", "quantity": 9999}],
            },
        )
        assert resp.status_code == 400

    def test_order_lifecycle(self) -> None:
        # Create → confirm → ship → deliver
        create = self.client.post(
            "/api/v1/commerce/orders",
            json={
                "customer_id": "CST-0002",
                "items": [{"product_id": "PRD-0004", "quantity": 1}],
            },
        )
        oid = create.json()["id"]
        assert self.client.post(f"/api/v1/commerce/orders/{oid}/confirm").status_code == 200
        assert self.client.post(f"/api/v1/commerce/orders/{oid}/ship").status_code == 200
        assert self.client.post(f"/api/v1/commerce/orders/{oid}/deliver").status_code == 200
        final = self.client.get(f"/api/v1/commerce/orders/{oid}").json()
        assert final["status"] == "delivered"

    def test_cancel_order_restores_stock(self) -> None:
        stock_before = self.client.get("/api/v1/commerce/products/PRD-0002/stock").json()["stock"]
        create = self.client.post(
            "/api/v1/commerce/orders",
            json={
                "customer_id": "CST-0001",
                "items": [{"product_id": "PRD-0002", "quantity": 3}],
            },
        )
        oid = create.json()["id"]
        self.client.post(f"/api/v1/commerce/orders/{oid}/cancel")
        stock_after = self.client.get("/api/v1/commerce/products/PRD-0002/stock").json()["stock"]
        assert stock_after == stock_before

    def test_reset(self) -> None:
        self.client.post(
            "/api/v1/commerce/products",
            json={
                "name": "Temp",
                "category": "books",
                "price": 1.0,
                "stock": 1,
            },
        )
        self.client.post("/_reset")
        resp = self.client.get("/api/v1/commerce/products")
        assert len(resp.json()) == 4

    def test_state_diff(self) -> None:
        self.client.post(
            "/api/v1/commerce/products",
            json={
                "name": "Tracked",
                "category": "home",
                "price": 10.0,
                "stock": 5,
            },
        )
        diffs = self.client.get("/_state_diff").json()
        assert any(d["action"] == "created" for d in diffs)

    def test_full_state(self) -> None:
        resp = self.client.get("/_state")
        state = resp.json()
        assert "products" in state
        assert "customers" in state
