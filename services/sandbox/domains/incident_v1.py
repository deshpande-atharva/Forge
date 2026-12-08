"""Incident Management API v1 — ticket-based.

Endpoints: create_ticket, get_ticket, list_tickets, update_ticket,
           add_comment, list_comments, resolve_ticket, close_ticket.
"""

from __future__ import annotations

from fastapi import APIRouter, HTTPException

from services.sandbox.models import (
    AddCommentV1,
    CreateTicketV1,
    TicketStatusV1,
    UpdateTicketV1,
)
from services.sandbox.state import StateStore

router = APIRouter(prefix="/api/v1/incidents", tags=["incidents-v1"])

# Module-level store; set by app factory
store = StateStore()


@router.post("/tickets", status_code=201)
def create_ticket(body: CreateTicketV1) -> dict:
    """Create a new ticket."""
    tid = store.next_id("TKT-")
    ts = store.next_timestamp()
    ticket = {
        "id": tid,
        "title": body.title,
        "severity": body.severity.value,
        "status": "open",
        "assignee": body.assignee,
        "created_at": ts,
        "updated_at": ts,
        "comments": [],
    }
    store.put("tickets", tid, ticket)
    return ticket


@router.get("/tickets")
def list_tickets(
    status: TicketStatusV1 | None = None,
    severity: str | None = None,
    assignee: str | None = None,
) -> list[dict]:
    """List all tickets with optional filters."""
    tickets = store.list_all("tickets")
    if status:
        tickets = [t for t in tickets if t["status"] == status.value]
    if severity:
        tickets = [t for t in tickets if t["severity"] == severity]
    if assignee:
        tickets = [t for t in tickets if t.get("assignee") == assignee]
    return tickets


@router.get("/tickets/{ticket_id}")
def get_ticket(ticket_id: str) -> dict:
    """Get a single ticket by ID."""
    ticket = store.get("tickets", ticket_id)
    if not ticket:
        raise HTTPException(status_code=404, detail=f"Ticket {ticket_id} not found")
    return ticket


@router.patch("/tickets/{ticket_id}")
def update_ticket(ticket_id: str, body: UpdateTicketV1) -> dict:
    """Update ticket fields."""
    ticket = store.get("tickets", ticket_id)
    if not ticket:
        raise HTTPException(status_code=404, detail=f"Ticket {ticket_id} not found")
    updates = body.model_dump(exclude_none=True)
    for k, v in updates.items():
        ticket[k] = v.value if hasattr(v, "value") else v
    ticket["updated_at"] = store.next_timestamp()
    store.put("tickets", ticket_id, ticket)
    return ticket


@router.post("/tickets/{ticket_id}/resolve")
def resolve_ticket(ticket_id: str) -> dict:
    """Resolve a ticket (shortcut for status update)."""
    ticket = store.get("tickets", ticket_id)
    if not ticket:
        raise HTTPException(status_code=404, detail=f"Ticket {ticket_id} not found")
    if ticket["status"] == "closed":
        raise HTTPException(status_code=400, detail="Cannot resolve a closed ticket")
    ticket["status"] = "resolved"
    ticket["updated_at"] = store.next_timestamp()
    store.put("tickets", ticket_id, ticket)
    return ticket


@router.post("/tickets/{ticket_id}/close")
def close_ticket(ticket_id: str) -> dict:
    """Close a ticket."""
    ticket = store.get("tickets", ticket_id)
    if not ticket:
        raise HTTPException(status_code=404, detail=f"Ticket {ticket_id} not found")
    ticket["status"] = "closed"
    ticket["updated_at"] = store.next_timestamp()
    store.put("tickets", ticket_id, ticket)
    return ticket


@router.post("/tickets/{ticket_id}/comments", status_code=201)
def add_comment(ticket_id: str, body: AddCommentV1) -> dict:
    """Add a comment to a ticket."""
    ticket = store.get("tickets", ticket_id)
    if not ticket:
        raise HTTPException(status_code=404, detail=f"Ticket {ticket_id} not found")
    cid = store.next_id("CMT-")
    comment = {
        "id": cid,
        "ticket_id": ticket_id,
        "author": body.author,
        "body": body.body,
        "created_at": store.next_timestamp(),
    }
    ticket["comments"].append(comment)
    store.put("tickets", ticket_id, ticket)
    return comment


@router.get("/tickets/{ticket_id}/comments")
def list_comments(ticket_id: str) -> list[dict]:
    """List all comments on a ticket."""
    ticket = store.get("tickets", ticket_id)
    if not ticket:
        raise HTTPException(status_code=404, detail=f"Ticket {ticket_id} not found")
    return ticket["comments"]
