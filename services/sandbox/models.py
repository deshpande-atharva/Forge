"""Shared Pydantic models for sandbox domains."""

from __future__ import annotations

from enum import Enum
from typing import Any

from pydantic import BaseModel, Field

# ── Incident Management v1 ─────────────────────────────────


class SeverityV1(str, Enum):
    SEV1 = "sev1"
    SEV2 = "sev2"
    SEV3 = "sev3"


class TicketStatusV1(str, Enum):
    OPEN = "open"
    IN_PROGRESS = "in_progress"
    RESOLVED = "resolved"
    CLOSED = "closed"


class TicketV1(BaseModel):
    id: str
    title: str
    severity: SeverityV1
    status: TicketStatusV1 = TicketStatusV1.OPEN
    assignee: str | None = None
    created_at: str = ""
    updated_at: str = ""
    comments: list[CommentV1] = Field(default_factory=list)


class CommentV1(BaseModel):
    id: str
    ticket_id: str
    author: str
    body: str
    created_at: str = ""


class CreateTicketV1(BaseModel):
    title: str
    severity: SeverityV1
    assignee: str | None = None


class UpdateTicketV1(BaseModel):
    title: str | None = None
    severity: SeverityV1 | None = None
    status: TicketStatusV1 | None = None
    assignee: str | None = None


class AddCommentV1(BaseModel):
    author: str
    body: str


# ── Incident Management v2 (breaking changes) ──────────────


class PriorityV2(str, Enum):
    P1 = "P1"
    P2 = "P2"
    P3 = "P3"
    P4 = "P4"


class IncidentStatusV2(str, Enum):
    DETECTED = "detected"
    INVESTIGATING = "investigating"
    MITIGATING = "mitigating"
    RESOLVED = "resolved"
    POSTMORTEM = "postmortem"


class IncidentV2(BaseModel):
    id: str
    title: str
    priority: PriorityV2
    team: str
    status: IncidentStatusV2 = IncidentStatusV2.DETECTED
    assignee: str | None = None
    created_at: str = ""
    updated_at: str = ""
    timeline: list[TimelineEntryV2] = Field(default_factory=list)
    tags: list[str] = Field(default_factory=list)


class TimelineEntryV2(BaseModel):
    id: str
    incident_id: str
    author: str
    message: str
    entry_type: str = "comment"  # comment, status_change, escalation
    created_at: str = ""


class CreateIncidentV2(BaseModel):
    title: str
    priority: PriorityV2
    team: str
    assignee: str | None = None
    tags: list[str] = Field(default_factory=list)


class UpdateIncidentV2(BaseModel):
    title: str | None = None
    priority: PriorityV2 | None = None
    team: str | None = None
    status: IncidentStatusV2 | None = None
    assignee: str | None = None
    tags: list[str] | None = None


class AddTimelineEntryV2(BaseModel):
    author: str
    message: str
    entry_type: str = "comment"


# ── Commerce Domain ─────────────────────────────────────────


class ProductCategory(str, Enum):
    ELECTRONICS = "electronics"
    CLOTHING = "clothing"
    BOOKS = "books"
    HOME = "home"
    SPORTS = "sports"


class OrderStatus(str, Enum):
    PENDING = "pending"
    CONFIRMED = "confirmed"
    SHIPPED = "shipped"
    DELIVERED = "delivered"
    CANCELLED = "cancelled"
    REFUNDED = "refunded"


class Product(BaseModel):
    id: str
    name: str
    category: ProductCategory
    price: float
    stock: int
    description: str = ""


class CreateProduct(BaseModel):
    name: str
    category: ProductCategory
    price: float
    stock: int
    description: str = ""


class UpdateProduct(BaseModel):
    name: str | None = None
    price: float | None = None
    stock: int | None = None
    description: str | None = None


class OrderItem(BaseModel):
    product_id: str
    quantity: int


class Order(BaseModel):
    id: str
    customer_id: str
    items: list[OrderItem]
    status: OrderStatus = OrderStatus.PENDING
    total: float = 0.0
    created_at: str = ""
    updated_at: str = ""
    shipping_address: str = ""


class CreateOrder(BaseModel):
    customer_id: str
    items: list[OrderItem]
    shipping_address: str = ""


class Customer(BaseModel):
    id: str
    name: str
    email: str
    tier: str = "standard"  # standard, premium, vip
    created_at: str = ""


class CreateCustomer(BaseModel):
    name: str
    email: str
    tier: str = "standard"


class StateDiff(BaseModel):
    """Captures what changed in the sandbox state."""

    entity_type: str
    entity_id: str
    action: str  # created, updated, deleted
    before: dict[str, Any] | None = None
    after: dict[str, Any] | None = None


# Forward refs
TicketV1.model_rebuild()
IncidentV2.model_rebuild()
