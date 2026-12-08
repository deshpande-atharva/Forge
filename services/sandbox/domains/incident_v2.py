"""Incident Management API v2 — breaking changes from v1.

Key changes:
- create_ticket → create_incident
- severity (sev1/2/3) → priority (P1/P2/P3/P4) + team (required)
- comments → timeline (with entry_type)
- statuses: open/in_progress/resolved/closed → detected/investigating/mitigating/resolved/postmortem
- tags field added
- escalate_incident added
"""

from __future__ import annotations

from fastapi import APIRouter, HTTPException

from services.sandbox.models import (
    AddTimelineEntryV2,
    CreateIncidentV2,
    IncidentStatusV2,
    PriorityV2,
    UpdateIncidentV2,
)
from services.sandbox.state import StateStore

router = APIRouter(prefix="/api/v2/incidents", tags=["incidents-v2"])

store = StateStore()


@router.post("/incidents", status_code=201)
def create_incident(body: CreateIncidentV2) -> dict:
    """Create a new incident (was create_ticket in v1)."""
    iid = store.next_id("INC-")
    ts = store.next_timestamp()
    incident = {
        "id": iid,
        "title": body.title,
        "priority": body.priority.value,
        "team": body.team,
        "status": "detected",
        "assignee": body.assignee,
        "created_at": ts,
        "updated_at": ts,
        "timeline": [],
        "tags": body.tags,
    }
    store.put("incidents", iid, incident)
    return incident


@router.get("/incidents")
def list_incidents(
    status: IncidentStatusV2 | None = None,
    priority: PriorityV2 | None = None,
    team: str | None = None,
    assignee: str | None = None,
    tag: str | None = None,
) -> list[dict]:
    """List incidents with filters."""
    incidents = store.list_all("incidents")
    if status:
        incidents = [i for i in incidents if i["status"] == status.value]
    if priority:
        incidents = [i for i in incidents if i["priority"] == priority.value]
    if team:
        incidents = [i for i in incidents if i["team"] == team]
    if assignee:
        incidents = [i for i in incidents if i.get("assignee") == assignee]
    if tag:
        incidents = [i for i in incidents if tag in i.get("tags", [])]
    return incidents


@router.get("/incidents/{incident_id}")
def get_incident(incident_id: str) -> dict:
    """Get a single incident."""
    incident = store.get("incidents", incident_id)
    if not incident:
        raise HTTPException(status_code=404, detail=f"Incident {incident_id} not found")
    return incident


@router.patch("/incidents/{incident_id}")
def update_incident(incident_id: str, body: UpdateIncidentV2) -> dict:
    """Update incident fields."""
    incident = store.get("incidents", incident_id)
    if not incident:
        raise HTTPException(status_code=404, detail=f"Incident {incident_id} not found")
    updates = body.model_dump(exclude_none=True)
    for k, v in updates.items():
        incident[k] = v.value if hasattr(v, "value") else v
    incident["updated_at"] = store.next_timestamp()
    store.put("incidents", incident_id, incident)
    return incident


@router.post("/incidents/{incident_id}/escalate")
def escalate_incident(incident_id: str, target_team: str) -> dict:
    """Escalate to another team (new in v2)."""
    incident = store.get("incidents", incident_id)
    if not incident:
        raise HTTPException(status_code=404, detail=f"Incident {incident_id} not found")
    old_team = incident["team"]
    incident["team"] = target_team
    ts = store.next_timestamp()
    incident["updated_at"] = ts
    # Add timeline entry for escalation
    tlid = store.next_id("TL-")
    entry = {
        "id": tlid,
        "incident_id": incident_id,
        "author": "system",
        "message": f"Escalated from {old_team} to {target_team}",
        "entry_type": "escalation",
        "created_at": ts,
    }
    incident["timeline"].append(entry)
    store.put("incidents", incident_id, incident)
    return incident


@router.post("/incidents/{incident_id}/resolve")
def resolve_incident(incident_id: str) -> dict:
    """Resolve an incident."""
    incident = store.get("incidents", incident_id)
    if not incident:
        raise HTTPException(status_code=404, detail=f"Incident {incident_id} not found")
    if incident["status"] == "postmortem":
        raise HTTPException(status_code=400, detail="Incident already in postmortem")
    incident["status"] = "resolved"
    incident["updated_at"] = store.next_timestamp()
    store.put("incidents", incident_id, incident)
    return incident


@router.post("/incidents/{incident_id}/postmortem")
def start_postmortem(incident_id: str) -> dict:
    """Move incident to postmortem status (new in v2)."""
    incident = store.get("incidents", incident_id)
    if not incident:
        raise HTTPException(status_code=404, detail=f"Incident {incident_id} not found")
    if incident["status"] != "resolved":
        raise HTTPException(
            status_code=400, detail="Can only start postmortem on resolved incidents"
        )
    incident["status"] = "postmortem"
    incident["updated_at"] = store.next_timestamp()
    store.put("incidents", incident_id, incident)
    return incident


@router.post("/incidents/{incident_id}/timeline", status_code=201)
def add_timeline_entry(incident_id: str, body: AddTimelineEntryV2) -> dict:
    """Add a timeline entry (was add_comment in v1)."""
    incident = store.get("incidents", incident_id)
    if not incident:
        raise HTTPException(status_code=404, detail=f"Incident {incident_id} not found")
    tlid = store.next_id("TL-")
    entry = {
        "id": tlid,
        "incident_id": incident_id,
        "author": body.author,
        "message": body.message,
        "entry_type": body.entry_type,
        "created_at": store.next_timestamp(),
    }
    incident["timeline"].append(entry)
    store.put("incidents", incident_id, incident)
    return entry


@router.get("/incidents/{incident_id}/timeline")
def list_timeline(incident_id: str) -> list[dict]:
    """List timeline entries."""
    incident = store.get("incidents", incident_id)
    if not incident:
        raise HTTPException(status_code=404, detail=f"Incident {incident_id} not found")
    return incident["timeline"]
