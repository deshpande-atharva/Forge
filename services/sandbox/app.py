"""Sandbox application factory.

Creates FastAPI apps for each domain with deterministic state,
reset endpoints, and state-diff inspection.
"""

from __future__ import annotations

import json
from pathlib import Path

from fastapi import FastAPI

from services.sandbox.domains import commerce, incident_v1, incident_v2
from services.sandbox.fixtures import seed_commerce, seed_incident_v1, seed_incident_v2
from services.sandbox.state import StateStore


def create_incident_v1_app() -> FastAPI:
    """Create incident management v1 sandbox."""
    app = FastAPI(
        title="Incident Management API",
        version="1.0.0",
        description="Ticket-based incident management system (v1)",
    )
    store = StateStore()
    seed_incident_v1(store)
    incident_v1.store = store

    app.include_router(incident_v1.router)
    _add_control_endpoints(app, store)
    return app


def create_incident_v2_app() -> FastAPI:
    """Create incident management v2 sandbox."""
    app = FastAPI(
        title="Incident Management API",
        version="2.0.0",
        description="Priority and team-based incident management system (v2)",
    )
    store = StateStore()
    seed_incident_v2(store)
    incident_v2.store = store

    app.include_router(incident_v2.router)
    _add_control_endpoints(app, store)
    return app


def create_commerce_app() -> FastAPI:
    """Create commerce sandbox."""
    app = FastAPI(
        title="Commerce API",
        version="1.0.0",
        description="Product catalog, customers, and orders",
    )
    store = StateStore()
    seed_commerce(store)
    commerce.store = store

    app.include_router(commerce.router)
    _add_control_endpoints(app, store)
    return app


def _add_control_endpoints(app: FastAPI, store: StateStore) -> None:
    """Add reset and state-diff endpoints to any sandbox app."""

    @app.post("/_reset", tags=["control"])
    def reset() -> dict:
        """Reset sandbox to initial fixture state."""
        store.reset()
        return {"status": "reset"}

    @app.get("/_state_diff", tags=["control"])
    def state_diff() -> list[dict]:
        """Get all state changes since last reset."""
        return [d.model_dump() for d in store.get_diffs()]

    @app.post("/_clear_diffs", tags=["control"])
    def clear_diffs() -> dict:
        """Clear diff history."""
        store.clear_diffs()
        return {"status": "cleared"}

    @app.get("/_state", tags=["control"])
    def full_state() -> dict:
        """Dump full current state (for verification)."""
        return {name: list(coll.values()) for name, coll in store._data.items()}


def export_openapi_specs(output_dir: Path) -> None:
    """Export OpenAPI specs for all sandbox domains."""
    output_dir.mkdir(parents=True, exist_ok=True)
    apps = {
        "incident_v1": create_incident_v1_app(),
        "incident_v2": create_incident_v2_app(),
        "commerce_v1": create_commerce_app(),
    }
    for name, app in apps.items():
        spec = app.openapi()
        path = output_dir / f"{name}_openapi.json"
        path.write_text(json.dumps(spec, indent=2))
