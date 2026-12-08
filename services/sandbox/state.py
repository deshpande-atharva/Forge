"""Deterministic in-memory state for sandbox domains.

Each domain gets its own StateStore instance. State is seeded from fixtures,
and reset() restores to initial state. All mutations are tracked as diffs.
"""

from __future__ import annotations

import copy
from datetime import datetime
from typing import Any

from pydantic import BaseModel

from services.sandbox.models import StateDiff


class StateStore:
    """In-memory key-value store with change tracking."""

    def __init__(self) -> None:
        self._data: dict[str, dict[str, Any]] = {}
        self._fixtures: dict[str, dict[str, Any]] = {}
        self._diffs: list[StateDiff] = []
        self._counter: int = 0
        self._time_base: str = "2026-01-15T10:00:00Z"
        self._time_step: int = 0

    def next_id(self, prefix: str = "") -> str:
        """Generate a deterministic sequential ID."""
        self._counter += 1
        return f"{prefix}{self._counter:04d}"

    def next_timestamp(self) -> str:
        """Generate a deterministic incrementing timestamp."""
        self._time_step += 1
        # Add minutes to base time
        base = datetime.fromisoformat(self._time_base.replace("Z", "+00:00"))
        ts = base.replace(minute=self._time_step % 60, hour=10 + self._time_step // 60)
        return ts.isoformat()

    def collection(self, name: str) -> dict[str, Any]:
        """Get or create a named collection."""
        if name not in self._data:
            self._data[name] = {}
        return self._data[name]

    def put(self, collection: str, key: str, value: BaseModel | dict[str, Any]) -> None:
        """Insert or update a record, tracking the diff."""
        coll = self.collection(collection)
        before = copy.deepcopy(coll.get(key))
        data = value.model_dump() if isinstance(value, BaseModel) else value
        coll[key] = data
        self._diffs.append(
            StateDiff(
                entity_type=collection,
                entity_id=key,
                action="updated" if before else "created",
                before=before,
                after=copy.deepcopy(data),
            )
        )

    def get(self, collection: str, key: str) -> dict[str, Any] | None:
        """Get a record by key."""
        return self.collection(collection).get(key)

    def list_all(self, collection: str) -> list[dict[str, Any]]:
        """List all records in a collection."""
        return list(self.collection(collection).values())

    def delete(self, collection: str, key: str) -> dict[str, Any] | None:
        """Delete a record, tracking the diff."""
        coll = self.collection(collection)
        before = coll.pop(key, None)
        if before:
            self._diffs.append(
                StateDiff(
                    entity_type=collection,
                    entity_id=key,
                    action="deleted",
                    before=before,
                    after=None,
                )
            )
        return before

    def get_diffs(self) -> list[StateDiff]:
        """Return all diffs since last reset or clear."""
        return list(self._diffs)

    def clear_diffs(self) -> None:
        """Clear diff history without touching data."""
        self._diffs.clear()

    def save_fixtures(self) -> None:
        """Snapshot current state as fixtures for reset."""
        self._fixtures = copy.deepcopy(self._data)

    def reset(self) -> None:
        """Restore to fixture state."""
        self._data = copy.deepcopy(self._fixtures)
        self._diffs.clear()
        self._counter = (
            len(self._fixtures.get("tickets", {}))
            + len(self._fixtures.get("incidents", {}))
            + len(self._fixtures.get("products", {}))
            + len(self._fixtures.get("orders", {}))
            + len(self._fixtures.get("customers", {}))
        )
        self._time_step = 0
