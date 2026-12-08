"""Model registry and promotion gates using MLflow.

Manages adapter lifecycle:
- Register trained adapters with metadata
- Promote through champion/candidate aliases
- Gate promotion on metric thresholds
- Verify adapter integrity with SHA-256 checksums
"""

from __future__ import annotations

import hashlib
import json
import logging
from dataclasses import dataclass
from pathlib import Path
from typing import Any

logger = logging.getLogger(__name__)


@dataclass
class GateResult:
    """Result of running promotion gate checks."""

    promoted: bool
    reason: str
    checks: dict[str, Any]


@dataclass
class AdapterMetadata:
    """Metadata for a registered adapter."""

    adapter_id: str
    run_id: str
    adapter_dir: str
    metrics: dict[str, Any]
    config_hash: str
    dataset_hash: str
    sha256: str
    alias: str = "candidate"  # candidate or champion


def compute_adapter_sha256(adapter_dir: Path) -> str:
    """Compute SHA-256 hash of all safetensors files in the adapter directory."""
    hasher = hashlib.sha256()
    safetensor_files = sorted(adapter_dir.glob("*.safetensors"))
    if not safetensor_files:
        # Fall back to any .bin files
        safetensor_files = sorted(adapter_dir.glob("*.bin"))
    for f in safetensor_files:
        hasher.update(f.read_bytes())
    return hasher.hexdigest()


def check_promotion_gate(
    candidate_metrics: dict[str, Any],
    champion_metrics: dict[str, Any] | None,
    thresholds: dict[str, float] | None = None,
) -> GateResult:
    """Check if a candidate adapter should be promoted to champion.

    Gate conditions:
    1. Task success must beat champion (or meet absolute threshold if no champion)
    2. v1 regression must be <= 2 percentage points
    3. Schema validity must meet threshold

    Returns GateResult with promotion decision and reasoning.
    """
    if thresholds is None:
        thresholds = {
            "task_success_min": 0.10,  # absolute minimum
            "schema_validity_min": 0.80,
            "v1_regression_max_pp": 2.0,  # max percentage points of regression
        }

    checks: dict[str, Any] = {}

    # Extract candidate metrics
    cand_task_success = _extract_metric(candidate_metrics, "task_success")
    cand_schema_validity = _extract_metric(candidate_metrics, "schema_validity")

    # Check 1: Schema validity threshold
    schema_ok = cand_schema_validity >= thresholds["schema_validity_min"]
    checks["schema_validity"] = {
        "value": cand_schema_validity,
        "threshold": thresholds["schema_validity_min"],
        "passed": schema_ok,
    }

    # Check 2: Task success threshold / beats champion
    if champion_metrics:
        champ_task_success = _extract_metric(champion_metrics, "task_success")
        task_ok = cand_task_success > champ_task_success
        checks["task_success_vs_champion"] = {
            "candidate": cand_task_success,
            "champion": champ_task_success,
            "passed": task_ok,
        }
    else:
        task_ok = cand_task_success >= thresholds["task_success_min"]
        checks["task_success_absolute"] = {
            "value": cand_task_success,
            "threshold": thresholds["task_success_min"],
            "passed": task_ok,
        }

    # Check 3: v1 regression (only if champion exists and v1 metrics available)
    regression_ok = True
    if champion_metrics:
        cand_v1 = _extract_metric(candidate_metrics, "v1_task_success", default=None)
        champ_v1 = _extract_metric(champion_metrics, "v1_task_success", default=None)
        if cand_v1 is not None and champ_v1 is not None:
            regression_pp = (champ_v1 - cand_v1) * 100
            regression_ok = regression_pp <= thresholds["v1_regression_max_pp"]
            checks["v1_regression"] = {
                "candidate_v1": cand_v1,
                "champion_v1": champ_v1,
                "regression_pp": round(regression_pp, 2),
                "max_allowed_pp": thresholds["v1_regression_max_pp"],
                "passed": regression_ok,
            }

    # Overall decision
    promoted = schema_ok and task_ok and regression_ok
    if promoted:
        reason = "All gate checks passed"
    else:
        failures = [k for k, v in checks.items() if not v.get("passed", True)]
        reason = f"Gate checks failed: {', '.join(failures)}"

    logger.info(
        "Promotion gate: %s — %s",
        "PROMOTED" if promoted else "REJECTED",
        reason,
    )

    return GateResult(promoted=promoted, reason=reason, checks=checks)


def _extract_metric(
    metrics: dict[str, Any],
    name: str,
    default: float | None = 0.0,
) -> Any:
    """Extract a metric value, handling nested aggregate structure."""
    # Try direct access
    if name in metrics:
        val = metrics[name]
        if isinstance(val, dict) and "value" in val:
            return val["value"]
        return val

    # Try aggregate.name
    aggregate = metrics.get("aggregate", {})
    if name in aggregate:
        val = aggregate[name]
        if isinstance(val, dict) and "value" in val:
            return val["value"]
        return val

    return default


class LocalRegistry:
    """Simple file-based model registry for local development.

    Stores adapter metadata in a JSON file. Supports champion/candidate aliases.
    In production, this would be backed by MLflow's model registry.
    """

    def __init__(self, registry_dir: Path | None = None) -> None:
        self.registry_dir = registry_dir or Path("outputs/registry")
        self.registry_dir.mkdir(parents=True, exist_ok=True)
        self._registry_file = self.registry_dir / "registry.json"
        self._entries: dict[str, dict[str, Any]] = {}
        self._load()

    def _load(self) -> None:
        if self._registry_file.exists():
            self._entries = json.loads(self._registry_file.read_text())

    def _save(self) -> None:
        self._registry_file.write_text(json.dumps(self._entries, indent=2))

    def register(self, metadata: AdapterMetadata) -> None:
        """Register an adapter in the registry."""
        self._entries[metadata.adapter_id] = {
            "adapter_id": metadata.adapter_id,
            "run_id": metadata.run_id,
            "adapter_dir": metadata.adapter_dir,
            "metrics": metadata.metrics,
            "config_hash": metadata.config_hash,
            "dataset_hash": metadata.dataset_hash,
            "sha256": metadata.sha256,
            "alias": metadata.alias,
        }
        self._save()
        logger.info("Registered adapter %s as %s", metadata.adapter_id, metadata.alias)

    def get(self, adapter_id: str) -> dict[str, Any] | None:
        """Get adapter metadata by ID."""
        return self._entries.get(adapter_id)

    def get_by_alias(self, alias: str) -> dict[str, Any] | None:
        """Get the adapter with a given alias (champion or candidate)."""
        for entry in self._entries.values():
            if entry.get("alias") == alias:
                return entry
        return None

    def promote(self, adapter_id: str) -> bool:
        """Promote an adapter to champion, demoting the current champion."""
        entry = self._entries.get(adapter_id)
        if not entry:
            logger.error("Adapter %s not found in registry", adapter_id)
            return False

        # Demote current champion
        for e in self._entries.values():
            if e.get("alias") == "champion":
                e["alias"] = "archived"

        entry["alias"] = "champion"
        self._save()
        logger.info("Promoted %s to champion", adapter_id)
        return True

    def list_all(self) -> list[dict[str, Any]]:
        """List all registered adapters."""
        return list(self._entries.values())

    def verify_integrity(self, adapter_id: str) -> bool:
        """Verify adapter files match registered SHA-256."""
        entry = self._entries.get(adapter_id)
        if not entry:
            return False
        adapter_dir = Path(entry["adapter_dir"])
        if not adapter_dir.exists():
            return False
        actual_sha = compute_adapter_sha256(adapter_dir)
        return actual_sha == entry["sha256"]
