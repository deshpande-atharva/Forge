"""Contract-change recovery: detect, generate, retrain, evaluate.

This module implements the headline experiment:
1. Measure a v1-trained adapter's performance drop on v2 tasks
2. Use the contract diff to identify what changed
3. Generate targeted v2 training data with hard negatives using old tool names
4. Train three recovery candidates:
   - v2-only: trained only on v2 data
   - v2+replay: v2 data mixed with a replay buffer of v1 data
   - full retrain: retrained on combined v1+v2 data
5. Report v2 recovery, v1 regression, and compute time
"""

from __future__ import annotations

from typing import Any

from ml.contract_compiler.differ import diff_catalogs
from ml.contract_compiler.models import BreakingChangeReport
from ml.contract_compiler.normalizer import normalize_mcp_tools
from ml.datasets.models import ExampleCategory, ToolCall, TrainingExample
from services.sandbox.mcp_tools import incident_v1_tools, incident_v2_tools


def get_v1_v2_diff() -> BreakingChangeReport:
    """Get the breaking change report between incident v1 and v2."""
    v1_catalog = normalize_mcp_tools(incident_v1_tools(), domain="incident", version="1.0.0")
    v2_catalog = normalize_mcp_tools(incident_v2_tools(), domain="incident", version="2.0.0")
    return diff_catalogs(v1_catalog, v2_catalog)


def generate_v2_targeted_data(
    diff_report: BreakingChangeReport,
    seed: int = 42,
) -> list[TrainingExample]:
    """Generate targeted v2 training data based on the contract diff.

    For each breaking change, generate examples that:
    - Use the new tool name/params correctly
    - Include hard negatives using the OLD tool names (to teach the model not to use them)
    """
    v2_tools = incident_v2_tools()
    v1_tools = incident_v1_tools()
    # Combined catalog with v1 tools as traps — the model must learn to
    # pick v2 tools even when v1 tools are available
    trap_catalog = v1_tools + v2_tools
    examples: list[TrainingExample] = []
    idx = 0

    # Generate positive examples for v2 tools
    v2_templates: list[dict[str, Any]] = [
        {
            "request": "Create a P1 incident titled 'Service outage' for the platform team",
            "calls": [
                ToolCall(
                    tool_name="create_incident",
                    arguments={
                        "title": "Service outage",
                        "priority": "P1",
                        "team": "platform",
                    },
                )
            ],
            "template_id": "v2_create_incident_1",
        },
        {
            "request": "Create a P2 incident for the backend team: 'Slow query performance'",
            "calls": [
                ToolCall(
                    tool_name="create_incident",
                    arguments={
                        "title": "Slow query performance",
                        "priority": "P2",
                        "team": "backend",
                    },
                )
            ],
            "template_id": "v2_create_incident_2",
        },
        {
            "request": "List all P1 incidents",
            "calls": [ToolCall(tool_name="list_incidents", arguments={"priority": "P1"})],
            "template_id": "v2_list_incidents_priority",
        },
        {
            "request": "Update incident INC-0001 to P2 priority",
            "calls": [
                ToolCall(
                    tool_name="update_incident",
                    arguments={
                        "incident_id": "INC-0001",
                        "priority": "P2",
                    },
                )
            ],
            "template_id": "v2_update_incident",
        },
        {
            "request": "Escalate incident INC-0002 to the security team",
            "calls": [
                ToolCall(
                    tool_name="escalate_incident",
                    arguments={
                        "incident_id": "INC-0002",
                        "target_team": "security",
                    },
                )
            ],
            "template_id": "v2_escalate",
        },
        {
            "request": "Resolve incident INC-0001",
            "calls": [
                ToolCall(
                    tool_name="resolve_incident",
                    arguments={
                        "incident_id": "INC-0001",
                    },
                )
            ],
            "template_id": "v2_resolve",
        },
        {
            "request": "Start a postmortem for INC-0001",
            "calls": [
                ToolCall(
                    tool_name="start_postmortem",
                    arguments={
                        "incident_id": "INC-0001",
                    },
                )
            ],
            "template_id": "v2_postmortem",
        },
        {
            "request": "Add a timeline entry to INC-0002: 'Root cause identified' by alice",
            "calls": [
                ToolCall(
                    tool_name="add_timeline_entry",
                    arguments={
                        "incident_id": "INC-0002",
                        "author": "alice",
                        "message": "Root cause identified",
                    },
                )
            ],
            "template_id": "v2_timeline",
        },
    ]

    for t in v2_templates:
        examples.append(
            TrainingExample(
                id=f"v2-targeted-{idx:04d}",
                category=ExampleCategory.SCHEMA_EVOLUTION,
                domain="incident_v2",
                user_request=t["request"],
                tool_catalog=trap_catalog,
                expected_calls=t["calls"],
                template_id=t["template_id"],
                difficulty="medium",
                tags=["v2_targeted", "schema_evolution"],
            )
        )
        idx += 1

    # Hard negatives: requests that SOUND like v1 but should use v2 tools
    hard_neg_templates: list[dict[str, Any]] = [
        {
            "request": "Create a sev1 ticket for 'Database down'",
            # Should use create_incident with P1, not create_ticket
            "calls": [
                ToolCall(
                    tool_name="create_incident",
                    arguments={
                        "title": "Database down",
                        "priority": "P1",
                        "team": "platform",
                    },
                )
            ],
            "template_id": "hard_neg_v1_create_in_v2",
        },
        {
            "request": "Add a comment to INC-0001: 'Working on fix' by bob",
            # Should use add_timeline_entry, not add_comment
            "calls": [
                ToolCall(
                    tool_name="add_timeline_entry",
                    arguments={
                        "incident_id": "INC-0001",
                        "author": "bob",
                        "message": "Working on fix",
                    },
                )
            ],
            "template_id": "hard_neg_v1_comment_in_v2",
        },
        {
            "request": "Resolve ticket INC-0001",
            # Should use resolve_incident, not resolve_ticket
            "calls": [
                ToolCall(
                    tool_name="resolve_incident",
                    arguments={
                        "incident_id": "INC-0001",
                    },
                )
            ],
            "template_id": "hard_neg_v1_resolve_in_v2",
        },
        {
            "request": "List all open tickets",
            # Should use list_incidents with status=detected, not list_tickets
            "calls": [ToolCall(tool_name="list_incidents", arguments={"status": "detected"})],
            "template_id": "hard_neg_v1_list_in_v2",
        },
    ]

    for t in hard_neg_templates:
        examples.append(
            TrainingExample(
                id=f"v2-hardneg-{idx:04d}",
                category=ExampleCategory.HARD_NEGATIVE,
                domain="incident_v2",
                user_request=t["request"],
                tool_catalog=trap_catalog,
                expected_calls=t["calls"],
                template_id=t["template_id"],
                difficulty="hard",
                tags=["v2_hard_negative", "schema_evolution"],
            )
        )
        idx += 1

    return examples


def build_recovery_datasets(
    seed: int = 42,
) -> dict[str, list[TrainingExample]]:
    """Build the three recovery training datasets.

    Uses the AUGMENTED dataset (3k+ examples), not the tiny seed dataset.
    Returns dict with keys: v2_only, v2_replay, full_retrain
    """
    from ml.datasets.augmentor import generate_augmented_dataset
    from ml.datasets.dedup import dedup_examples

    # Get the full augmented training data
    train_raw, _eval_raw, _v2_eval = generate_augmented_dataset(seed=seed)
    train_deduped, _ = dedup_examples(train_raw)
    v1_incident_train = [ex for ex in train_deduped if ex.domain == "incident_v1"]

    # Targeted v2 data with hard negatives
    diff_report = get_v1_v2_diff()
    v2_targeted = generate_v2_targeted_data(diff_report, seed=seed)

    # v2-only: all targeted v2 examples
    v2_only = v2_targeted

    # v2+replay: v2 data + 50% of v1 incident data as replay buffer
    replay_size = len(v1_incident_train) // 2
    replay_buffer = v1_incident_train[:replay_size]
    v2_replay = v2_targeted + replay_buffer

    # full retrain: all deduped training data + v2 targeted
    full_retrain = train_deduped + v2_targeted

    # Size assertions
    assert len(v2_only) >= 10, f"v2_only too small: {len(v2_only)}"
    assert len(v2_replay) > len(v2_only), (
        f"v2_replay ({len(v2_replay)}) must be larger than v2_only ({len(v2_only)})"
    )
    assert len(full_retrain) > len(v2_replay), f"full_retrain ({len(full_retrain)}) must be largest"

    result = {
        "v2_only": v2_only,
        "v2_replay": v2_replay,
        "full_retrain": full_retrain,
    }

    # Log sizes
    for name, ds in result.items():
        print(f"  Recovery dataset '{name}': {len(ds)} examples")

    return result


def build_v2_eval_set() -> list[TrainingExample]:
    """Build a v2-specific eval set for measuring recovery."""
    v1_tools = incident_v1_tools()
    v2_tools = incident_v2_tools()
    trap_catalog = v1_tools + v2_tools  # old tools as traps
    examples: list[TrainingExample] = []

    eval_templates: list[dict[str, Any]] = [
        {
            "request": "Create a P3 incident titled 'Login page slow' for the frontend team",
            "calls": [
                ToolCall(
                    tool_name="create_incident",
                    arguments={
                        "title": "Login page slow",
                        "priority": "P3",
                        "team": "frontend",
                    },
                )
            ],
            "template_id": "v2_eval_create",
        },
        {
            "request": "List all incidents for the platform team",
            "calls": [ToolCall(tool_name="list_incidents", arguments={"team": "platform"})],
            "template_id": "v2_eval_list_team",
        },
        {
            "request": "Escalate incident INC-0003 to the sre team",
            "calls": [
                ToolCall(
                    tool_name="escalate_incident",
                    arguments={
                        "incident_id": "INC-0003",
                        "target_team": "sre",
                    },
                )
            ],
            "template_id": "v2_eval_escalate",
        },
        {
            "request": "Get incident INC-0001",
            "calls": [ToolCall(tool_name="get_incident", arguments={"incident_id": "INC-0001"})],
            "template_id": "v2_eval_get",
        },
        {
            "request": "Add a timeline entry to INC-0001: 'Deploying hotfix' by charlie",
            "calls": [
                ToolCall(
                    tool_name="add_timeline_entry",
                    arguments={
                        "incident_id": "INC-0001",
                        "author": "charlie",
                        "message": "Deploying hotfix",
                    },
                )
            ],
            "template_id": "v2_eval_timeline",
        },
    ]

    for i, t in enumerate(eval_templates):
        examples.append(
            TrainingExample(
                id=f"v2-eval-{i:04d}",
                category=ExampleCategory.SCHEMA_EVOLUTION,
                domain="incident_v2",
                user_request=t["request"],
                tool_catalog=trap_catalog,
                expected_calls=t["calls"],
                template_id=t["template_id"],
                difficulty="medium",
                tags=["v2_eval"],
            )
        )

    return examples
