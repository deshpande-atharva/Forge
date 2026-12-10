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
    target_size: int = 550,
) -> list[TrainingExample]:
    """Generate 400+ targeted v2 training examples from the contract diff.

    Covers every changed tool with parametric entity/phrasing variation.
    Templates are DISJOINT from the v2_test eval set (which uses ve_choice 0-11).
    Training templates use vt_choice 0-9 with different phrasing pools.

    ~60% positive v2 single-tool calls
    ~20% hard negatives (v1 language → v2 tools)
    ~20% multi-step tasks touching changed tools
    """
    import hashlib
    import random

    rng = random.Random(seed + 5000)  # different seed from v2_eval
    v2_tools = incident_v2_tools()
    v1_tools = incident_v1_tools()
    trap_catalog = v1_tools + v2_tools
    examples: list[TrainingExample] = []

    # Entity pools (shared with augmentor but different template IDs)
    titles = [
        "Database connection timeout",
        "Service health check failing",
        "Deployment pipeline stuck",
        "Memory spike on prod",
        "Certificate renewal overdue",
        "API gateway 502 errors",
        "Cache invalidation backlog",
        "Queue consumer lag critical",
        "DNS propagation delay",
        "Auth token refresh failure",
        "Log ingestion pipeline down",
        "Kubernetes node NotReady",
        "Data replication lag",
        "Circuit breaker tripped on payments",
        "Rate limit misconfiguration",
    ]
    people = ["alice", "bob", "charlie", "diana", "eve", "frank", "grace", "henry"]
    teams = ["platform", "backend", "frontend", "sre", "security", "data", "mobile", "infra"]
    priorities = ["P1", "P2", "P3", "P4"]
    severities = ["sev1", "sev2", "sev3"]
    bodies = [
        "Investigating root cause",
        "Hotfix deployed, monitoring",
        "Escalating to on-call",
        "Confirmed regression from latest deploy",
        "Workaround in place",
        "Rollback initiated",
        "Waiting for upstream fix",
        "Customer-facing impact confirmed",
        "Mitigation applied",
        "Post-incident review scheduled",
    ]

    def _iid() -> str:
        return f"INC-{rng.randint(1, 50):04d}"

    def _make_id(prefix: str, i: int, text: str) -> str:
        raw = f"{prefix}_{seed}_{i}_{text[:20]}"
        return f"{prefix}-{hashlib.md5(raw.encode()).hexdigest()[:8]}"

    # ── Positive v2 single-tool (~60%) ──────────────────────
    n_positive = int(target_size * 0.60)
    for i in range(n_positive):
        iid = _iid()
        title = rng.choice(titles)
        priority = rng.choice(priorities)
        team = rng.choice(teams)
        person = rng.choice(people)
        body = rng.choice(bodies)
        vt = rng.randint(0, 7)

        if vt == 0:
            phrase = f"Open a {priority} incident: '{title}' for {team}"
            calls = [
                ToolCall(
                    tool_name="create_incident",
                    arguments={"title": title, "priority": priority, "team": team},
                )
            ]
        elif vt == 1:
            phrase = f"Look up incident {iid}"
            calls = [ToolCall(tool_name="get_incident", arguments={"incident_id": iid})]
        elif vt == 2:
            phrase = f"Show all {team} team incidents"
            calls = [ToolCall(tool_name="list_incidents", arguments={"team": team})]
        elif vt == 3:
            phrase = f"Change {iid} to {priority} priority"
            calls = [
                ToolCall(
                    tool_name="update_incident",
                    arguments={"incident_id": iid, "priority": priority},
                )
            ]
        elif vt == 4:
            target_team = rng.choice([t for t in teams if t != team])
            phrase = f"Hand off {iid} to the {target_team} team"
            calls = [
                ToolCall(
                    tool_name="escalate_incident",
                    arguments={"incident_id": iid, "target_team": target_team},
                )
            ]
        elif vt == 5:
            phrase = f"Mark {iid} as resolved"
            calls = [ToolCall(tool_name="resolve_incident", arguments={"incident_id": iid})]
        elif vt == 6:
            phrase = f"Begin postmortem for {iid}"
            calls = [ToolCall(tool_name="start_postmortem", arguments={"incident_id": iid})]
        else:
            phrase = f"Log on {iid} from {person}: '{body}'"
            calls = [
                ToolCall(
                    tool_name="add_timeline_entry",
                    arguments={"incident_id": iid, "author": person, "message": body},
                )
            ]

        examples.append(
            TrainingExample(
                id=_make_id("vt", i, phrase),
                category=ExampleCategory.SCHEMA_EVOLUTION,
                domain="incident_v2",
                user_request=phrase,
                tool_catalog=trap_catalog,
                expected_calls=calls,
                template_id=f"vt_pos_{vt}_{i}",
                difficulty="medium",
                tags=["v2_targeted", "positive"],
            )
        )

    # ── Hard negatives: v1 language → v2 tools (~20%) ───────
    n_hard_neg = int(target_size * 0.20)
    for i in range(n_hard_neg):
        iid = _iid()
        title = rng.choice(titles)
        priority = rng.choice(priorities)
        team = rng.choice(teams)
        sev = rng.choice(severities)
        person = rng.choice(people)
        body = rng.choice(bodies)
        hn = rng.randint(0, 5)

        if hn == 0:
            # "create ticket" → create_incident
            phrase = f"Create a {sev} ticket titled '{title}'"
            calls = [
                ToolCall(
                    tool_name="create_incident",
                    arguments={"title": title, "priority": priority, "team": team},
                )
            ]
        elif hn == 1:
            # "add comment" → add_timeline_entry
            phrase = f"Comment on {iid} as {person}: '{body}'"
            calls = [
                ToolCall(
                    tool_name="add_timeline_entry",
                    arguments={"incident_id": iid, "author": person, "message": body},
                )
            ]
        elif hn == 2:
            # "resolve ticket" → resolve_incident
            phrase = f"Close out {iid} as resolved"
            calls = [ToolCall(tool_name="resolve_incident", arguments={"incident_id": iid})]
        elif hn == 3:
            # "list tickets" → list_incidents
            phrase = "Show me all open tickets"
            calls = [ToolCall(tool_name="list_incidents", arguments={"status": "detected"})]
        elif hn == 4:
            # "get ticket" → get_incident
            phrase = f"Pull up ticket {iid}"
            calls = [ToolCall(tool_name="get_incident", arguments={"incident_id": iid})]
        else:
            # "update ticket" → update_incident
            phrase = f"Change the severity of {iid} to {sev}"
            calls = [
                ToolCall(
                    tool_name="update_incident",
                    arguments={"incident_id": iid, "priority": priority},
                )
            ]

        examples.append(
            TrainingExample(
                id=_make_id("vt_hn", i, phrase),
                category=ExampleCategory.HARD_NEGATIVE,
                domain="incident_v2",
                user_request=phrase,
                tool_catalog=trap_catalog,
                expected_calls=calls,
                template_id=f"vt_hn_{hn}_{i}",
                difficulty="hard",
                tags=["v2_targeted", "hard_negative"],
            )
        )

    # ── Multi-step tasks touching changed tools (~20%) ──────
    n_multi = target_size - n_positive - n_hard_neg
    for i in range(n_multi):
        iid = _iid()
        title = rng.choice(titles)
        priority = rng.choice(priorities)
        team = rng.choice(teams)
        person = rng.choice(people)
        body = rng.choice(bodies)
        target_team = rng.choice([t for t in teams if t != team])
        ms = rng.randint(0, 3)

        if ms == 0:
            phrase = f"Create a {priority} incident '{title}' for {team} and add note '{body}' by {person}"
            calls = [
                ToolCall(
                    tool_name="create_incident",
                    arguments={"title": title, "priority": priority, "team": team},
                ),
                ToolCall(
                    tool_name="add_timeline_entry",
                    arguments={"incident_id": "{prev.id}", "author": person, "message": body},
                ),
            ]
        elif ms == 1:
            phrase = f"Escalate {iid} to {target_team} and resolve it"
            calls = [
                ToolCall(
                    tool_name="escalate_incident",
                    arguments={"incident_id": iid, "target_team": target_team},
                ),
                ToolCall(tool_name="resolve_incident", arguments={"incident_id": iid}),
            ]
        elif ms == 2:
            phrase = f"Resolve {iid} then start the postmortem"
            calls = [
                ToolCall(tool_name="resolve_incident", arguments={"incident_id": iid}),
                ToolCall(tool_name="start_postmortem", arguments={"incident_id": iid}),
            ]
        else:
            phrase = f"Get {iid}, escalate to {target_team}, add note '{body}' by {person}"
            calls = [
                ToolCall(tool_name="get_incident", arguments={"incident_id": iid}),
                ToolCall(
                    tool_name="escalate_incident",
                    arguments={"incident_id": iid, "target_team": target_team},
                ),
                ToolCall(
                    tool_name="add_timeline_entry",
                    arguments={"incident_id": iid, "author": person, "message": body},
                ),
            ]

        examples.append(
            TrainingExample(
                id=_make_id("vt_ms", i, phrase),
                category=ExampleCategory.SEQUENTIAL_MULTI,
                domain="incident_v2",
                user_request=phrase,
                tool_catalog=trap_catalog,
                expected_calls=calls,
                template_id=f"vt_ms_{ms}_{i}",
                difficulty="hard",
                tags=["v2_targeted", "multi_step"],
            )
        )

    # Exact dedup
    seen: set[str] = set()
    deduped: list[TrainingExample] = []
    for ex in examples:
        key = ex.user_request
        if key not in seen:
            seen.add(key)
            deduped.append(ex)

    return deduped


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

    # v2-only: all targeted v2 examples (400+)
    v2_only = v2_targeted

    # v2+replay: v2 data + 30% of v1 incident data as replay buffer
    v1_replay_fraction = 0.30
    replay_size = int(len(v1_incident_train) * v1_replay_fraction)
    replay_buffer = v1_incident_train[:replay_size]
    v2_replay = v2_targeted + replay_buffer

    # full retrain: all deduped training data + v2 targeted
    full_retrain = train_deduped + v2_targeted

    # Size assertions
    assert len(v2_only) >= 400, f"v2_only too small: {len(v2_only)}, need 400+"
    assert len(v2_replay) > len(v2_only), (
        f"v2_replay ({len(v2_replay)}) must be larger than v2_only ({len(v2_only)})"
    )
    assert len(full_retrain) > len(v2_replay), f"full_retrain ({len(full_retrain)}) must be largest"

    result = {
        "v2_only": v2_only,
        "v2_replay": v2_replay,
        "full_retrain": full_retrain,
    }

    for name, ds in result.items():
        print(f"  Recovery dataset '{name}': {len(ds)} examples")
    print(f"  v1_replay_fraction: {v1_replay_fraction}, replay_buffer: {replay_size} v1 examples")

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
