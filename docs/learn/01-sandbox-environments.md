# 01 - Sandbox Environments

## Concept

A sandbox environment is a deterministic, isolated API server that behaves identically given
the same sequence of calls. It replaces real external services during training data generation
and evaluation, ensuring that:

1. **Gold labels are computable** — we can execute tool calls and verify the final state.
2. **Evaluation is deterministic** — running the same test twice gives the same result.
3. **Contract changes are testable** — we can run v1 and v2 side by side.

## How This Code Implements It

### Two Domains

**Incident Management** — represents a typical DevOps/SRE tool:
- v1: ticket-based (create_ticket, severity sev1-3, comments)
- v2: incident-based with breaking changes (create_incident, priority P1-P4, team required,
  timeline entries, escalation, postmortem)

**Commerce** — represents a typical business API:
- Products (CRUD, search, stock check)
- Customers (create, list, get)
- Orders (create with stock validation, lifecycle: pending → confirmed → shipped → delivered)

### Deterministic State (`StateStore`)
- In-memory key-value store with sequential IDs (`TKT-0001`, `PRD-0002`).
- Deterministic timestamps derived from a base time + counter, not wall clock.
- Every mutation tracked as a `StateDiff` (entity, action, before/after).
- `save_fixtures()` snapshots state; `reset()` restores it exactly.

### Control Endpoints
Every sandbox app exposes:
- `POST /_reset` — restore to fixture state
- `GET /_state_diff` — all mutations since last reset
- `GET /_state` — full state dump for verification
- `POST /_clear_diffs` — clear diff history

### MCP Tool Definitions
Each domain exports tool catalogs in Model Context Protocol format, with JSON Schema input
definitions. These are what the model sees as its available tools during training and inference.

### Breaking Changes (v1 → v2)
The incident domain deliberately introduces several categories of breaking change:
- **Renamed endpoint**: `create_ticket` → `create_incident`
- **Renamed field**: `severity` → `priority` with different enum values
- **New required field**: `team`
- **Renamed sub-resource**: `comments` → `timeline` with added `entry_type`
- **New statuses**: `detected/investigating/mitigating/resolved/postmortem`
- **New operations**: `escalate`, `postmortem`

## Alternatives and Trade-offs

| Choice | Alternative | Why |
|--------|------------|-----|
| In-memory state | SQLite | Faster reset, no I/O, simpler. We don't need persistence. |
| Deterministic IDs | UUIDs | Sequential IDs make test assertions predictable and readable. |
| FastAPI | Flask / bare ASGI | FastAPI gives us auto-generated OpenAPI specs and Pydantic validation for free. |
| Two domains | One domain | Two domains let us test cross-domain tool selection and tool catalog size effects. |
| Manual fixtures | Factory/Faker | Determinism over convenience. Exactly 3 tickets/incidents, 4 products, 2 customers. |

## Interview Questions

### Q1: Why is deterministic state important for LLM evaluation?
**A:** LLM evaluation requires comparing model outputs against expected outcomes. If the
sandbox uses UUIDs, wall-clock timestamps, or random initial data, the "correct" answer
changes every run. Deterministic state means we can pre-compute gold labels (expected final
states after correct tool calls) and reuse them across evaluation runs. It also means
flaky tests are impossible — a failure always indicates a real model regression.

### Q2: How do you design API breaking changes that stress-test a fine-tuned model?
**A:** Effective breaking changes hit different model failure modes:
- **Renamed tools** test whether the model memorized tool names vs understood descriptions.
- **Changed enums** (sev1→P1) test parameter value mapping.
- **New required fields** test whether the model handles schema validation errors.
- **Renamed sub-resources** (comments→timeline) test compositional understanding.
- **New operations** (escalate, postmortem) test whether the model can discover and use
  unfamiliar tools correctly.
The key insight is that each change category produces a different error signature, which
lets us diagnose exactly what the model learned (or memorized) during fine-tuning.

### Q3: What is MCP and why define tools in that format alongside REST endpoints?
**A:** The Model Context Protocol (MCP) is a standard for defining tools that language models
can call. Each tool has a name, description, and JSON Schema for its input parameters.
Defining tools in MCP format decouples the model's view of available actions from the
transport protocol (REST, gRPC, etc.). This means we can train models on tool catalogs that
look identical whether the backend is a REST API or a function call, and we can easily
compose tools from different sources into a single catalog for the model to choose from.
