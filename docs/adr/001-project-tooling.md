# ADR-001: Project Tooling Choices

## Status
Accepted

## Date
2026-12-08

## Context
FORGE needs a Python project foundation that enforces quality, supports reproducibility,
and runs entirely on a laptop CPU without cloud dependencies.

## Decision

### Package management: uv
- 10-100x faster than pip, built-in lockfile (`uv.lock`), deterministic installs.
- `pyproject.toml` as single source of truth.

### Linting: ruff
- Replaces flake8, isort, and black in one Rust-based binary.
- Fast enough for pre-commit hooks without slowing commits.

### Type checking: mypy (strict)
- Catches type errors before runtime. Strict mode enforces discipline.

### Configuration: pydantic-settings
- Typed, validated config from YAML + environment variables.
- Deterministic config hashing for experiment tracking.

### Build backend: hatchling
- Clean, minimal configuration. Supports namespace packages.

### Docker Compose: profiles
- Split into core/ml/platform/streaming/security/observability.
- Run only what the current task needs to conserve laptop RAM.

## Consequences
- All Python dependencies are pinned via `uv.lock`.
- CI uses the same `uv sync` command as local development.
- Developers must have `uv` installed (not pip).
- Pre-commit hooks run ruff and mypy on every commit.
