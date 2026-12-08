# FORGE

Adaptive LLM training and inference platform for API contract recovery.

FORGE detects when enterprise API contracts change, finds the affected model behaviors,
generates targeted training data, retrains LoRA adapters with replay to avoid forgetting,
evaluates them by executing their calls in a deterministic sandbox, promotes them through
gates, and serves them to multiple tenants behind a secure gateway.

**Status:** A0 Foundation complete. See [STATUS.md](STATUS.md) for detailed progress.

## Quickstart

```bash
# Install uv (if not already installed)
# https://docs.astral.sh/uv/getting-started/installation/

# Install dependencies
make dev

# Run linting + type checking + tests
make ci

# Start core infrastructure (Postgres + Redis)
make up PROFILE=core
```

## Architecture

Three planes:
- **Control plane** (Go + Postgres): tenants, users, datasets, experiments
- **ML compute plane** (Python + Temporal): training, evaluation, failure mining
- **Inference data plane** (Go gateway + Python): auth, routing, structured decoding

## Project Layout

```
forge/
  ml/core/           # Config, seeding, run metadata
  ml/*/              # Contract compiler, datasets, training, evaluation, ...
  services/*/        # Gateway (Go), control-plane (Go), inference (Python), ...
  apps/web/          # Next.js studio
  tests/             # unit, integration, contract, e2e, load
  configs/           # YAML configuration files
  results/           # Experiment results (JSON, committed)
  docs/              # Learning docs, ADRs, experiment reports
```

## Development

```bash
make help          # Show all available commands
make lint          # Run ruff
make typecheck     # Run mypy
make test          # Run unit tests
make test-cov      # Run tests with coverage
make ci            # Full CI: lint + typecheck + test
```

## Results

All numbers come from committed scripts writing to `results/*.json`.
No estimates, no "assumed realistic" values.

## License

Private — not open source.
