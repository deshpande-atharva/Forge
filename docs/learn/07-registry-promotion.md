# 07 - Model Registry and Promotion Gates

## Concept

A model registry tracks every trained adapter with its metadata (metrics, config,
dataset hash, file checksums). Promotion gates are automated checks that decide whether
a new adapter should replace the current production ("champion") adapter.

This is the bridge between "training finished" and "model is serving traffic."

## How This Code Implements It

### Local Registry (`ml/training/registry.py`)
A file-based registry that stores adapter metadata in JSON. Each entry includes:
- Adapter ID and run ID
- Path to adapter files
- Training and evaluation metrics
- Config hash and dataset hash (for reproducibility)
- SHA-256 checksum of safetensors files (for integrity verification)
- Alias: `candidate`, `champion`, or `archived`

### Promotion Gate
Three checks before promoting a candidate to champion:

1. **Schema validity ≥ 80%** — the model must produce structurally valid tool calls
2. **Task success beats champion** (or meets minimum threshold if no champion exists)
3. **v1 regression ≤ 2 percentage points** — the new model must not break old capabilities

Every check is logged with its values, thresholds, and pass/fail status. The gate
produces a machine-readable `GateResult` that can be audited.

### Integrity Verification
Before loading an adapter for inference, its safetensors files are hashed and compared
against the registry's recorded SHA-256. This prevents:
- Corrupted files from being loaded
- Unauthorized modifications to adapter weights
- Mix-ups between adapters from different training runs

## In Production (MLflow)
The `LocalRegistry` is a development stand-in. In production, this would use MLflow's
model registry with:
- `mlflow.pyfunc.log_model()` for versioned model artifacts
- `MlflowClient().set_registered_model_alias()` for champion/candidate
- S3 (MinIO) as the artifact store
- PostgreSQL as the backend store

## Alternatives and Trade-offs

| Choice | Alternative | Why |
|--------|------------|-----|
| File-based registry | MLflow from day one | MLflow requires Postgres + MinIO running. The local registry works with zero infrastructure and has the same API surface. |
| SHA-256 checksums | Cosign signatures | SHA-256 verifies integrity. Cosign adds provenance (who signed it). We use SHA-256 locally and add Cosign for the CI/CD pipeline in B6. |
| Automated gates | Manual review | Automated gates are reproducible and fast. They encode organizational policy as code. Manual review can supplement but shouldn't replace them. |
| 2pp regression threshold | Stricter/looser | 2pp is a pragmatic default. Too strict (0pp) blocks legitimate improvements that cause natural variance. Too loose (5pp+) allows real regressions. The threshold is configurable. |

## Interview Questions

### Q1: Why verify adapter integrity before serving?
**A:** In a multi-tenant system, adapter files could be corrupted during storage/transfer,
or an attacker could substitute a malicious adapter. Without integrity checks, the gateway
would load and serve arbitrary model weights. SHA-256 verification ensures the bytes on
disk match what was registered after training. In our system, the gateway only loads adapters
whose SHA-256 matches the registry — this is a defense-in-depth measure alongside network
policies and access controls.

### Q2: What's the difference between a champion and a candidate?
**A:** The champion is the currently deployed adapter serving production traffic. A candidate
is a newly trained adapter that passed basic validation but hasn't been promoted yet. The
promotion gate compares candidate metrics against the champion. This two-stage system
prevents untested models from reaching production while still allowing rapid iteration.
In a full deployment, you'd add a third stage — canary — where the candidate serves a small
percentage of traffic before full promotion.

### Q3: How would you handle rollback if a promoted model degrades in production?
**A:** The registry tracks all previous champions as "archived." Rollback means: (1) set the
current champion's alias to "archived", (2) set the previous champion's alias back to
"champion", (3) trigger the inference service to reload. The SHA-256 check ensures we're
loading the exact same bytes as before. All of this should be a single atomic operation
in the registry, ideally wrapped in a Temporal workflow with automatic rollback on failure
detection (e.g., error rate spike in the first 5 minutes after promotion).
