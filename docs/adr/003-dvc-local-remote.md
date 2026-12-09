# ADR-003: DVC with Local Remote

## Status
Accepted

## Date
2026-12-09

## Context
The spec calls for DVC with MinIO as the artifact remote. MinIO requires Docker Hub
access to pull the image, which failed on this machine (`pull access denied`). The
primary need is dataset versioning — tracking which exact dataset was used for each
training run.

## Decision
Use DVC with a local directory remote (`/tmp/forge_dvc_remote`) for development. The
DVC config and `.dvc` files are committed to git, so anyone can switch to a MinIO remote
by running:

```bash
dvc remote modify local url s3://forge-datasets
dvc remote modify local endpointurl http://localhost:9000
dvc remote modify local access_key_id forge
dvc remote modify local secret_access_key forge_dev_key
```

Tracked files:
- `data/train.parquet` — 3007 examples
- `data/eval.parquet` — 756 examples (deduped)
- `data/v2_eval.parquet` — 160 examples (contract-change eval)

## Consequences
- Dataset files are not in git; they're pulled via `dvc pull`.
- The `.dvc` files in git record the SHA-256 hash of each dataset version.
- Switching to MinIO (or S3) is a one-line remote config change.
- The local remote is at `/tmp/forge_dvc_remote` — lost on reboot, but
  `uv run python -m ml.datasets.pipeline` regenerates deterministically.
