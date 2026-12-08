# 00 - Project Foundation

## Concept

A well-structured ML project foundation solves three problems before any model code exists:

1. **Reproducibility** — identical results given identical inputs, across machines and time.
2. **Quality enforcement** — catching bugs and style drift before they compound.
3. **Configuration management** — separating what changes (hyperparameters) from what doesn't (code logic).

## How This Code Implements It

### Configuration (`ml/core/config.py`)
- Uses **pydantic-settings** to define a typed, validated config hierarchy.
- Three load sources in priority order: YAML file → environment variables (FORGE_ prefix) → defaults.
- `config_hash()` produces a deterministic SHA-256 digest so every run is traceable to its exact settings.

### Seeding (`ml/core/seeding.py`)
- Sets Python's `random`, `os.environ["PYTHONHASHSEED"]`, NumPy, and PyTorch seeds from one config.
- Optional imports mean the seeding code works whether or not torch/numpy are installed.
- For PyTorch: also sets `cudnn.deterministic = True` and `cudnn.benchmark = False` to eliminate GPU non-determinism (relevant when we move to GPU later).

### Run Metadata (`ml/core/run_metadata.py`)
- Every experiment writes a JSON file capturing: run ID, timestamp, git SHA, config hash, seed, model revision, dataset hash, hardware info, metrics, and wall-clock duration.
- `RunTimer` is a context manager that automatically times the run and writes the file on exit.
- This is the foundation for the rule "every number is real" — no metric exists without a traceable JSON file.

### Tooling
- **ruff**: replaces flake8 + isort + black in a single Rust-based tool. Fast enough for pre-commit.
- **mypy strict mode**: catches type errors before runtime. All code uses `from __future__ import annotations` for forward-reference support.
- **pytest**: test runner with markers for slow/integration tests, keeping fast tests fast.
- **pre-commit**: runs linting and type checking on every commit automatically.
- **Docker Compose profiles**: only start the services you need. `--profile core` gives you Postgres + Redis; `--profile ml` adds MinIO + MLflow. This is critical for laptop resource management.

## Alternatives and Trade-offs

| Choice | Alternative | Why we chose this |
|--------|------------|-------------------|
| pydantic-settings | Hydra/OmegaConf | Pydantic gives validation + serialization + env loading in one tool. Hydra adds complexity we don't need yet. |
| uv | pip + pip-tools | uv is 10-100x faster, has built-in lockfile, and handles virtual environments. |
| ruff | flake8 + isort + black | Single tool, written in Rust, 10-100x faster. Fewer config files. |
| Hatchling | setuptools | Clean, modern build backend. Less configuration surface. |
| JSON metadata files | SQLite/CSV | JSON is human-readable, git-friendly, and schema-free for iteration. We'll add structured storage later. |

## Interview Questions

### Q1: Why do we hash the configuration, and what problem does a non-deterministic hash solve?
**A:** The config hash creates a unique fingerprint for each experiment's settings. If two runs produce the same hash, we know they used identical hyperparameters. We use `json.dumps(sort_keys=True)` because Python dict ordering, while stable in CPython 3.7+, isn't part of the language spec. Sorting keys makes the hash truly deterministic across implementations. We also set `PYTHONHASHSEED` to make Python's built-in `hash()` reproducible across processes, which matters for any code that depends on dict/set iteration order.

### Q2: When would `seed_everything` NOT guarantee reproducibility, even with the same seed?
**A:** Several scenarios break reproducibility:
- **Different library versions** — NumPy/PyTorch may change their PRNG implementations between versions (hence we pin versions).
- **Different hardware** — floating-point operations on different CPU architectures can produce slightly different results due to instruction reordering.
- **Multi-threading** — parallel data loading with non-deterministic thread scheduling.
- **CUDA non-determinism** — some CUDA ops (atomicAdd) are inherently non-deterministic even with `cudnn.deterministic`, though setting `CUBLAS_WORKSPACE_CONFIG` helps in newer PyTorch.
- **Dynamic computation graphs** — if model behavior depends on data values (e.g., variable-length sequences with different padding), execution order may vary.

### Q3: Why split Docker Compose into profiles instead of running everything?
**A:** Resource management on a development laptop. The full stack (Postgres, Redis, MinIO, MLflow, Redpanda, ClickHouse, Keycloak, Vault, Prometheus, Grafana, Loki, Tempo) would consume several GB of RAM before any ML work begins. Profiles let us run only what the current task needs: `core` for basic development, `ml` when training, `platform` for integration testing. This mirrors production practices where services are deployed to separate node groups — the principle of resource isolation applies at every scale.
