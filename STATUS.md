# FORGE Status

Last updated: 2026-12-08

## Track A: ML

| Step | Component | Status | Test Command | Notes |
|------|-----------|--------|-------------|-------|
| A0 | Foundation (uv, ruff, mypy, pytest, config, seeding, metadata) | DONE | `make ci` | 12 tests pass |
| A0 | Pre-commit hooks | DONE | `uv run pre-commit run --all-files` | ruff, mypy, trailing whitespace |
| A0 | GitHub Actions CI | DONE | `.github/workflows/ci.yml` | lint → typecheck → test |
| A0 | Docker Compose profiles | DONE | `docker compose config --profiles` | core, ml, platform, streaming, security, observability |
| A0 | Makefile | DONE | `make help` | install, dev, lint, typecheck, test, up, down |
| A1 | Sandbox environments | DONE | `uv run pytest tests/unit/test_sandbox.py` | 3 domains (incident v1, v2, commerce), 36 tests, OpenAPI specs, MCP tools |
| A2 | Contract compiler | DONE | `uv run pytest tests/unit/test_contract_compiler.py` | Normalizer (MCP + OpenAPI), semantic differ with rename detection, 16 tests |
| A3 | Dataset engineering | DONE | `uv run pytest tests/unit/test_dataset.py` | 47 seed examples (10 categories), template-based split, 15 tests. Augmentation to 3k+ deferred. |
| A4 | Evaluation harness + baselines | DONE | `uv run pytest tests/unit/test_evaluation.py` | Executor, 6 metrics with bootstrap 95% CI, 3 baselines, results in results/*.json. 19 tests. **M1 MILESTONE** |
| A5 | LoRA SFT | PARTIAL | `uv run pytest tests/unit/test_training.py` | Formatter, training pipeline, 8 tests. Needs HF auth to download model for actual training run. |
| A6 | Contract-change recovery | DEFERRED | | Headline experiment |
| A7 | Registry and promotion | DEFERRED | | MLflow + gates |
| A8 | Durable retraining workflow | DEFERRED | | Temporal |
| A9 | Learned router | DEFERRED | | Logistic/XGBoost |
| A10 | Failure mining | DEFERRED | | Active learning |
| A11 | Advanced (DPO, GRPO, distillation, Triton) | DEFERRED | | |

## Track B: Platform

| Step | Component | Status | Test Command | Notes |
|------|-----------|--------|-------------|-------|
| B1 | Inference service | DEFERRED | | FastAPI + Transformers + PEFT |
| B2 | Go gateway | DEFERRED | | chi + gRPC |
| B3 | Control plane | DEFERRED | | Go + Postgres |
| B4 | Frontend studio | DEFERRED | | Next.js |
| B5 | Observability | DEFERRED | | OTel + Grafana stack |
| B6 | Kubernetes / GitOps | DEFERRED | | kind + Helm + Argo |
| B7 | Reliability and docs | DEFERRED | | Fault injection, load tests, MkDocs |

## Technology Map Status

| Tool | Status | Consumer | Notes |
|------|--------|----------|-------|
| Python / uv | DONE | ml/* | Pinned in pyproject.toml + uv.lock |
| Pydantic / pydantic-settings | DONE | ml/core/config.py | Config system |
| PyYAML | DONE | ml/core/config.py | Config loading |
| ruff | DONE | Pre-commit + CI | Linting and formatting |
| mypy | DONE | Pre-commit + CI | Type checking |
| pytest | DONE | tests/unit/ | 48 tests |
| FastAPI | DONE | services/sandbox/ | Sandbox domains |
| httpx | DONE | tests (TestClient) | API testing |
| Docker Compose | DONE | docker-compose.yml | 6 profiles defined |
| GitHub Actions | DONE | .github/workflows/ci.yml | CPU-only CI |

## Time Log

| Date | Duration | Work Done |
|------|----------|-----------|
| 2026-12-08 | ~30min | A0: Full foundation setup |
| 2026-12-08 | ~45min | A1: Sandbox environments |
| 2026-12-08 | ~30min | A2: Contract compiler |
| 2026-12-08 | ~30min | A3: Dataset engineering |
| 2026-12-08 | ~45min | A4: Evaluation harness + baselines (M1) |
| 2026-12-08 | ~30min | A5: LoRA SFT pipeline (blocked on HF auth for model download) |
