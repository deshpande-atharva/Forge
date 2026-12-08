# FORGE Status

Last updated: 2026-12-08

## Track A: ML

| Step | Component | Status | Test Command | Notes |
|------|-----------|--------|-------------|-------|
| A0 | Foundation (uv, ruff, mypy, pytest, config, seeding, metadata) | DONE | `uv run pytest tests/unit/test_config.py tests/unit/test_seeding.py tests/unit/test_run_metadata.py` | 12 tests |
| A0 | GitHub Actions CI | DONE | `.github/workflows/ci.yml` | lint (3.12) + test (3.12, 3.13) |
| A0 | Docker Compose profiles | DONE | `docker compose config --profiles` | core, ml, platform, streaming, security, observability |
| A1 | Sandbox environments | DONE | `uv run pytest tests/unit/test_sandbox.py` | 3 domains (incident v1, v2, commerce), 36 tests, OpenAPI specs, MCP tools |
| A2 | Contract compiler | DONE | `uv run pytest tests/unit/test_contract_compiler.py` | Normalizer (MCP + OpenAPI), semantic differ with rename detection, 16 tests |
| A3 | Dataset engineering | DONE | `uv run pytest tests/unit/test_dataset.py` | 47 seed examples (10 categories), template-based split, 15 tests |
| A4 | Evaluation harness + baselines | DONE | `uv run pytest tests/unit/test_evaluation.py` | Executor, 6 metrics with bootstrap 95% CI, 3 baselines. **M1 MILESTONE** |
| A5 | LoRA SFT | DONE | `uv run pytest tests/unit/test_training.py` | TRL+PEFT, completion-only loss, 10-step smoke test: train_loss=1.336, eval_loss=1.322. 8 tests. |
| A6 | Contract-change recovery | DONE | `uv run pytest tests/unit/test_recovery.py` | v2 targeted data + hard negatives, 3 recovery datasets (v2-only, v2+replay, full retrain), v2 eval set. 7 tests. |
| A7 | Registry and promotion | DONE | `uv run pytest tests/unit/test_registry.py` | Local registry, promotion gates (task success, schema validity, v1 regression), SHA-256 verification. 13 tests. **M2 MILESTONE** |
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
| PyTorch / Transformers | DONE | ml/training/ | SmolLM2-135M-Instruct, CPU float32 |
| TRL / PEFT | DONE | ml/training/sft.py | LoRA SFT with completion-only loss |
| FastAPI | DONE | services/sandbox/ | Sandbox domains |
| ruff / mypy | DONE | CI | Lint (3.12) + type check |
| pytest | DONE | tests/unit/ | 126 tests |
| GitHub Actions | DONE | .github/workflows/ci.yml | lint + test (3.12, 3.13 experimental) |

## Results (from results/*.json)

| Run | Metric | Value | CI 95% | File |
|-----|--------|-------|--------|------|
| baseline_rule_based | task_success | 27.3% | [0.0%, 54.5%] | results/baseline_rule_based.json |
| baseline_rule_based | tool_selection | 54.5% | [27.3%, 81.8%] | results/baseline_rule_based.json |
| baseline_random | task_success | 0.0% | [0.0%, 0.0%] | results/baseline_random.json |
| baseline_first_tool | task_success | 0.0% | [0.0%, 0.0%] | results/baseline_first_tool.json |
| sft_lora_smoke_test | train_loss | 1.336 | — | results/sft_lora_smoke_test.json |
| sft_lora_smoke_test | eval_loss | 1.322 | — | results/sft_lora_smoke_test.json |
| sft_lora_smoke_test | trainable_params | 1,843,200 / 136M (1.35%) | — | results/sft_lora_smoke_test.json |

## Time Log

| Date | Duration | Work Done |
|------|----------|-----------|
| 2026-12-08 | ~30min | A0: Full foundation setup |
| 2026-12-08 | ~45min | A1: Sandbox environments |
| 2026-12-08 | ~30min | A2: Contract compiler |
| 2026-12-08 | ~30min | A3: Dataset engineering |
| 2026-12-08 | ~45min | A4: Evaluation harness + baselines (M1) |
| 2026-12-08 | ~45min | A5: LoRA SFT pipeline + smoke test |
| 2026-12-08 | ~30min | A6: Contract-change recovery data |
| 2026-12-08 | ~30min | A7: Registry and promotion gates |
| 2026-12-08 | ~30min | Colab runner, CI matrix, ADR-002 |
