# FORGE Status

Last updated: 2026-12-09

## Track A: ML

| Step | Component | Status | Test Command | Notes |
|------|-----------|--------|-------------|-------|
| A0 | Foundation (uv, ruff, mypy, pytest, config, seeding, metadata) | DONE | `uv run pytest tests/unit/test_config.py tests/unit/test_seeding.py tests/unit/test_run_metadata.py` | 12 tests |
| A0 | GitHub Actions CI | DONE | `.github/workflows/ci.yml` | lint (3.12) + test (3.12, 3.13 experimental) |
| A0 | Docker Compose profiles | DONE | `docker compose config` | 6 profiles defined, not yet consumed by any workload |
| A1 | Sandbox environments | DONE | `uv run pytest tests/unit/test_sandbox.py` | 3 domains, 33 endpoints, deterministic state, MCP tools, OpenAPI specs. 36 tests. |
| A2 | Contract compiler — normalizer + semantic differ | DONE | `uv run pytest tests/unit/test_contract_compiler.py` | 16 tests |
| A2 | Contract compiler — oasdiff integration | DEFERRED | | Spec calls for oasdiff alongside custom differ; only custom built |
| A3 | Dataset — template-based generator | PARTIAL | `uv run pytest tests/unit/test_dataset.py` | 47 examples (36 train / 11 eval). Spec requires 3k+ train, 400+ eval. 15 tests. |
| A3 | Dataset — Great Expectations validation | DEFERRED | | Not started |
| A3 | Dataset — MinHash dedup | DEFERRED | | Not started |
| A3 | Dataset — Polars / Parquet processing | DEFERRED | | Currently plain Python lists, not Parquet |
| A3 | Dataset — DVC + MinIO versioning | DEFERRED | | Not started |
| A3 | Dataset — dataset card | DEFERRED | | Not written |
| A3 | Dataset — separate v2 eval set | PARTIAL | | 5 v2 eval examples in recovery.py; spec requires 150+ |
| A4 | Eval harness — executor + 6 metrics + bootstrap CI | DONE | `uv run pytest tests/unit/test_evaluation.py` | 19 tests |
| A4 | Baselines — rule-based | DONE | | 27.3% task success on 11 examples |
| A4 | Baselines — base model zero-shot | DEFERRED | | Spec requires this; not built |
| A4 | Baselines — base model + structured decoding | DEFERRED | | Spec requires this; not built |
| A4 | Baselines — BFCL subset | DEFERRED | | Not started |
| A5 | LoRA SFT — training pipeline | DONE | `uv run pytest tests/unit/test_training.py` | TRL+PEFT, completion-only loss. 8 tests. |
| A5 | LoRA SFT — 10-step smoke test | DONE | | train_loss=1.336, eval_loss=1.322, 43 min CPU |
| A5 | LoRA SFT — Optuna sweep (2-4 configs) | DEFERRED | | Spec requires sweep; only 1 config run |
| A5 | LoRA SFT — MLflow tracking + MinIO artifacts | DEFERRED | | Not started |
| A5 | QLoRA config | DEFERRED | | Documented in learning doc only, no code |
| A6 | Recovery — data generation | DONE | `uv run pytest tests/unit/test_recovery.py` | v2 targeted + hard negatives, 3 dataset strategies. 7 tests. |
| A6 | Recovery — actual experiment (train + measure) | DEFERRED | | Never run; no results in results/*.json |
| A6 | Recovery — experiment report | DEFERRED | | docs/experiments/contract-recovery.md not written |
| A7 | Registry — local file-based | DONE | `uv run pytest tests/unit/test_registry.py` | 13 tests |
| A7 | Registry — MLflow with champion/candidate | DEFERRED | | Spec requires MLflow; using JSON file instead |
| A7 | Registry — promotion gates run on real metrics | DEFERRED | | Gate code exists but never run on actual results |
| A7 | Registry — Cosign signing | DEFERRED | | Not started |

## Track B: Platform

| Step | Component | Status | Notes |
|------|-----------|--------|-------|
| B1–B7 | All platform components | DEFERRED | Not started |

## Technology Map — Actual vs Spec

| Tool | Spec Status | Actual Status | Notes |
|------|-------------|---------------|-------|
| Polars, Parquet | Runs for real | DEFERRED | Dataset uses plain Python lists |
| Great Expectations | Runs for real | DEFERRED | No validation rules written |
| MinHash | Runs for real | DEFERRED | No dedup implemented |
| DVC + MinIO | Runs for real | DEFERRED | No versioning configured |
| MLflow | Runs for real | DEFERRED | Local JSON registry used instead |
| Optuna | Runs for real | DEFERRED | No sweep implemented |
| oasdiff | Runs for real | DEFERRED | Only custom differ built |
| sentence-transformers | Runs for real | DEFERRED | Not yet consumed |
| Cosign | Runs for real | DEFERRED | Not started |
| scikit-learn, XGBoost | Runs for real | DEFERRED | Not yet consumed |

## Results (from results/*.json)

| Run | Metric | Value | CI 95% | File |
|-----|--------|-------|--------|------|
| baseline_rule_based | task_success | 27.3% | [0.0%, 54.5%] | results/baseline_rule_based.json |
| baseline_rule_based | tool_selection | 54.5% | [27.3%, 81.8%] | results/baseline_rule_based.json |
| baseline_random | task_success | 0.0% | [0.0%, 0.0%] | results/baseline_random.json |
| baseline_first_tool | task_success | 0.0% | [0.0%, 0.0%] | results/baseline_first_tool.json |
| sft_lora_smoke_test | train_loss | 1.336 | — | results/sft_lora_smoke_test.json |
| sft_lora_smoke_test | eval_loss | 1.322 | — | results/sft_lora_smoke_test.json |

Note: All baselines run on only 11 eval examples. CIs are very wide. Must re-run on 400+ examples.

## Time Log

| Date | Duration | Work Done |
|------|----------|-----------|
| 2026-12-08 | ~6h | A0-A7 initial build (partial), Colab runner, CI fixes |
