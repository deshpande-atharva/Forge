# FORGE Status

Last updated: 2026-12-09

## Track A: ML

| Step | Component | Status | Test Command | Notes |
|------|-----------|--------|-------------|-------|
| A0 | Foundation | DONE | `uv run pytest tests/unit/test_config.py tests/unit/test_seeding.py tests/unit/test_run_metadata.py` | Config, seeding, metadata, CI, Docker Compose |
| A1 | Sandbox environments | DONE | `uv run pytest tests/unit/test_sandbox.py` | 3 domains, 33 endpoints, MCP tools, OpenAPI specs. 36 tests. |
| A2 | Contract compiler | DONE | `uv run pytest tests/unit/test_contract_compiler.py` | Normalizer + semantic differ. 16 tests. oasdiff deferred. |
| A3 | Dataset — augmentation + pipeline | DONE | `uv run pytest tests/unit/test_augmentor.py` | 3007 train, 756 eval, 160 v2 eval. MinHash dedup, validation, Parquet. 13 tests. |
| A3 | Dataset — DVC + MinIO versioning | DEFERRED | | Pipeline saves Parquet locally; DVC remote not configured |
| A4 | Eval harness + baselines (rule-based) | DONE | `uv run pytest tests/unit/test_evaluation.py` | 6 metrics, bootstrap 95% CI, per-category. 19 tests. |
| A4 | Baseline — zero-shot SmolLM2-135M | BLOCKED | | CPU inference too slow (~60s/example). Needs Colab. |
| A4 | Baseline — JSON-prompt | DONE | | Prompt-engineered JSON output (not real constrained decoding) |
| A4 | Baseline — constrained decoding (outlines/xgrammar) | DEFERRED | | Requires grammar-guided generation integration |
| A4 | BFCL subset | DEFERRED | | Not started |
| A5 | LoRA SFT pipeline | DONE | `uv run pytest tests/unit/test_training.py` | TRL+PEFT, completion-only loss. 8 tests. |
| A5 | 10-step smoke test | DONE | | train_loss=1.336, eval_loss=1.322 (43 min CPU) |
| A5 | Optuna sweep | PARTIAL | | Code written (`ml/training/sweep.py`), not yet run. Needs Colab. |
| A5 | MLflow tracking | DEFERRED | | Local results only, no MLflow integration |
| A6 | Recovery data generation | DONE | `uv run pytest tests/unit/test_recovery.py` | 7 tests. |
| A6 | Recovery experiment | PARTIAL | | Framework validated with rule-based baseline. Training runs need Colab. |
| A6 | Experiment report | DONE | | `docs/experiments/contract-recovery.md` with available results |
| A7 | Registry + promotion gates | DONE | `uv run pytest tests/unit/test_registry.py` | Local file registry, 3-check gate. 13 tests. |
| A7 | MLflow registry | DEFERRED | | Using local JSON file instead |

## Results (from results/*.json)

| Run | Metric | Value | CI 95% | N | File |
|-----|--------|-------|--------|---|------|
| baseline_rule_based | task_success | 10.39% | [8.72%, 12.34%] | 1078 | results/baseline_rule_based.json |
| baseline_rule_based | tool_selection | 38.40% | [35.53%, 41.37%] | 1078 | results/baseline_rule_based.json |
| baseline_random | task_success | 1.21% | [0.65%, 1.86%] | 1078 | results/baseline_random.json |
| baseline_first_tool | task_success | 0.00% | [0.00%, 0.00%] | 1078 | results/baseline_first_tool.json |
| baseline_zero_shot | task_success | BLOCKED (CPU too slow) | — | — | — |
| sft_lora_smoke_test | train_loss | 1.336 | — | 36 | results/sft_lora_smoke_test.json |
| sft_lora_smoke_test | eval_loss | 1.322 | — | 11 | results/sft_lora_smoke_test.json |
| recovery (rule-based v1) | task_success | 10.65% | — | 460 | results/contract_recovery_experiment.json |
| recovery (rule-based v2) | task_success | 17.50% | — | 160 | results/contract_recovery_experiment.json |

## What Needs Colab GPU

These items are built and tested but need GPU inference/training time:
1. Zero-shot SmolLM2-135M baseline (or Qwen2.5-0.5B) on eval set
2. Optuna sweep (4 trials × ~30 steps each)
3. Full LoRA SFT training with best config
4. Contract-recovery experiment: 3 recovery strategies trained and evaluated
5. Promotion gate run on actual trained adapter metrics

## Time Log

| Date | Duration | Work Done |
|------|----------|-----------|
| 2026-12-08 | ~6h | A0-A7 initial build, Colab runner, CI |
| 2026-12-09 | ~4h | Audit, dataset scaling (3k+), full baselines, experiment framework |
