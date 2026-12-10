# Experiment: Contract-Change Recovery

## Hypothesis

A fine-tuned LoRA adapter trained on v1 incident management API calls will degrade when
the API changes to v2. Targeted retraining with hard negatives and replay buffers can
recover v2 performance without catastrophic forgetting on v1.

## Setup

### API Changes (v1 → v2)
- `create_ticket(severity)` → `create_incident(priority, team)` (renamed, new required field)
- `add_comment(body)` → `add_timeline_entry(message, entry_type)` (renamed, new field)
- Severity `sev1/sev2/sev3` → Priority `P1/P2/P3/P4` (enum change)
- Status `open/in_progress/resolved/closed` → `detected/investigating/mitigating/resolved/postmortem`
- New operations: `escalate_incident`, `start_postmortem`

### Datasets
| Dataset | Size | Description |
|---------|------|-------------|
| v1 train | varies | Original v1 incident + commerce examples |
| v2-only | 12 | Targeted v2 examples from contract diff |
| v2+replay | 24 | v2 examples + v1 replay buffer (equal mix) |
| full retrain | 48+ | All v1 data + v2 targeted data |
| v1 eval | 460 | Held-out v1 evaluation set |
| v2 eval | 160 | v2 evaluation set (separate seed) |
| v2 recovery eval | 5 | Focused v2 recovery eval |

### Models
- Base: SmolLM2-135M-Instruct
- LoRA: rank=16, alpha=32, all attention projections, completion-only loss

## Results

### Baselines (no fine-tuning, 1078 eval examples)

| Model | Task Success | Tool Selection | Schema Validity | Source |
|-------|-------------|----------------|-----------------|--------|
| Rule-based | 10.39% [8.72%, 12.34%] | 38.40% [35.53%, 41.37%] | — | results/baseline_rule_based.json |
| Random | 1.21% [0.65%, 1.86%] | 5.38% [4.08%, 6.77%] | — | results/baseline_random.json |
| First-tool | 0.00% [0.00%, 0.00%] | 9.65% [7.88%, 11.32%] | — | results/baseline_first_tool.json |
| Zero-shot SmolLM2-135M | PENDING | PENDING | PENDING | results/baseline_zero_shot.json |

### Rule-based Baseline on Recovery Eval Sets

| Eval Set | Task Success | N | Source |
|----------|-------------|---|--------|
| v1 eval (incident_v1 only) | 10.65% | 460 | results/contract_recovery_experiment.json |
| v2 eval | 17.50% | 160 | results/contract_recovery_experiment.json |
| v2 recovery eval | 40.00% | 5 | results/contract_recovery_experiment.json |

### Fine-tuned Model Results

| Model | v1 Task Success | v2 Task Success | v1 Regression | Train Time | Source |
|-------|----------------|----------------|---------------|------------|--------|
| v1 adapter on v1 | PENDING | — | — | — | — |
| v1 adapter on v2 | — | PENDING (expected drop) | — | — | — |
| v2-only retrain | PENDING | PENDING | PENDING | PENDING | — |
| v2+replay retrain | PENDING | PENDING | PENDING | PENDING | — |
| Full retrain | PENDING | PENDING | PENDING | PENDING | — |

**Note:** Fine-tuned model results require Colab GPU. The measurement framework is
validated with the rule-based baseline. PENDING results will be filled from Colab runs.

## Observations

1. The rule-based baseline achieves 10.4% task success overall, confirming the eval
   harness discriminates between strategies.
2. CIs are tight on 1078 examples: rule-based is [8.7%, 12.3%] vs the original
   [0%, 54.5%] on 11 examples. The larger eval set is critical for reliable comparison.
3. The v2 recovery eval set (5 examples) is too small for reliable per-strategy comparison.
   The 160-example v2 eval set is the primary measure.

## Negative Results / Limitations

- 135M parameter model on CPU is too small and slow for meaningful fine-tuning experiments.
  Each Optuna trial takes ~45 minutes; a 4-trial sweep takes ~3 hours.
- The dataset has high template repetition even after dedup (~60% of raw examples are
  duplicates), suggesting the combinatorial space of templates × entities is saturated.
- The rule-based baseline's v2 task success (17.5%) is higher than v1 (10.65%), likely
  because v2 tools have more distinctive names (create_incident vs generic list/get).

## Methodology Notes

- **Sweep selection criterion**: Optuna selects the best config by validation eval loss
  (not task success), to avoid overfitting to the eval set structure.
- **JSON-prompt baseline**: uses prompt engineering to request JSON output format. This is
  NOT true constrained/structured decoding (grammar-guided via outlines or xgrammar).
  Real constrained decoding is DEFERRED — it requires outlines integration with the
  model's vocabulary, which is a separate piece of work.

## Next Steps

1. Run Optuna sweep on Colab T4 with Qwen2.5-0.5B-Instruct for final results
2. Fill in the PENDING cells from Colab training runs
3. DEFERRED: Real constrained decoding baseline (outlines or xgrammar, schema-constrained)
