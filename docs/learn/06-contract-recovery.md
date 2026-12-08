# 06 - Contract-Change Recovery

## Concept

When an enterprise API changes, a fine-tuned model that was trained on the old API will
break — it will try to call renamed tools, pass obsolete parameter values, or miss new
required fields. Contract-change recovery is the process of:

1. **Detecting** what changed (via the contract compiler)
2. **Measuring** the performance drop on the new API
3. **Generating** targeted training data that teaches the model the new API
4. **Retraining** with strategies that recover new-API performance without forgetting old skills
5. **Evaluating** both recovery and regression

## How This Code Implements It

### Recovery Data Generation (`ml/training/recovery.py`)
Uses the breaking-change report to generate two types of v2 training data:

**Positive examples**: correct tool calls using v2 tools (create_incident, escalate_incident,
add_timeline_entry, etc.)

**Hard negatives**: requests that use v1-style language ("create a sev1 ticket", "add a
comment") but require v2 tool calls. These teach the model to map old concepts to new tools
rather than hallucinating the old tool names.

### Three Recovery Candidates
1. **v2-only**: trained only on targeted v2 data (fast, risk of forgetting v1)
2. **v2+replay**: v2 data mixed with a replay buffer of v1 examples (balanced)
3. **full retrain**: all v1 + v2 data combined (slowest, most complete)

### Evaluation Strategy
- **v2 recovery**: task success on the v2 eval set (should increase)
- **v1 regression**: task success on the original v1 eval set (should not drop > 2pp)
- **Compute time**: wall-clock training time for each strategy

## Alternatives and Trade-offs

| Choice | Alternative | Why |
|--------|------------|-----|
| Hard negatives with v1 language | Only positive v2 examples | Without hard negatives, the model might still try v1 names when it sees v1-style language. Hard negatives explicitly teach "don't use create_ticket, use create_incident." |
| Replay buffer | Elastic Weight Consolidation (EWC) | Replay is simpler, more interpretable, and works well for small datasets. EWC adds complexity and needs Fisher information computation. |
| Three candidates | Only v2+replay | Comparing all three shows the trade-off: v2-only is cheap but forgets, full retrain is thorough but slow, v2+replay is the sweet spot. This is scientifically honest reporting. |

## Interview Questions

### Q1: What is catastrophic forgetting and how does the replay buffer address it?
**A:** Catastrophic forgetting occurs when a neural network trained on new data overwrites
knowledge from previous training. In our case, training only on v2 data would cause the
model to forget v1 tool-calling patterns, even though some v1 tools are unchanged. The
replay buffer mixes old training examples with new ones during retraining. This forces the
model to maintain performance on old tasks while learning new ones. The key design choice
is the replay ratio — too few old examples and forgetting persists, too many and the model
doesn't learn the new API well enough.

### Q2: Why are hard negatives more valuable than additional positive examples?
**A:** Positive examples teach the model what TO do; hard negatives teach it what NOT to
do. After an API change, the model's most likely error is using the old tool name because
it was strongly reinforced during initial training. A positive example like "create a P1
incident" → create_incident helps, but a hard negative like "create a sev1 ticket" →
create_incident (not create_ticket) directly addresses the confusion point. This is
analogous to contrastive learning — the model learns the decision boundary between old
and new tools, not just the new tool in isolation.

### Q3: How would you decide the optimal replay buffer size?
**A:** Empirically, by measuring the Pareto frontier of v2 recovery vs v1 regression.
Start with a 50/50 mix (equal old/new data), then try ratios like 80/20 and 20/80. Plot
v2 task success vs v1 task success for each ratio. The optimal ratio is the one closest
to the top-right corner (high on both). In practice, the replay buffer should include
examples that are most at risk of being forgotten — especially examples that use tools
that were renamed or that share parameter structure with changed tools.
