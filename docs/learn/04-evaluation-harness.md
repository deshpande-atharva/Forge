# 04 - Evaluation Harness and Baselines

## Concept

Evaluating a tool-calling model requires more than string matching. We need to:
1. **Execute** the predicted tool calls against a real (sandbox) API.
2. **Verify** the final state matches expectations.
3. **Report** multiple metrics with statistical confidence intervals.
4. **Compare** against baselines to know if fine-tuning is worth it.

## How This Code Implements It

### Executor (`ml/evaluation/executor.py`)
- Maps tool names to HTTP routes for each sandbox domain.
- Executes tool calls sequentially against a fresh sandbox (reset before each sequence).
- Returns execution results and state diffs for verification.
- Handles path parameters, query parameters, and request bodies automatically.
- Mixed-domain execution routes calls to the appropriate sandbox.

### Metrics (`ml/evaluation/metrics.py`)
Six metrics per example:
1. **Schema validity** — are all predicted tool names in the catalog?
2. **Tool selection accuracy** — do predicted tool names match expected, in order?
3. **Argument exact match** — do all arguments match (excluding dynamic `{prev.id}`)?
4. **Task success** — do all calls execute successfully AND select the right tools?
5. **Hallucinated call rate** — did the model call a tool not in the catalog?
6. **Clarification correctness** — did the model correctly ask for clarification or refuse?

Each metric has a **bootstrap 95% CI** (1000 resamples). This is critical with small eval
sets because point estimates are misleading — a 27% task success rate on 11 examples could
be anywhere from 0% to 55%.

### Baselines (`ml/evaluation/baselines.py`)
- **Rule-based**: keyword matching to find tools, regex to extract arguments.
- **Random**: uniformly random tool selection with empty arguments.
- **First-tool**: always picks the first tool in the catalog.

### Results (from `results/*.json`)
| Baseline | Task Success | Tool Selection | Schema Validity |
|----------|-------------|----------------|-----------------|
| Rule-based | 27.3% [0.0%, 54.5%] | 54.5% [27.3%, 81.8%] | 72.7% |
| Random | 0.0% | 0.0% | 100% (always valid) |
| First-tool | 0.0% | 9.1% [0.0%, 27.3%] | 100% |

The rule-based baseline achieves partial success, confirming the eval harness works
and that the task is non-trivial. Random and first-tool baselines are near zero, showing
the metrics have discriminative power.

## Alternatives and Trade-offs

| Choice | Alternative | Why |
|--------|------------|-----|
| Execution-based eval | String matching | Execution catches side effects (stock changes, state transitions) that string matching misses. It also validates the full pipeline, not just format. |
| Bootstrap CI | Exact binomial CI | Bootstrap is non-parametric and works for any metric distribution. With 11 examples, the CIs are wide — this is honest reporting, not a bug. |
| Multiple baselines | Just one | Different baselines test different failure modes. Random shows metric discrimination. Rule-based shows what simple heuristics achieve. First-tool shows catalog ordering effects. |
| Sequential execution | Parallel | Sequential matches how models generate tool calls. Parallel execution would require dependency analysis and is unnecessary for evaluation correctness. |

## Interview Questions

### Q1: Why are bootstrap confidence intervals important for model evaluation?
**A:** With small evaluation sets (11-400 examples), point estimates are noisy. A model
scoring 50% task success on 11 examples could have a true rate anywhere from 20-80%.
Bootstrap CIs make this uncertainty visible. They work by resampling the results with
replacement 1000 times and computing the metric for each resample. The 2.5th and 97.5th
percentiles give the 95% CI. This prevents over-claiming: you can't say "model A (50%)
beats model B (45%)" if their CIs overlap. It also guides dataset sizing — if CIs are
too wide, you need more eval examples.

### Q2: What's the difference between tool selection accuracy and task success?
**A:** Tool selection accuracy checks if the model picked the right tool(s) in the right
order, regardless of arguments. Task success is stricter: the model must pick the right
tools AND provide arguments that make the sandbox API calls succeed. A model might select
`create_ticket` correctly (tool selection = 1) but pass `{"severity": "critical"}` instead
of `"sev1"`, causing an API error (task success = 0). Task success is the metric that
matters for production — it measures end-to-end correctness.

### Q3: How would you handle evaluation for multi-step tasks where later calls depend on earlier results?
**A:** Our dataset uses `{prev.id}` placeholders for dynamic references (e.g., the ID of a
newly created ticket). During evaluation, the executor runs calls sequentially and could
substitute actual returned IDs. Currently, we skip these placeholders during argument
matching. For full evaluation, you'd: (1) execute the gold sequence to get expected IDs,
(2) execute the predicted sequence, (3) compare final states rather than individual call
arguments. This state-based comparison is more robust because multiple call sequences can
produce equivalent final states.
