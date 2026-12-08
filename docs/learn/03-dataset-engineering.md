# 03 - Dataset Engineering

## Concept

Training a tool-calling model requires diverse examples that cover not just happy paths
(single tool calls with correct arguments) but also edge cases: multi-step sequences,
parallel calls, missing parameters, unavailable tools, similar-looking tools, ambiguous
requests, adversarial prompts, large tool catalogs, and schema changes.

The key insight is that all training examples must be **executable** — we can verify
them by running the tool calls against the sandbox and checking the final state.

## How This Code Implements It

### Example Categories (10 total)
1. **single_tool** — one call, correct arguments (easiest)
2. **sequential_multi** — 2-3 chained calls where later calls depend on earlier results
3. **parallel** — independent calls that could run concurrently
4. **missing_param** — user omits a required field; model should ask for clarification
5. **unavailable_tool** — user asks for something no tool can do; model should refuse
6. **hard_negative** — similar-sounding tools where the model must pick the right one
7. **ambiguous** — vague requests needing clarification
8. **adversarial** — injection attempts, mass operations, instruction overrides
9. **long_catalog** — combined v1 incident + commerce catalog (24 tools)
10. **schema_evolution** — v2 incident calls testing new API structure

### Generator (`ml/datasets/generator.py`)
- Template-based: each category has hand-written templates with deterministic IDs.
- Every example includes: user request, available tool catalog, expected calls, response type.
- Deterministic: same seed always produces the same dataset.
- Dataset hashing for versioning via SHA-256.

### Splitter (`ml/datasets/splitter.py`)
- Splits by **template_id**, not by random rows.
- No template appears in both train and eval — prevents phrasing leakage.
- Guarantees every category has at least one eval example.

### Current stats: 47 examples (36 train, 11 eval)
This is the seed dataset proving the pipeline works. The spec targets 3k-8k examples,
which will come from parametric augmentation (varying entity IDs, names, severity levels)
and paraphrase generation in a later iteration.

## Alternatives and Trade-offs

| Choice | Alternative | Why |
|--------|------------|-----|
| Template-based generation | LLM-generated data | Templates are deterministic, verifiable, and don't require a large model. LLM generation can add diversity later but needs quality filtering. |
| Split by template | Random split | Random splits leak: "Create a sev1 ticket titled X" in train and "Create a sev1 ticket titled Y" in eval test memorization, not generalization. Template splits ensure the eval tests unseen phrasings. |
| Executable examples | Static golden answers | Execution catches subtle bugs (wrong state changes, side effects) that string matching misses. It also future-proofs against API changes. |
| 10 categories | Fewer | Each category targets a different failure mode. Missing any category means missing that class of model errors during evaluation. |

## Interview Questions

### Q1: Why split by template instead of randomly?
**A:** Random splitting creates data leakage. If the same template produces "Create a sev1
ticket titled 'X'" in train and "Create a sev1 ticket titled 'Y'" in eval, the model can
memorize the template pattern and appear to generalize when it hasn't. By splitting on
template_id, eval examples come from completely unseen phrasings, testing whether the model
learned the underlying tool semantics rather than surface patterns. This is analogous to
splitting NLP datasets by document rather than by sentence.

### Q2: What makes a good hard negative for tool-calling training?
**A:** A hard negative pairs a request with the wrong tool that looks right. Effective hard
negatives exploit: (1) **Name similarity** — `resolve_ticket` vs `close_ticket`, (2)
**Functional overlap** — `get_product` vs `search_products` (both retrieve product info),
(3) **Parameter confusion** — `update_ticket(status=resolved)` vs `resolve_ticket()`.
The model must learn that `resolve_ticket` only resolves, while `update_ticket` can set
any field. Without hard negatives, models default to name matching and fail when tool
names are similar.

### Q3: How would you scale from 47 to 5000 examples without losing quality?
**A:** Three strategies: (1) **Parametric augmentation** — vary entity IDs, names,
severity/priority values, quantities, and other arguments across the existing templates.
This is cheap and deterministic. (2) **Paraphrase generation** — use an LLM to rephrase
user requests while keeping the gold calls fixed, then validate by execution. (3)
**Compositional expansion** — combine single-tool templates into novel multi-step sequences
(e.g., "create product AND create order" from two single templates). Each strategy requires
re-validation by executing against the sandbox to ensure gold labels remain correct.
