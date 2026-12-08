# 02 - Contract Compiler

## Concept

The contract compiler normalizes tool definitions from different sources (OpenAPI specs,
MCP tool definitions, raw JSON Schema) into a unified catalog, then diffs two catalog
versions to produce a machine-readable breaking-change report. This is the bridge between
"an API changed" and "here's exactly what the model needs to relearn."

## How This Code Implements It

### Normalizer (`ml/contract_compiler/normalizer.py`)
- Takes OpenAPI specs or MCP tool lists and produces a `ToolCatalog`.
- Each tool becomes a `NormalizedTool` with a flat parameter list (name, type, required,
  enum values, description).
- OpenAPI normalization resolves `$ref` references, extracts both path parameters and
  request body fields, and derives operation names from `operationId` or the path structure.

### Differ (`ml/contract_compiler/differ.py`)
Compares two catalogs and detects:
- **Tool added/removed** — straightforward set difference.
- **Tool renamed** — fuzzy matching using weighted name similarity (0.3), parameter overlap
  Jaccard index (0.4), and description similarity (0.3). Threshold: 0.4.
- **Parameter changes** — added (breaking if required), removed (always breaking), type
  changed (breaking), required changed (breaking if became required), enum values changed
  (breaking if values removed).

### Models (`ml/contract_compiler/models.py`)
- `ToolCatalog`: versioned collection of normalized tools.
- `BreakingChangeReport`: structured diff with change classification and human-readable summary.
- Each `ContractChange` has a `breaking` flag, the specific change type, and before/after values.

## Alternatives and Trade-offs

| Choice | Alternative | Why |
|--------|------------|-----|
| Custom differ | oasdiff (OpenAPI-specific) | oasdiff only works with OpenAPI; we also need MCP diffs. The custom differ handles both. oasdiff can be added later as an external validation check. |
| Fuzzy rename detection | Manual rename mapping | Automatic detection scales to arbitrary API changes. The weighted scoring (name + params + desc) catches renames even when names change significantly. |
| Flat parameter list | Nested schema preservation | Flat params are simpler for the model to reason about and for the diff engine to compare. We lose nested object structure, but our sandbox APIs don't use deep nesting. |
| Threshold = 0.4 | Higher or lower | Empirically tuned: 0.5 missed `create_ticket→create_incident` (score 0.49) because parameter overlap is low when fields are renamed alongside the tool. 0.4 catches it without false positives on our catalog sizes. |

## Interview Questions

### Q1: Why is detecting renames important for model retraining?
**A:** Without rename detection, a renamed tool appears as one removal and one addition.
The model would need to unlearn the old tool and learn the new one from scratch. With
rename detection, we know the new tool is functionally similar to the old one, so we can
generate targeted training data that maps old-style requests to new-style calls, include
hard negatives that use the old name (to teach the model NOT to use it), and measure
regression specifically on the renamed tool's functionality. This is more efficient than
full retraining and reduces catastrophic forgetting.

### Q2: How would you extend this to detect semantic breaking changes?
**A:** The current differ is purely structural (names, types, enums). Semantic changes
could include: a field's meaning changed (e.g., "id" now refers to a different entity),
response format changed, error codes changed, or a tool's side effects changed. To detect
these, you could: (1) compare tool descriptions using embedding similarity, (2) execute
the same call sequence against both versions and compare state diffs, (3) use an LLM to
classify whether a description change implies a behavioral change. Option 2 is what our
sandbox enables — we can literally run the same test suite against v1 and v2 and see
where behaviors diverge.

### Q3: What's the Jaccard index and why use it for parameter overlap?
**A:** Jaccard index = |A ∩ B| / |A ∪ B|, the ratio of shared elements to total unique
elements. For parameter overlap, A is the old tool's parameter names and B is the new
tool's. It's a good fit because: (1) it's symmetric — rename detection shouldn't depend
on which version is "old", (2) it handles different-sized parameter lists naturally, (3)
a score of 0 means completely different parameters, 1 means identical parameter names.
We weight it at 0.4 (highest) because parameter structure is the strongest signal that two
tools serve the same purpose, even if the name and description changed.
