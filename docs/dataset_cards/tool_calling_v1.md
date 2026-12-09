# FORGE Tool-Calling Dataset Card

## Overview
- **Train examples**: 3007
- **Eval examples**: 756
- **V2 eval examples**: 160
- **Total**: 3923

## Deduplication
- Train duplicates removed: 4915
- Eval duplicates removed: 322

## File Hashes
- eval.parquet: `c6fdfef3619ce531`
- train.parquet: `75ac728c470dd16e`
- v2_eval.parquet: `723681e2a1d5f68e`

## Train Split by Category

| Category | Count |
|----------|-------|
| adversarial | 11 |
| ambiguous | 32 |
| hard_negative | 138 |
| long_catalog | 278 |
| missing_param | 55 |
| parallel | 267 |
| schema_evolution | 457 |
| sequential_multi | 548 |
| single_tool | 1129 |
| unavailable_tool | 92 |

## Eval Split by Category

| Category | Count |
|----------|-------|
| adversarial | 8 |
| ambiguous | 14 |
| hard_negative | 63 |
| long_catalog | 49 |
| missing_param | 27 |
| parallel | 52 |
| schema_evolution | 81 |
| sequential_multi | 130 |
| single_tool | 303 |
| unavailable_tool | 29 |

## Train Split by Domain

| Domain | Count |
|--------|-------|
| commerce | 786 |
| incident_v1 | 1486 |
| incident_v2 | 457 |
| mixed | 278 |

## Eval Split by Domain

| Domain | Count |
|--------|-------|
| commerce | 296 |
| incident_v1 | 330 |
| incident_v2 | 81 |
| mixed | 49 |

## Validation
- Train validation: PASSED
- Eval validation: PASSED

## Generation
- Method: parametric augmentation from hand-written templates
- Entity pools: 20 people, 25 titles, 8 teams, 20 products, 15 customers
- Phrasing templates: 5-7 per tool operation
- Split: by template_id per category (no phrasing leakage)
- Dedup: MinHash LSH (threshold=0.8, 128 permutations)

## Intended Use
Training and evaluating tool-calling language models for API interaction.
Examples are executable against the FORGE sandbox environments.