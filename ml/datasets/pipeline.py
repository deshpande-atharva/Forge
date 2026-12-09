"""End-to-end dataset pipeline: generate → dedup → validate → save.

Produces train, eval, and v2_eval Parquet files plus a dataset card.
"""

from __future__ import annotations

import hashlib
import json
from pathlib import Path
from typing import Any

import polars as pl

from ml.datasets.augmentor import generate_augmented_dataset
from ml.datasets.dedup import dedup_examples
from ml.datasets.models import TrainingExample
from ml.datasets.validation import DatasetValidationReport, validate_dataset


def examples_to_polars(examples: list[TrainingExample]) -> pl.DataFrame:
    """Convert examples to a Polars DataFrame for Parquet storage."""
    rows = []
    for ex in examples:
        rows.append(
            {
                "id": ex.id,
                "category": ex.category.value,
                "domain": ex.domain,
                "user_request": ex.user_request,
                "tool_catalog_json": json.dumps(ex.tool_catalog),
                "expected_calls_json": json.dumps([c.model_dump() for c in ex.expected_calls]),
                "expected_response_type": ex.expected_response_type,
                "expected_clarification": ex.expected_clarification or "",
                "template_id": ex.template_id,
                "difficulty": ex.difficulty,
                "tags": ",".join(ex.tags),
            }
        )
    return pl.DataFrame(rows)


def compute_parquet_hash(path: Path) -> str:
    """SHA-256 hash of a Parquet file for versioning."""
    return hashlib.sha256(path.read_bytes()).hexdigest()[:16]


def write_dataset_card(
    output_dir: Path,
    train_df: pl.DataFrame,
    eval_df: pl.DataFrame,
    v2_eval_df: pl.DataFrame,
    train_report: DatasetValidationReport,
    eval_report: DatasetValidationReport,
    dedup_removed: dict[str, int],
    hashes: dict[str, str],
) -> None:
    """Write a dataset card with real counts and statistics."""
    train_cats = train_df.group_by("category").len().sort("category")
    eval_cats = eval_df.group_by("category").len().sort("category")
    train_domains = train_df.group_by("domain").len().sort("domain")
    eval_domains = eval_df.group_by("domain").len().sort("domain")

    lines = [
        "# FORGE Tool-Calling Dataset Card",
        "",
        "## Overview",
        f"- **Train examples**: {len(train_df)}",
        f"- **Eval examples**: {len(eval_df)}",
        f"- **V2 eval examples**: {len(v2_eval_df)}",
        f"- **Total**: {len(train_df) + len(eval_df) + len(v2_eval_df)}",
        "",
        "## Deduplication",
        f"- Train duplicates removed: {dedup_removed.get('train', 0)}",
        f"- Eval duplicates removed: {dedup_removed.get('eval', 0)}",
        "",
        "## File Hashes",
    ]
    for name, h in sorted(hashes.items()):
        lines.append(f"- {name}: `{h}`")

    lines.extend(
        [
            "",
            "## Train Split by Category",
            "",
            "| Category | Count |",
            "|----------|-------|",
        ]
    )
    for row in train_cats.iter_rows(named=True):
        lines.append(f"| {row['category']} | {row['len']} |")

    lines.extend(
        [
            "",
            "## Eval Split by Category",
            "",
            "| Category | Count |",
            "|----------|-------|",
        ]
    )
    for row in eval_cats.iter_rows(named=True):
        lines.append(f"| {row['category']} | {row['len']} |")

    lines.extend(
        [
            "",
            "## Train Split by Domain",
            "",
            "| Domain | Count |",
            "|--------|-------|",
        ]
    )
    for row in train_domains.iter_rows(named=True):
        lines.append(f"| {row['domain']} | {row['len']} |")

    lines.extend(
        [
            "",
            "## Eval Split by Domain",
            "",
            "| Domain | Count |",
            "|--------|-------|",
        ]
    )
    for row in eval_domains.iter_rows(named=True):
        lines.append(f"| {row['domain']} | {row['len']} |")

    lines.extend(
        [
            "",
            "## Validation",
            f"- Train validation: {'PASSED' if train_report.passed else 'FAILED'}",
            f"- Eval validation: {'PASSED' if eval_report.passed else 'FAILED'}",
            "",
            "## Generation",
            "- Method: parametric augmentation from hand-written templates",
            "- Entity pools: 20 people, 25 titles, 8 teams, 20 products, 15 customers",
            "- Phrasing templates: 5-7 per tool operation",
            "- Split: by template_id per category (no phrasing leakage)",
            "- Dedup: MinHash LSH (threshold=0.8, 128 permutations)",
            "",
            "## Intended Use",
            "Training and evaluating tool-calling language models for API interaction.",
            "Examples are executable against the FORGE sandbox environments.",
        ]
    )

    card_path = output_dir / "DATASET_CARD.md"
    card_path.write_text("\n".join(lines))


def run_pipeline(
    seed: int = 42,
    output_dir: Path | None = None,
) -> dict[str, Any]:
    """Run the full dataset pipeline.

    Returns a summary dict with counts, hashes, and validation status.
    """
    output_dir = output_dir or Path("data")
    output_dir.mkdir(parents=True, exist_ok=True)

    print("Generating augmented dataset...")
    train, eval_set, v2_eval = generate_augmented_dataset(seed=seed)
    print(f"  Raw: {len(train)} train, {len(eval_set)} eval, {len(v2_eval)} v2_eval")

    # Dedup
    print("Running MinHash dedup...")
    train_deduped, train_removed = dedup_examples(train)
    eval_deduped, eval_removed = dedup_examples(eval_set)
    dedup_removed = {"train": train_removed, "eval": eval_removed}
    print(f"  Removed: {train_removed} train, {eval_removed} eval duplicates")

    # Validate
    print("Validating...")
    train_report = validate_dataset(train_deduped, min_size=3000)
    eval_report = validate_dataset(eval_deduped, min_size=400, min_categories=10)
    print(f"  Train: {train_report.summary().split(chr(10))[0]}")
    print(f"  Eval: {eval_report.summary().split(chr(10))[0]}")

    # Convert to Polars and save as Parquet
    print("Saving to Parquet...")
    train_df = examples_to_polars(train_deduped)
    eval_df = examples_to_polars(eval_deduped)
    v2_eval_df = examples_to_polars(v2_eval)

    train_path = output_dir / "train.parquet"
    eval_path = output_dir / "eval.parquet"
    v2_eval_path = output_dir / "v2_eval.parquet"

    train_df.write_parquet(train_path)
    eval_df.write_parquet(eval_path)
    v2_eval_df.write_parquet(v2_eval_path)

    hashes = {
        "train.parquet": compute_parquet_hash(train_path),
        "eval.parquet": compute_parquet_hash(eval_path),
        "v2_eval.parquet": compute_parquet_hash(v2_eval_path),
    }

    # Dataset card
    write_dataset_card(
        output_dir,
        train_df,
        eval_df,
        v2_eval_df,
        train_report,
        eval_report,
        dedup_removed,
        hashes,
    )
    print(f"  Dataset card: {output_dir / 'DATASET_CARD.md'}")

    summary = {
        "train_count": len(train_deduped),
        "eval_count": len(eval_deduped),
        "v2_eval_count": len(v2_eval),
        "dedup_removed": dedup_removed,
        "train_validation_passed": train_report.passed,
        "eval_validation_passed": eval_report.passed,
        "hashes": hashes,
    }
    print(
        f"\nDone. {summary['train_count']} train, {summary['eval_count']} eval, {summary['v2_eval_count']} v2_eval"
    )
    return summary


if __name__ == "__main__":
    run_pipeline()
