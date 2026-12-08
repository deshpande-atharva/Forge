"""Dataset splitting by tool family and template, never random rows.

The spec requires splits by tool family and phrasing template to prevent
data leakage from similar phrasings appearing in both train and eval.
"""

from __future__ import annotations

from collections import defaultdict

from ml.datasets.models import TrainingExample


def split_by_template(
    examples: list[TrainingExample],
    eval_fraction: float = 0.2,
    min_eval: int = 1,
) -> tuple[list[TrainingExample], list[TrainingExample]]:
    """Split examples so no template_id appears in both train and eval.

    Groups by template_id, assigns whole groups to eval until we reach
    the target fraction. Ensures at least min_eval examples per category in eval.
    """
    # Group by category, then by template within category
    by_category: dict[str, dict[str, list[TrainingExample]]] = defaultdict(
        lambda: defaultdict(list)
    )
    for ex in examples:
        by_category[ex.category.value][ex.template_id].append(ex)

    train: list[TrainingExample] = []
    eval_set: list[TrainingExample] = []

    for _category, templates in by_category.items():
        template_ids = sorted(templates.keys())  # deterministic order
        total = sum(len(v) for v in templates.values())
        target_eval = max(min_eval, int(total * eval_fraction))

        eval_count = 0
        eval_templates: set[str] = set()

        # Put the last N templates into eval
        for tid in reversed(template_ids):
            if eval_count >= target_eval:
                break
            eval_templates.add(tid)
            eval_count += len(templates[tid])

        for tid in template_ids:
            if tid in eval_templates:
                eval_set.extend(templates[tid])
            else:
                train.extend(templates[tid])

    return train, eval_set
