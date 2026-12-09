"""MinHash deduplication for training examples.

Two-pass dedup:
1. Exact dedup: remove examples with identical (request, domain, calls).
2. Near-dedup: MinHash LSH within each category to catch paraphrase-level
   duplicates without cross-category false positives.
"""

from __future__ import annotations

from collections import defaultdict

from datasketch import MinHash, MinHashLSH

from ml.datasets.models import TrainingExample


def _text_to_shingles(text: str, k: int = 5) -> set[str]:
    """Convert text to character k-shingles."""
    text = text.lower().strip()
    if len(text) < k:
        return {text}
    return {text[i : i + k] for i in range(len(text) - k + 1)}


def _make_minhash(text: str, num_perm: int = 128) -> MinHash:
    """Create a MinHash from text."""
    m = MinHash(num_perm=num_perm)
    for shingle in _text_to_shingles(text):
        m.update(shingle.encode("utf-8"))
    return m


def dedup_examples(
    examples: list[TrainingExample],
    threshold: float = 0.9,
    num_perm: int = 128,
) -> tuple[list[TrainingExample], int]:
    """Remove duplicate examples.

    Pass 1: exact dedup on (request + domain + call arguments).
    Pass 2: MinHash near-dedup within each category on user_request.

    Returns (deduplicated_examples, num_removed).
    """
    # Pass 1: exact dedup
    seen_exact: set[str] = set()
    after_exact: list[TrainingExample] = []
    for ex in examples:
        calls_key = "|".join(
            f"{c.tool_name}({','.join(f'{k}={v}' for k, v in sorted(c.arguments.items()))})"
            for c in ex.expected_calls
        )
        key = f"{ex.domain}|{ex.user_request}|{calls_key}"
        if key not in seen_exact:
            seen_exact.add(key)
            after_exact.append(ex)
    exact_removed = len(examples) - len(after_exact)

    # Pass 2: MinHash near-dedup within each category
    by_cat: dict[str, list[TrainingExample]] = defaultdict(list)
    for ex in after_exact:
        by_cat[ex.category.value].append(ex)

    near_removed = 0
    final: list[TrainingExample] = []
    for _cat, cat_examples in sorted(by_cat.items()):
        if len(cat_examples) < 10:
            final.extend(cat_examples)
            continue

        lsh = MinHashLSH(threshold=threshold, num_perm=num_perm)
        for ex in cat_examples:
            mh = _make_minhash(ex.user_request, num_perm=num_perm)
            result = lsh.query(mh)
            if not result:
                lsh.insert(ex.id, mh)
                final.append(ex)
            else:
                near_removed += 1

    return final, exact_removed + near_removed
