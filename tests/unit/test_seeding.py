"""Tests for global seeding."""

from __future__ import annotations

import random

from ml.core.config import SeedConfig
from ml.core.seeding import seed_everything


def test_seed_determinism() -> None:
    """Same seed produces same random sequence."""
    cfg = SeedConfig(global_seed=42)
    seed_everything(cfg)
    a = [random.random() for _ in range(10)]
    seed_everything(cfg)
    b = [random.random() for _ in range(10)]
    assert a == b


def test_different_seeds_differ() -> None:
    """Different seeds produce different sequences."""
    seed_everything(SeedConfig(global_seed=42))
    a = random.random()
    seed_everything(SeedConfig(global_seed=99))
    b = random.random()
    assert a != b
