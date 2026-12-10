"""Tests for runner notebooks (Colab and Kaggle).

Validates structure, no saved outputs, and nbformat compliance.
Runs in CI and pre-commit.
"""

from __future__ import annotations

import nbformat
import pytest

NOTEBOOKS = [
    (
        "notebooks/colab_runner.ipynb",
        14,
        [
            "Mount Drive",
            "Install deps",
            "Verify GPU",
            "Preflight",
            "Timing",
            "Job queue",
            "Download",
        ],
    ),
    (
        "notebooks/kaggle_runner.ipynb",
        16,
        [
            "Clone repo",
            "Restore",
            "Install deps",
            "Verify GPU",
            "Preflight",
            "Timing",
            "Job queue",
            "Download",
        ],
    ),
]


@pytest.mark.parametrize("path,min_cells,sections", NOTEBOOKS, ids=["colab", "kaggle"])
class TestNotebook:
    def test_nbformat_valid(self, path: str, min_cells: int, sections: list[str]) -> None:
        nb = nbformat.read(path, as_version=4)
        nbformat.validate(nb)

    def test_minimum_cell_count(self, path: str, min_cells: int, sections: list[str]) -> None:
        nb = nbformat.read(path, as_version=4)
        assert len(nb.cells) >= min_cells, (
            f"{path} has {len(nb.cells)} cells, need {min_cells}. "
            "May have been overwritten by auto-save."
        )

    def test_no_saved_outputs(self, path: str, min_cells: int, sections: list[str]) -> None:
        nb = nbformat.read(path, as_version=4)
        for i, cell in enumerate(nb.cells):
            if cell.cell_type == "code":
                assert cell.outputs == [], f"{path} cell {i} has saved outputs"
                assert cell.execution_count is None, f"{path} cell {i} has execution_count"

    def test_has_required_sections(self, path: str, min_cells: int, sections: list[str]) -> None:
        nb = nbformat.read(path, as_version=4)
        all_source = "\n".join(
            "".join(c.source) if isinstance(c.source, list) else c.source
            for c in nb.cells
            if c.cell_type == "markdown"
        )
        for section in sections:
            assert section.lower() in all_source.lower(), f"{path}: missing section '{section}'"

    def test_has_code_cells(self, path: str, min_cells: int, sections: list[str]) -> None:
        nb = nbformat.read(path, as_version=4)
        code_cells = [c for c in nb.cells if c.cell_type == "code"]
        assert len(code_cells) >= 7, f"{path}: only {len(code_cells)} code cells"
