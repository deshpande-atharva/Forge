"""Tests for the Colab runner notebook.

Validates structure, no saved outputs, and nbformat compliance.
Runs in CI and pre-commit.
"""

from __future__ import annotations

from pathlib import Path

import nbformat

NOTEBOOK_PATH = Path("notebooks/colab_runner.ipynb")
MIN_CELLS = 14  # 7 markdown + 7 code minimum


class TestNotebook:
    def setup_method(self) -> None:
        assert NOTEBOOK_PATH.exists(), f"Notebook not found: {NOTEBOOK_PATH}"
        self.nb = nbformat.read(str(NOTEBOOK_PATH), as_version=4)

    def test_nbformat_valid(self) -> None:
        """Notebook passes nbformat validation."""
        nbformat.validate(self.nb)

    def test_minimum_cell_count(self) -> None:
        """Notebook has at least the required cells."""
        assert len(self.nb.cells) >= MIN_CELLS, (
            f"Notebook has {len(self.nb.cells)} cells, need at least {MIN_CELLS}. "
            "The notebook may have been overwritten by Colab auto-save."
        )

    def test_no_saved_outputs(self) -> None:
        """No code cell has saved outputs or execution counts."""
        for i, cell in enumerate(self.nb.cells):
            if cell.cell_type == "code":
                assert cell.outputs == [], (
                    f"Cell {i} has saved outputs. Clear all outputs before committing."
                )
                assert cell.execution_count is None, (
                    f"Cell {i} has execution_count={cell.execution_count}. "
                    "Clear all outputs before committing."
                )

    def test_has_required_sections(self) -> None:
        """Notebook has all required section headings."""
        all_source = "\n".join(
            "".join(c.source) if isinstance(c.source, list) else c.source
            for c in self.nb.cells
            if c.cell_type == "markdown"
        )
        required = [
            "Mount Drive",
            "Install deps",
            "Verify GPU",
            "Preflight",
            "Timing",
            "Job queue",
            "Download",
        ]
        for section in required:
            assert section.lower() in all_source.lower(), f"Missing section: {section}"

    def test_has_code_cells(self) -> None:
        """Notebook has code cells (not just markdown)."""
        code_cells = [c for c in self.nb.cells if c.cell_type == "code"]
        assert len(code_cells) >= 7, f"Only {len(code_cells)} code cells, need at least 7"
