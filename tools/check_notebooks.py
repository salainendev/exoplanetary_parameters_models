"""Validate saved notebooks and compile their Python cells without executing them."""

import sys
from pathlib import Path

import nbformat


def check(path):
    notebook = nbformat.read(path, as_version=4)
    nbformat.validate(notebook)
    for index, cell in enumerate(notebook.cells, 1):
        if cell.cell_type == "code":
            compile(cell.source, f"{path}, cell {index}", "exec")
            if cell.outputs or cell.execution_count is not None:
                raise ValueError(
                    f"{path}, cell {index}: clear all outputs before committing"
                )


if __name__ == "__main__":
    for path in map(Path, sys.argv[1:]):
        check(path)
