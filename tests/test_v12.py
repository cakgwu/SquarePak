"""Tests for V1.2: rotation refinement and the per-puzzle report."""
import csv

import pytest

from squarepak.analysis import analyze, write_report
from squarepak.optimizers.rotation import refine_rotations
from squarepak.packing.grid import grid
from squarepak.validation.checks import validate


def test_rotation_refiner_preserves_validity():
    """refine_rotations keeps a packing valid and never larger."""
    p=grid(4)
    q=refine_rotations(p,maxiter=3)
    assert validate(q,tolerance=0.0).valid
    assert validate(q).side <= validate(p).side+1e-9


def test_report_missing_grid(tmp_path):
    """The report marks missing puzzles as the grid penalty and writes one row per n.

    Args:
        tmp_path (pathlib.Path): pytest's temporary folder for portfolios and output files.
    """
    rows=analyze({1:grid(1)},max_n=3)
    assert rows[0]['present'] is True
    assert rows[2]['source']=='missing:grid-penalty'
    score,_=write_report({1:grid(1)},tmp_path/'report.csv',max_n=3)
    assert score>=0
    with (tmp_path/'report.csv').open() as f:
        assert len(list(csv.DictReader(f)))==3


def test_invalid_range():
    """A report beyond n = 1000 is rejected."""
    with pytest.raises(ValueError): analyze({},max_n=1001)
