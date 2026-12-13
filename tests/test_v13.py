"""Tests for V1.3 constructive seeds (the n = 5 diamond and the grid fallback)."""
import pytest

from squarepak.packing.constructive import constructive_seed, five_square_seed
from squarepak.packing.grid import grid
from squarepak.portfolio.store import load_portfolio, save_best
from squarepak.scoring import contribution
from squarepak.validation.checks import validate


def test_five_seed_valid_and_better():
    """The n = 5 diamond is valid and beats the grid."""
    p = five_square_seed()
    assert validate(p, tolerance=0).valid
    assert validate(p).side < 2.71
    assert contribution(p) < contribution(grid(5))

def test_seed_improves_existing_grid(tmp_path):
    """The diamond replaces a stored grid, and the grid cannot replace it back.

    Args:
        tmp_path (pathlib.Path): pytest's temporary folder for portfolios and output files.
    """
    assert save_best(grid(5), tmp_path)
    assert save_best(five_square_seed(), tmp_path)
    assert not save_best(grid(5), tmp_path)
    assert load_portfolio(tmp_path)[5].source == 'constructive-five-diamond'

def test_seed_fallback():
    """constructive_seed falls back to the grid for other n."""
    assert constructive_seed(9).n == 9

def test_clearance_rejected():
    """A clearance of zero is rejected."""
    with pytest.raises(ValueError): five_square_seed(0)
