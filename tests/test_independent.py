"""Tests for the independent multi-start constructive search (discover)."""
import pytest

from squarepak.geometry.core import enclosing_side
from squarepak.optimizers.discovery import discover
from squarepak.packing.grid import grid
from squarepak.validation.checks import validate


def test_discover_five_improves_grid():
    """For n = 5 discover finds a valid packing smaller than the grid."""
    result = discover(5, trials=25, seed=1)
    assert validate(result.packing, tolerance=0).valid
    assert enclosing_side(result.packing) < enclosing_side(grid(5))

def test_discover_reproducible():
    """The same seed gives the same result."""
    a = discover(12, trials=40, seed=9)
    b = discover(12, trials=40, seed=9)
    assert a == b

def test_discover_never_worse_than_grid():
    """discover never returns a packing larger than the grid."""
    for n in (1,2,3,8,12,20):
        p = discover(n, trials=10, seed=42).packing
        assert validate(p,tolerance=0).valid
        assert enclosing_side(p) <= enclosing_side(grid(n))+1e-10

def test_invalid_arguments():
    """n = 0 and a negative trial count are rejected."""
    with pytest.raises(ValueError): discover(0)
    with pytest.raises(ValueError): discover(5,trials=-1)
