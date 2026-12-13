"""Tests for V2.3 compositions of rectangles."""
import pytest

from squarepak.packing.composition import best_candidate, combine, rectangular_grid
from squarepak.packing.grid import grid
from squarepak.validation.checks import validate


def test_rectangular_grid():
    """rectangular_grid holds n squares and is valid."""
    p = rectangular_grid(17, 5)
    assert p.n == 17 and validate(p, tolerance=0.).valid


def test_combine_both_axes():
    """combine joins two packings along x and along y."""
    for axis in ('x', 'y'):
        p = combine(grid(5), rectangular_grid(12, 3), axis)
        assert p.n == 17 and validate(p, tolerance=0.).valid


def test_candidate_never_returns_worse():
    """best_candidate returns None when nothing beats the incumbent."""
    result = best_candidate({5: grid(5)}, 17, 1.0)
    assert result is None


def test_invalid_width():
    """A width of zero is rejected."""
    with pytest.raises(ValueError):
        rectangular_grid(4, 0)
