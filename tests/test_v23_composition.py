from squarepak.packing.composition import rectangular_grid, combine, best_candidate
from squarepak.packing.grid import grid
from squarepak.validation.checks import validate


def test_rectangular_grid():
    p = rectangular_grid(17, 5)
    assert p.n == 17 and validate(p, tolerance=0.).valid


def test_combine_both_axes():
    for axis in ('x', 'y'):
        p = combine(grid(5), rectangular_grid(12, 3), axis)
        assert p.n == 17 and validate(p, tolerance=0.).valid


def test_candidate_never_returns_worse():
    result = best_candidate({5: grid(5)}, 17, 1.0)
    assert result is None


def test_invalid_width():
    import pytest
    with pytest.raises(ValueError):
        rectangular_grid(4, 0)
