"""Tests for V2.1 diagonal constructions."""
import math

from squarepak.packing.diagonal import (
    candidates,
    enumerate_shapes,
    shape_side,
    triangle,
)
from squarepak.validation.checks import validate


def test_triangle():
    """triangle gives the triangular numbers."""
    assert [triangle(i) for i in range(5)] == [0, 1, 3, 6, 10]


def test_invalid_shape():
    """shape_side returns None for an invalid shape."""
    assert shape_side(-1, 0, 0, 0, 2, 2) is None


def test_generated_shapes_are_valid():
    """Every generated shape is valid, holds n squares and respects the area bound."""
    found = list(candidates(3, 40, 6))
    assert len(found) >= 25
    for n, p in found:
        assert p.n == n
        assert validate(p, tolerance=0).valid
        assert validate(p, tolerance=0).side >= math.sqrt(n)


def test_n5_constructed_independently():
    """The diagonal family finds an n = 5 packing below side 3."""
    options = dict(candidates(5, 5, 5))
    assert 5 in options
    assert validate(options[5], tolerance=0).side < 3


def test_enumeration_is_reproducible():
    """enumerate_shapes gives the same result each time."""
    assert enumerate_shapes(5, 40, 5) == enumerate_shapes(5, 40, 5)
