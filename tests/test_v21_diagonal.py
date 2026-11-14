import math
from squarepak.packing.diagonal import triangle, shape_side, construct, enumerate_shapes, candidates
from squarepak.validation.checks import validate


def test_triangle():
    assert [triangle(i) for i in range(5)] == [0, 1, 3, 6, 10]


def test_invalid_shape():
    assert shape_side(-1, 0, 0, 0, 2, 2) is None


def test_generated_shapes_are_valid():
    found = list(candidates(3, 40, 6))
    assert len(found) >= 25
    for n, p in found:
        assert p.n == n
        assert validate(p, tolerance=0).valid
        assert validate(p, tolerance=0).side >= math.sqrt(n)


def test_n5_constructed_independently():
    options = dict(candidates(5, 5, 5))
    assert 5 in options
    assert validate(options[5], tolerance=0).side < 3


def test_enumeration_is_reproducible():
    assert enumerate_shapes(5, 40, 5) == enumerate_shapes(5, 40, 5)
