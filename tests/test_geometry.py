"""Tests for the core geometry: vertices, overlap, grid, score and normalization."""
import math

from squarepak.geometry.core import enclosing_side, normalize, overlap, vertices
from squarepak.models import Packing, Square
from squarepak.packing.grid import grid
from squarepak.scoring import contribution
from squarepak.validation.checks import validate


def test_vertices_rotation():
    """A square turned 45 degrees reaches sqrt(2)/2 from its center."""
    s=Square(0,0,math.pi/4)
    assert math.isclose(max(x for x,y in vertices(s)),math.sqrt(2)/2)

def test_overlap_and_touch():
    """Overlapping squares are detected; touching and separate ones are not."""
    assert overlap(Square(0,0),Square(0.2,0.2))
    assert not overlap(Square(0,0),Square(1,0))
    assert not overlap(Square(0,0),Square(2,0))

def test_grid_valid():
    """The grid packing is valid and holds n squares for a range of n."""
    for n in (1,2,3,4,9,10,16,100,1000):
        p=grid(n)
        assert validate(p).valid
        assert p.n==n

def test_perfect_square_score():
    """A perfect-square grid scores zero."""
    assert abs(contribution(grid(16)))<1e-12

def test_normalization_invariant():
    """normalize keeps the side and the validity of a packing."""
    p=Packing.from_squares([Square(-3,-2),Square(-2,-2)])
    q=normalize(p)
    assert enclosing_side(p)==enclosing_side(q)
    assert validate(q).valid

def test_reject_overlap():
    """Two squares at the same place fail validation."""
    assert not validate(Packing.from_squares([Square(0,0),Square(0,0)])).valid
