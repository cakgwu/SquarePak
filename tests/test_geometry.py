import math
from squarepak.models import Square,Packing
from squarepak.geometry.core import vertices,overlap,enclosing_side,normalize
from squarepak.validation.checks import validate
from squarepak.packing.grid import grid
from squarepak.scoring import contribution

def test_vertices_rotation():
    s=Square(0,0,math.pi/4)
    assert math.isclose(max(x for x,y in vertices(s)),math.sqrt(2)/2)

def test_overlap_and_touch():
    assert overlap(Square(0,0),Square(0.2,0.2))
    assert not overlap(Square(0,0),Square(1,0))
    assert not overlap(Square(0,0),Square(2,0))

def test_grid_valid():
    for n in (1,2,3,4,9,10,16,100,1000):
        p=grid(n)
        assert validate(p).valid
        assert p.n==n

def test_perfect_square_score():
    assert abs(contribution(grid(16)))<1e-12

def test_normalization_invariant():
    p=Packing.from_squares([Square(-3,-2),Square(-2,-2)])
    q=normalize(p)
    assert enclosing_side(p)==enclosing_side(q)
    assert validate(q).valid

def test_reject_overlap():
    assert not validate(Packing.from_squares([Square(0,0),Square(0,0)])).valid
