"""Tests for the V2.4 sequential linear programming refinement."""
import math

import pytest

from squarepak.models import Packing, Square
from squarepak.optimizers.slp_v24 import _nearby, _support, refine_slp
from squarepak.packing.grid import grid
from squarepak.validation.checks import validate


def test_support():
    """_support gives the half-width of a square at 0 and 45 degrees."""
    h,d=_support(0.,0.)
    assert h==pytest.approx(.5)
    assert d==pytest.approx(0.)
    h,d=_support(math.pi/4,0.)
    assert h==pytest.approx(2**-.5)
    assert d==pytest.approx(0.,abs=1e-10)

def test_nearby():
    """_nearby finds only the pairs of squares close to each other."""
    sq=(Square(0,0),Square(1,0),Square(10,10))
    assert list(_nearby(sq))==[(0,1)]

def test_refine_grid_never_worsens():
    """refine_slp keeps grids valid and never larger."""
    for n in (1,4,9,12):
        p=grid(n)
        result=refine_slp(p,iterations=3,trust=.02)
        assert validate(result.packing,tolerance=0.).valid
        assert validate(result.packing).side<=validate(p).side+1e-9

def test_invalid_input_rejected():
    """An overlapping start is rejected."""
    p=Packing.from_squares([Square(0,0),Square(0,0)])
    with pytest.raises(ValueError):refine_slp(p)

def test_options():
    """refine_slp runs with rotations turned off."""
    result=refine_slp(grid(5),iterations=2,allow_rotation=False)
    assert validate(result.packing,tolerance=0.).valid
