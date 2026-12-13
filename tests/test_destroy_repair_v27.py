"""Tests for V2.7 destroy-and-repair refinement (refine_repair)."""
from squarepak.geometry.core import enclosing_side
from squarepak.models import Packing, Square
from squarepak.optimizers.destroy_repair_v27 import refine_repair
from squarepak.packing.grid import grid
from squarepak.validation.checks import validate


def test_loose_pair_topology_repair():
    """Two far-apart squares are rebuilt into a smaller valid packing."""
    p=Packing.from_squares([Square(.5,.5),Square(3.5,3.5)])
    r=refine_repair(p,groups=2,remove_count=1,beam_width=8,candidates=60)
    assert r.accepted>=1
    assert validate(r.packing,tolerance=0.).valid
    assert enclosing_side(r.packing)<3

def test_dense_grid_remains_valid_and_not_worse():
    """A 10-square grid stays valid and its side never grows."""
    p=grid(10)
    r=refine_repair(p,groups=4,remove_count=3,beam_width=6,candidates=30,seed=27)
    assert validate(r.packing,tolerance=0.).valid
    assert enclosing_side(r.packing)<=enclosing_side(p)+1e-9

def test_reproducible():
    """The same seed gives the same packing."""
    p=Packing.from_squares([Square(.5,.5),Square(3.5,3.5)])
    a=refine_repair(p,seed=44)
    b=refine_repair(p,seed=44)
    assert a.packing==b.packing
