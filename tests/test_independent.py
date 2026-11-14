from squarepak.optimizers.discovery import discover
from squarepak.validation.checks import validate
from squarepak.geometry.core import enclosing_side
from squarepak.packing.grid import grid

def test_discover_five_improves_grid():
    result = discover(5, trials=25, seed=1)
    assert validate(result.packing, tolerance=0).valid
    assert enclosing_side(result.packing) < enclosing_side(grid(5))

def test_discover_reproducible():
    a = discover(12, trials=40, seed=9)
    b = discover(12, trials=40, seed=9)
    assert a == b

def test_discover_never_worse_than_grid():
    for n in (1,2,3,8,12,20):
        p = discover(n, trials=10, seed=42).packing
        assert validate(p,tolerance=0).valid
        assert enclosing_side(p) <= enclosing_side(grid(n))+1e-10

def test_invalid_arguments():
    import pytest
    with pytest.raises(ValueError): discover(0)
    with pytest.raises(ValueError): discover(5,trials=-1)
