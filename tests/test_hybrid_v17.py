import pytest
from squarepak.models import Square, Packing
from squarepak.optimizers.hybrid_gpu import packing_from_state, search_hybrid
from squarepak.packing.grid import grid
from squarepak.validation.checks import validate


def test_state_roundtrip():
    p = packing_from_state([[0., 0., 0.], [1., 0., 0.]], 'test')
    assert p.n == 2
    assert validate(p, tolerance=0).valid


def test_invalid_settings_before_tf_import():
    with pytest.raises(ValueError):
        search_hybrid(grid(2), batch=1)
    with pytest.raises(ValueError):
        search_hybrid(grid(2), mutation=-1)


def test_invalid_start_before_tf_import():
    p = Packing((Square(0,0), Square(0,0)))
    with pytest.raises(ValueError):
        search_hybrid(p)
