"""Tests for the V1.7 GPU hybrid search that run without TensorFlow."""
import pytest

from squarepak.models import Packing, Square
from squarepak.optimizers.hybrid_gpu import packing_from_state, search_hybrid
from squarepak.packing.grid import grid
from squarepak.validation.checks import validate


def test_state_roundtrip():
    """packing_from_state builds a valid packing from a state array."""
    p = packing_from_state([[0., 0., 0.], [1., 0., 0.]], 'test')
    assert p.n == 2
    assert validate(p, tolerance=0).valid


def test_invalid_settings_before_tf_import():
    """Bad batch and mutation settings are rejected before TensorFlow loads."""
    with pytest.raises(ValueError):
        search_hybrid(grid(2), batch=1)
    with pytest.raises(ValueError):
        search_hybrid(grid(2), mutation=-1)


def test_invalid_start_before_tf_import():
    """An overlapping start packing is rejected before TensorFlow loads."""
    p = Packing((Square(0,0), Square(0,0)))
    with pytest.raises(ValueError):
        search_hybrid(p)
