"""Tests for V2.4.2 SLP diagnostics."""
from squarepak.geometry.core import enclosing_side
from squarepak.models import Packing, Square
from squarepak.optimizers.slp_v24 import refine_slp
from squarepak.validation.checks import validate


def test_loose_synthetic_layout_improves():
    """A loose layout shrinks, stays valid and reports diagnostics."""
    initial = Packing.from_squares([Square(.5,.5,0),Square(3.5,3.5,0)], 'synthetic')
    result = refine_slp(initial, iterations=8)
    assert result.accepted > 0
    assert enclosing_side(result.packing) < enclosing_side(initial) - .1
    assert validate(result.packing, tolerance=0.).valid
    assert result.diagnostics


def test_compact_layout_is_not_damaged():
    """A compact layout stays valid and never grows."""
    initial = Packing.from_squares([Square(.5,.5,0),Square(1.5,.5,0)], 'synthetic')
    result = refine_slp(initial, iterations=4)
    assert validate(result.packing, tolerance=0.).valid
    assert enclosing_side(result.packing) <= enclosing_side(initial) + 1e-9
