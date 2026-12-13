"""Tests for V2.5 contact-aware refinement (refine_contact)."""
from squarepak.geometry.core import enclosing_side
from squarepak.models import Packing, Square
from squarepak.optimizers.contact_v25 import refine_contact
from squarepak.validation.checks import validate


def test_loose_two_square_layout():
    """Two far-apart squares are pulled together and stay valid."""
    p=Packing.from_squares([Square(.5,.5),Square(3.5,3.5)],'synthetic')
    r=refine_contact(p,groups=2,group_size=2,restarts=1,trust=.4,rotate=False,maxiter=80)
    assert validate(r.packing,tolerance=0.).valid
    assert enclosing_side(r.packing)<enclosing_side(p)-.01

def test_no_damage_compact():
    """A compact layout stays valid and never grows."""
    p=Packing.from_squares([Square(.5,.5),Square(1.5,.5)],'synthetic')
    r=refine_contact(p,groups=2,group_size=2,restarts=1,trust=.1,rotate=False)
    assert validate(r.packing,tolerance=0.).valid
    assert enclosing_side(r.packing)<=enclosing_side(p)+1e-9
