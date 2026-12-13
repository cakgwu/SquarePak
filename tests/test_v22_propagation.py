"""Tests for V2.2 propagation: symmetries, removal, extension and proposals."""
import pytest

from squarepak.packing.diagonal import candidates
from squarepak.packing.grid import grid
from squarepak.packing.propagation import extend, proposals, removal, symmetry
from squarepak.validation.checks import validate


@pytest.mark.parametrize('kind',['identity','reflect-x','reflect-y','rotate-90'])
def test_symmetry(kind):
    """Each symmetry keeps a packing valid and at the same side.

    Args:
        kind (str): the symmetry tested (parametrized).
    """
    p=grid(10); q=symmetry(p,kind)
    assert q.n==p.n and validate(q,tolerance=0).valid
    assert abs(validate(q).side-validate(p).side)<1e-9

def test_removal():
    """Removing squares keeps a packing valid and never larger."""
    p=grid(16); q=removal(p,13)
    assert q.n==13 and validate(q,tolerance=0).valid
    assert validate(q).side<=validate(p).side

def test_extension():
    """Extending a 3 x 3 grid to 16 gives the 4 x 4 grid."""
    p=grid(9); q=extend(p,16)
    assert q.n==16 and validate(q,tolerance=0).valid
    assert validate(q).side==pytest.approx(4)

def test_extension_bounds():
    """Extending beyond the next square number is rejected."""
    with pytest.raises(ValueError): extend(grid(9),20)

def test_proposals():
    """proposals gives the expected number of valid packings."""
    rows=list(proposals({9:grid(9)},6,12,remove_depth=2,extend_depth=3))
    assert len(rows)==2+3*4
    assert all(validate(row.packing,tolerance=0).valid for row in rows)

def test_no_overlap_rotated():
    """Removal and extension of a tilted packing stay valid."""
    _,p=next(iter(candidates(5,5)))
    assert validate(removal(p,4),tolerance=0).valid
    assert validate(extend(p,6),tolerance=0).valid
