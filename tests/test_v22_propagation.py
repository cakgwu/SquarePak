import math
import pytest
from squarepak.packing.grid import grid
from squarepak.packing.propagation import symmetry,removal,extend,proposals
from squarepak.validation.checks import validate
from squarepak.models import Packing,Square

@pytest.mark.parametrize('kind',['identity','reflect-x','reflect-y','rotate-90'])
def test_symmetry(kind):
    p=grid(10); q=symmetry(p,kind)
    assert q.n==p.n and validate(q,tolerance=0).valid
    assert abs(validate(q).side-validate(p).side)<1e-9

def test_removal():
    p=grid(16); q=removal(p,13)
    assert q.n==13 and validate(q,tolerance=0).valid
    assert validate(q).side<=validate(p).side

def test_extension():
    p=grid(9); q=extend(p,16)
    assert q.n==16 and validate(q,tolerance=0).valid
    assert validate(q).side==pytest.approx(4)

def test_extension_bounds():
    with pytest.raises(ValueError): extend(grid(9),20)

def test_proposals():
    rows=list(proposals({9:grid(9)},6,12,remove_depth=2,extend_depth=3))
    assert len(rows)==2+3*4
    assert all(validate(row.packing,tolerance=0).valid for row in rows)

def test_no_overlap_rotated():
    from squarepak.packing.diagonal import candidates
    _,p=next(iter(candidates(5,5)))
    assert validate(removal(p,4),tolerance=0).valid
    assert validate(extend(p,6),tolerance=0).valid
