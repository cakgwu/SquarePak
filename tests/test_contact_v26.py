from squarepak.models import Packing, Square
from squarepak.geometry.core import enclosing_side
from squarepak.validation.checks import validate
from squarepak.optimizers.contact_v26 import refine_feasible

def test_loose_layout_improves_without_collision():
    p=Packing.from_squares((Square(.5,.5),Square(3.5,3.5)))
    result=refine_feasible(p,groups=2,group_size=2,restarts=2,trust=.6,maxiter=90)
    assert result.accepted>0
    assert validate(result.packing,tolerance=0.).valid
    assert enclosing_side(result.packing)<3.0

def test_dense_grid_never_degrades_or_overlaps():
    p=Packing.from_squares(Square(x+.5,y+.5) for y in range(3) for x in range(3))
    result=refine_feasible(p,groups=3,group_size=5,restarts=1,trust=.08,maxiter=25)
    assert validate(result.packing,tolerance=0.).valid
    assert enclosing_side(result.packing)<=enclosing_side(p)+1e-9

def test_rejects_bad_settings():
    p=Packing.from_squares((Square(.5,.5),))
    try:refine_feasible(p,trust=0)
    except ValueError:pass
    else:raise AssertionError('must reject nonpositive trust')
