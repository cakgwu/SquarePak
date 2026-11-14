import numpy as np
import pytest
from squarepak.packing.grid import grid
from squarepak.optimizers.penalty_search import _energy, search
from squarepak.validation.checks import validate

def test_energy_grid():
    p=grid(4)
    z=np.array([(s.x,s.y,s.angle) for s in p.squares])
    assert _energy(z,12)==pytest.approx(2.0)

def test_overlap_penalized():
    z=np.array([[0.,0.,0.],[0.,0.,0.]])
    assert _energy(z,12)>_energy(np.array([[0.,0.,0.],[1.,0.,0.]]),12)

def test_search_preserves_valid_incumbent():
    p=grid(5)
    r=search(p,starts=2,iterations=40,seed=123)
    assert validate(r.packing,tolerance=0.0).valid
    assert validate(r.packing).side<=validate(p).side+1e-9
    assert r.evaluations==82

def test_search_reproducible():
    p=grid(3)
    a=search(p,starts=2,iterations=30,seed=5)
    b=search(p,starts=2,iterations=30,seed=5)
    assert a.packing==b.packing

def test_reject_bad_settings():
    with pytest.raises(ValueError): search(grid(2),starts=0)
