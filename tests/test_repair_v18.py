"""Tests for the V1.8 float64 SAT repair."""
import numpy as np

from squarepak.optimizers.repair import max_penetration, repair_candidate
from squarepak.validation.checks import validate


def test_penetration():
    """max_penetration measures the overlap depth of two squares."""
    state=np.array([[0.,0.,0.],[.9,0.,0.]])
    assert abs(max_penetration(state)-.1)<1e-10

def test_repair_two_squares():
    """repair_candidate separates two overlapping squares into a valid packing."""
    state=np.array([[-.45,0.,0.],[.45,0.,0.]])
    r=repair_candidate(state,passes=3,maxiter=120)
    assert r.valid, r
    assert validate(r.packing,tolerance=0).valid
    assert r.final_side < 2.1

def test_valid_state_preserved():
    """A packing that is already valid stays valid at the same side."""
    state=np.array([[-.5,0.,0.],[.5,0.,0.]])
    r=repair_candidate(state,passes=1,maxiter=100)
    assert r.valid
    assert r.final_side <= 2.000001
