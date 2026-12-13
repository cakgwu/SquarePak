"""Tests for V1.9 compact repair: candidate selection, perturbation and capped repair."""
import numpy as np
import pytest

from squarepak.optimizers.compact_repair import (
    perturb_for_repair,
    repair_with_restarts,
    select_repair_candidates,
)
from squarepak.optimizers.repair import repair_candidate
from squarepak.validation.checks import validate


def test_selection_diversifies():
    """select_repair_candidates returns the requested number of distinct candidates."""
    states=np.zeros((5,2,3))
    chosen=select_repair_candidates(states,np.array([2.1,1.9,2.0,2.3,2.2]),
                                    np.array([0.,.4,.001,.0001,.0002]),2.4,3)
    assert len(chosen)==3 and len(set(chosen))==3

def test_selection_bad_shape():
    """select_repair_candidates rejects side and penetration arrays of the wrong length."""
    with pytest.raises(ValueError):
        select_repair_candidates(np.zeros((2,2,3)),np.zeros(1),np.zeros(2),2.,1)

def test_perturbation_seed():
    """perturb_for_repair is reproducible for a seed and leaves its input unchanged."""
    state=np.zeros((5,3))
    a=perturb_for_repair(state,np.random.default_rng(3),.01,1)
    b=perturb_for_repair(state,np.random.default_rng(3),.01,1)
    np.testing.assert_array_equal(a,b)
    np.testing.assert_array_equal(state,np.zeros((5,3)))

def test_compact_repair_valid():
    """repair_with_restarts separates two overlapping squares into a valid packing below the cap."""
    state=np.array([[-.45,0,0],[.45,0,0]],dtype=float)
    result,valid,attempts=repair_with_restarts(state,incumbent_side=2.5,
                           attempts=1,passes=2,maxiter=100,seed=1)
    assert result is not None and valid>=1 and attempts>=1
    assert validate(result.packing,tolerance=0).valid
    assert result.final_side<2.5

def test_cap_validation():
    """repair_candidate rejects a negative side cap."""
    with pytest.raises(ValueError):
        repair_candidate(np.zeros((2,3)),side_cap=-1)
