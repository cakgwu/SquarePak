"""Tests for the V2.8 global row-profile search (search_global)."""
from squarepak.packing.global_v28 import _row_profiles, search_global
from squarepak.validation.checks import validate


def test_global_valid_independent():
    """With a loose incumbent the search returns a valid packing of n squares."""
    result=search_global(11,incumbent_side=100.,width_span=3)
    assert result.attempted>0
    assert result.packing is not None
    assert result.packing.n==11
    assert validate(result.packing,tolerance=0.).valid

def test_global_prune():
    """An impossible incumbent side prunes every candidate."""
    result=search_global(10,incumbent_side=1.)
    assert result.packing is None
    assert result.attempted>0

def test_profiles_counts():
    """Every row profile holds exactly n squares, one offset per row."""
    for rows,offsets,_ in _row_profiles(23,5,5):
        assert sum(rows)==23
        assert len(rows)==len(offsets)
