from squarepak.packing.global_v28 import search_global, _row_profiles
from squarepak.validation.checks import validate

def test_global_valid_independent():
    result=search_global(11,incumbent_side=100.,width_span=3)
    assert result.attempted>0
    assert result.packing is not None
    assert result.packing.n==11
    assert validate(result.packing,tolerance=0.).valid

def test_global_prune():
    result=search_global(10,incumbent_side=1.)
    assert result.packing is None
    assert result.attempted>0

def test_profiles_counts():
    for rows,offsets,_ in _row_profiles(23,5,5):
        assert sum(rows)==23
        assert len(rows)==len(offsets)
