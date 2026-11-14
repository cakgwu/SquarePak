import csv
from squarepak.packing.grid import grid
from squarepak.optimizers.rotation import refine_rotations
from squarepak.analysis import analyze,write_report
from squarepak.validation.checks import validate


def test_rotation_refiner_preserves_validity():
    p=grid(4)
    q=refine_rotations(p,maxiter=3)
    assert validate(q,tolerance=0.0).valid
    assert validate(q).side <= validate(p).side+1e-9


def test_report_missing_grid(tmp_path):
    rows=analyze({1:grid(1)},max_n=3)
    assert rows[0]['present'] is True
    assert rows[2]['source']=='missing:grid-penalty'
    score,_=write_report({1:grid(1)},tmp_path/'report.csv',max_n=3)
    assert score>=0
    with (tmp_path/'report.csv').open() as f:
        assert len(list(csv.DictReader(f)))==3


def test_invalid_range():
    import pytest
    with pytest.raises(ValueError): analyze({},max_n=1001)
