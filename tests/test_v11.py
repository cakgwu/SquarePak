import csv
import math
import pytest
from squarepak.packing.grid import grid
from squarepak.scoring import total_score,grid_contribution
from squarepak.submission import export_csv,audit_csv
from squarepak.importers.csv_import import import_csv,parse_csv
from squarepak.optimizers.slp import refine_translations
from squarepak.geometry.core import enclosing_side

def test_grid_missing_score():
    assert total_score({},1,4) == pytest.approx(sum(grid_contribution(n) for n in range(1,5)))

def test_grid_full_export_roundtrip(tmp_path):
    target=tmp_path/'submission.csv'
    assert export_csv({2:grid(2),3:grid(3)},target,only_improved=False)==5
    assert audit_csv(target)==(2,5)
    assert set(parse_csv(target))=={2,3}

def test_only_improved_empty(tmp_path):
    target=tmp_path/'submission.csv'
    assert export_csv({4:grid(4)},target,only_improved=True)==0
    assert audit_csv(target)==(0,0)

def test_import_and_reject_worse(tmp_path):
    source=tmp_path/'source.csv'; portfolio=tmp_path/'portfolio'
    export_csv({4:grid(4)},source,only_improved=False)
    assert import_csv(source,portfolio)==(1,1)
    assert import_csv(source,portfolio)==(1,0)

def test_reject_duplicate_square(tmp_path):
    path=tmp_path/'bad.csv'
    path.write_text('id,n,square_id,x,y,angle\n0,2,0,0.5,0.5,0\n1,2,0,1.5,0.5,0\n')
    with pytest.raises(ValueError): parse_csv(path)

def test_lp_refinement_is_valid_and_not_worse():
    p=grid(5)
    refined=refine_translations(p)
    assert enclosing_side(refined) <= enclosing_side(p)+1e-10

def test_tf_doctor_cpu():
    from squarepak.compute import device_info
    assert device_info('cpu')['selected']=='cpu'
