import math
from squarepak.packing.constructive import five_square_seed, constructive_seed
from squarepak.packing.grid import grid
from squarepak.validation.checks import validate
from squarepak.portfolio.store import save_best, load_portfolio
from squarepak.scoring import contribution

def test_five_seed_valid_and_better():
    p = five_square_seed()
    assert validate(p, tolerance=0).valid
    assert validate(p).side < 2.71
    assert contribution(p) < contribution(grid(5))

def test_seed_improves_existing_grid(tmp_path):
    assert save_best(grid(5), tmp_path)
    assert save_best(five_square_seed(), tmp_path)
    assert not save_best(grid(5), tmp_path)
    assert load_portfolio(tmp_path)[5].source == 'constructive-five-diamond'

def test_seed_fallback():
    assert constructive_seed(9).n == 9

def test_clearance_rejected():
    import pytest
    with pytest.raises(ValueError): five_square_seed(0)
