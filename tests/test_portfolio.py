from squarepak.packing.grid import grid
from squarepak.portfolio.store import save_best,load_portfolio
from squarepak.submission import export_csv

def test_round_trip(tmp_path):
    assert save_best(grid(3),tmp_path)
    assert not save_best(grid(3),tmp_path)
    ps=load_portfolio(tmp_path)
    assert ps[3].n==3
    path=tmp_path/'test.csv'
    assert export_csv(ps,path)==3
    assert path.read_text().splitlines()[0]=='id,n,square_id,x,y,angle'
