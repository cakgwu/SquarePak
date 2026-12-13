"""Tests for V1.4: merging CSV sources into the portfolio, and the sweep-line validator."""
import pytest

from squarepak.models import Packing, Square
from squarepak.packing.constructive import five_square_seed
from squarepak.packing.grid import grid
from squarepak.portfolio.merge import merge_sources
from squarepak.portfolio.store import load_portfolio, save_best
from squarepak.submission import export_csv
from squarepak.validation.checks import validate


def test_merge_improves_and_preserves(tmp_path):
    """A better CSV puzzle is merged once and the score estimate drops.

    Args:
        tmp_path (pathlib.Path): pytest's temporary folder for portfolios and output files.
    """
    portfolio=tmp_path/'portfolio'
    save_best(grid(5),portfolio)
    csvfile=tmp_path/'candidate.csv'
    export_csv({5:five_square_seed()},csvfile)
    result=merge_sources([csvfile],portfolio,tmp_path/'report.json')
    assert result['score_after_estimated'] < result['score_before'] - 0.13
    assert result['changed_puzzles']==1
    assert load_portfolio(portfolio)[5].source.startswith('csv:')
    assert merge_sources([csvfile],portfolio,tmp_path/'report2.json')['changed_puzzles']==0


def test_dry_run_does_not_write(tmp_path):
    """A dry-run merge reports changes but writes no portfolio files.

    Args:
        tmp_path (pathlib.Path): pytest's temporary folder for portfolios and output files.
    """
    portfolio=tmp_path/'portfolio'
    csvfile=tmp_path/'candidate.csv'
    export_csv({5:five_square_seed()},csvfile)
    result=merge_sources([csvfile],portfolio,tmp_path/'report.json',dry_run=True)
    assert result['changed_puzzles']==1
    assert not list(portfolio.glob('*.json')) if portfolio.exists() else True


def test_bad_source_does_not_mutate(tmp_path):
    """A malformed source raises and leaves the portfolio unchanged.

    Args:
        tmp_path (pathlib.Path): pytest's temporary folder for portfolios and output files.
    """
    portfolio=tmp_path/'portfolio'
    save_best(grid(5),portfolio)
    bad=tmp_path/'bad.csv'
    bad.write_text('id,n,square_id,x,y,angle\n0,2,0,0.5,0.5,0\n',encoding='utf-8')
    with pytest.raises(ValueError):
        merge_sources([bad],portfolio,tmp_path/'report.json')
    assert load_portfolio(portfolio)[5].source=='grid'


def test_sweep_line_detects_overlap():
    """The sweep-line check finds two overlapping squares."""
    p=Packing.from_squares([Square(0.5,0.5),Square(0.6,0.6)])
    assert not validate(p,tolerance=0).valid


def test_sweep_line_grid_valid():
    """The sweep-line check accepts a 100-square grid."""
    assert validate(grid(100),tolerance=0).valid
