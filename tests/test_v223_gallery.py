"""Tests for the V2.23 gallery of packing images."""
import csv
import math
import types

import numpy as np

from squarepak.packing.grid import grid
from squarepak.portfolio.store import save_best
from squarepak.visualization import gallery


def test_gallery_from_portfolio(tmp_path, capsys):
    """The gallery draws a PNG per puzzle and writes gallery.csv.

    Args:
        tmp_path (pathlib.Path): pytest's temporary folder for portfolios and output files.
        capsys (pytest.CaptureFixture): captures the printed log.
    """
    save_best(grid(4), str(tmp_path / 'port'))
    args = types.SimpleNamespace(n='3-5', input=None, portfolio=str(tmp_path / 'port'),
                                 output_dir=str(tmp_path / 'gal'), dpi=50, workers=1)
    gallery.run(args)
    out = tmp_path / 'gal'
    for n in (3, 4, 5):
        assert (out / f'n{n:04d}.png').stat().st_size > 1000
    rows = list(csv.DictReader((out / 'gallery.csv').open()))
    assert [r['n'] for r in rows] == ['3', '4', '5']
    assert rows[1]['side'] == '2' and rows[1]['at_grid'] == 'yes' and rows[1]['tilted_squares'] == '0'
    assert 'n0004.png' in (out / 'index.html').read_text()
    assert 'gallery done: 3 image(s)' in capsys.readouterr().out


def test_facts_counts_turned_squares():
    """facts counts slightly and clearly tilted squares."""
    a = np.array([[0.5, 0.5, 0.0], [1.5, 0.5, math.radians(0.01)], [0.5, 1.6, math.radians(10)]])
    f = gallery.facts(3, a)
    assert f['tilted'] == 2 and f['slight'] == 1 and f['clear'] == 1
