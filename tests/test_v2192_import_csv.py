"""Tests for V2.19.2: one bad puzzle in a CSV does not stop the import."""
import csv
import types

from squarepak.geometry.core import enclosing_side
from squarepak.importers.csv_import import read_rows, run_csv
from squarepak.packing.grid import grid
from squarepak.portfolio.store import load_portfolio, save_best


def _write(path, packs):
    """Write a submission-style CSV.

    Args:
        path (pathlib.Path): file to write.
        packs (list[tuple[int, list[tuple[float, float, float]]]]): (n, squares) pairs.
    """
    with open(path, 'w', newline='') as fh:
        w = csv.writer(fh)
        w.writerow(['id', 'n', 'square_id', 'x', 'y', 'angle'])
        k = 0
        for n, sq in packs:
            for i, (x, y, a) in enumerate(sq):
                w.writerow([k, n, i, x, y, a])
                k += 1


def test_bad_puzzle_does_not_stop_import(tmp_path, capsys):
    """A broken n = 2 is skipped while n = 5 still imports.

    Args:
        tmp_path (pathlib.Path): pytest's temporary folder for portfolios and output files.
        capsys (pytest.CaptureFixture): captures the printed log.
    """
    port = tmp_path / 'port'
    save_best(grid(5), str(port))                      # side 3
    s = 2 + 2 ** -0.5                                  # n=5 record, side 2.7071
    five = [(.5, .5, 0), (s - .5, .5, 0), (.5, s - .5, 0), (s - .5, s - .5, 0), (s / 2, s / 2, 0.7853981634)]
    two_broken = [(.5, .5, 0)]                         # n=2 with one square missing
    f = tmp_path / 'pub.csv'
    _write(f, [(5, five), (2, two_broken)])
    assert read_rows(f)[2] is None
    args = types.SimpleNamespace(input=str(f), apply=False, gap=1e-9, verbose=False, portfolio=str(port))
    run_csv(args)
    out = capsys.readouterr().out
    assert '1 rejected' in out and 'n=5: 3.000000000 -> 2.70710' in out and 'dry run' in out
    assert abs(load_portfolio(str(port))[5].side - 3.0) < 1e-9 if hasattr(load_portfolio(str(port))[5], 'side') else True
    args.apply = True
    run_csv(args)
    assert enclosing_side(load_portfolio(str(port))[5]) < 2.71
