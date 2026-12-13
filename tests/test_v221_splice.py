"""Tests for V2.21 search-splice: alignment, splices and runs."""
import math
import subprocess
import sys
import types

import numpy as np

from squarepak.geometry.core import enclosing_side
from squarepak.optimizers import splice as sp
from squarepak.optimizers.insert import lp_finish_worker
from squarepak.optimizers.squeeze import from_arrays, to_arrays
from squarepak.packing.grid import grid
from squarepak.portfolio.store import load_portfolio, save_best
from squarepak.submission import export_csv
from squarepak.validation.checks import validate


def _args(tmp_path, **kw):
    """search-splice settings for a small, fast run.

    Returns:
        types.SimpleNamespace: the settings, as argparse would give them.

    Args:
        tmp_path (pathlib.Path): pytest's temporary folder for portfolios and output files.
        **kw: settings that replace the defaults.
    """
    a = dict(donors=[str(tmp_path / 'donors')], n='30', minutes=0.5, gap=1e-5, backend='cpu', precision=64,
             batch=8, steps=800, lr_start=0.01, lr_end=1e-9, jitter=1e-3, polish=8, lp_finish=8,
             max_windows=64, max_cuts=6, job_limit=60, squeeze_seconds=0, workers=2, seed=0, log_every=1,
             keep_going=False, apply=True, portfolio=str(tmp_path / 'port'), output=str(tmp_path / 'o.csv'))
    a.update(kw)
    return types.SimpleNamespace(**a)


def _stretched(a, half, factor):
    """Stretch one half of a packing (x > 3 or x < 3) outwards: still valid, side above 6.

    Args:
        factor (float): stretch factor, above 1.
    """
    b = a.copy()
    if half == 'right':
        m = b[:, 0] > 3
        b[m, 0] = 3 + (b[m, 0] - 3) * factor
    else:
        m = b[:, 0] < 3
        b[m, 0] = 3 - (3 - b[m, 0]) * factor
    return sp.origin(b)


def test_symmetries_and_alignment():
    """align matches a mirrored copy, and a packing has eight symmetries."""
    a = sp.origin(to_arrays(grid(30)))
    b = a.copy()
    b[:, 0] = 6 - b[:, 0]                                  # mirror image
    b[0, :2] += 0.3                                        # and one square moved
    name, bb, frac = sp.align(a, b)
    assert frac >= 28 / 30
    assert len(list(sp.symmetries(a))) == 8


def test_window_and_cut_splices_keep_the_count():
    """Every window and cut splice keeps n squares."""
    rng = np.random.default_rng(0)
    a = sp.origin(to_arrays(grid(30)))
    A = _stretched(a, 'right', 1.02)
    B = _stretched(a, 'left', 1.02)
    out, k, frac = sp.make_splices(A, B, rng)
    assert out and all(len(s) == 30 for _, s in out)
    assert any(nm.startswith('cut') for nm, _ in out)


def _tilted_row(g, row_y, col_x, deg=10.0):
    """The grid with one square of one row turned by `deg` and the rest of that row pushed along to
    make room: a valid packing that the fixed-angle LP cannot shrink (the row is a rigid line).

    Args:
        row_y (float): y of the row holding the turned square.
        col_x (float): x of the square to turn.
    """
    a = g.copy()
    w = math.cos(math.radians(deg)) + math.sin(math.radians(deg))
    row = np.abs(a[:, 1] - row_y) < 1e-6
    k = np.nonzero(row & (np.abs(a[:, 0] - col_x) < 1e-6))[0][0]
    right = row & (a[:, 0] > col_x + 1e-6)
    above = a[:, 1] > row_y + 1e-6
    a[k, 2] = math.radians(deg)
    a[k, 0] += (w - 1) / 2 + 1e-9
    a[k, 1] += (w - 1) / 2
    a[right, 0] += (w - 1) + 2e-9                          # the rest of the row moves along
    a[above, 1] += (w - 1) + 1e-9                          # rows above make room for its height
    return sp.origin(a)


def test_splice_recovers_the_better_halves(tmp_path, capsys):
    """Splicing two packings recovers the better half of each.

    Args:
        tmp_path (pathlib.Path): pytest's temporary folder for portfolios and output files.
        capsys (pytest.CaptureFixture): captures the printed log.
    """
    g = np.array([[x * (1 + 1e-9) + 0.5, y * (1 + 1e-9) + 0.5, 0.0] for y in range(5) for x in range(6)])   # 6 wide x 5 tall
    A = _tilted_row(g, 0.5, 5.5)                           # bottom row holds a turned square: side 6.158
    B = _tilted_row(g, 4.5, 0.5)                           # top row holds one instead
    B[:, 0] = B[:, 0].max() + B[:, 0].min() - B[:, 0]      # donor stored mirrored
    pa, pb = from_arrays(A, 'A'), from_arrays(B, 'B')
    assert validate(pa, 0.0).valid and validate(pb, 0.0).valid
    side_a = enclosing_side(pa)
    assert side_a > 6.15
    assert lp_finish_worker((A, side_a))[1] > 6.15           # A alone: the LP cannot help
    save_best(pa, str(tmp_path / 'port'))
    (tmp_path / 'donors').mkdir()
    np.savez(tmp_path / 'donors' / 'n30.npz', a=B)
    sp.run(_args(tmp_path))
    out = capsys.readouterr().out
    assert 'n=30: 6.15' in out and '->' in out, out
    new = enclosing_side(load_portfolio(str(tmp_path / 'port'))[30])
    # B's bottom row under A's upper rows is the plain grid: better than both
    assert new < 6.0 + 1e-6, (new, out)


def test_identical_donor_is_skipped(tmp_path, capsys):
    """A donor identical to the saved packing is skipped.

    Args:
        tmp_path (pathlib.Path): pytest's temporary folder for portfolios and output files.
        capsys (pytest.CaptureFixture): captures the printed log.
    """
    a = sp.origin(to_arrays(grid(30)))
    A = _stretched(a, 'right', 1.02)
    save_best(from_arrays(A, 'A'), str(tmp_path / 'port'))
    A = sp.origin(to_arrays(load_portfolio(str(tmp_path / 'port'))[30]))
    (tmp_path / 'donors').mkdir()
    np.savez(tmp_path / 'donors' / 'n30.npz', a=A)
    sp.run(_args(tmp_path))
    assert 'is the same packing' in capsys.readouterr().out


def test_csv_donor_and_no_improvement_path(tmp_path, capsys):
    """A CSV donor is read and a run without a gain finishes cleanly.

    Args:
        tmp_path (pathlib.Path): pytest's temporary folder for portfolios and output files.
        capsys (pytest.CaptureFixture): captures the printed log.
    """
    g = np.array([[x * (1 + 1e-9) + 0.5, y * (1 + 1e-9) + 0.5, 0.0] for y in range(5) for x in range(6)])
    A = _tilted_row(g, 0.5, 5.5)
    B = _tilted_row(g, 0.5, 5.5, deg=11.0)                  # same square turned further: no better splice
    save_best(from_arrays(A, 'A'), str(tmp_path / 'port'))
    (tmp_path / 'donors').mkdir()
    export_csv({30: from_arrays(B, 'B')}, tmp_path / 'donors' / 'sub.csv')
    sp.run(_args(tmp_path, minutes=0.1, steps=200))
    out = capsys.readouterr().out
    # (the relax may still improve this toy packing by turning the square back; either way it must run)
    assert 'donor donors/sub.csv: 1 puzzle(s)' in out and 'search-splice done' in out, out
    assert 'matched 96.7%' in out


def test_cli_lists_search_splice():
    """search-splice --help lists --donors and --keep-going."""
    h = subprocess.run([sys.executable, '-m', 'squarepak', 'search-splice', '--help'],
                       capture_output=True, text=True).stdout
    assert '--donors' in h and '--keep-going' in h


def test_vertical_cut_combines_two_rows(tmp_path, capsys):
    """A vertical cut combines the plain halves of two packings.

    Args:
        tmp_path (pathlib.Path): pytest's temporary folder for portfolios and output files.
        capsys (pytest.CaptureFixture): captures the printed log.
    """
    g = np.array([[x * (1 + 1e-9) + 0.5, y * (1 + 1e-9) + 0.5, 0.0] for y in range(5) for x in range(6)])
    A = _tilted_row(g, 0.5, 5.5)                            # turned square at the right end of the row
    B = _tilted_row(g, 0.5, 2.5)                            # ... in the middle of the same row
    save_best(from_arrays(A, 'A'), str(tmp_path / 'port'))
    (tmp_path / 'donors').mkdir()
    export_csv({30: from_arrays(B, 'B')}, tmp_path / 'donors' / 'sub.csv')
    sp.run(_args(tmp_path))
    out = capsys.readouterr().out
    # A's left half (no turned square) next to B's right half (none either) is the plain grid
    assert 'cutx' in out and enclosing_side(load_portfolio(str(tmp_path / 'port'))[30]) < 6.0 + 1e-6, out
