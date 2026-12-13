"""Tests for V2.25 search-ga: moves, crossover, mirror islands, selection and runs."""
import math
import subprocess
import sys
import types

import numpy as np
import pytest

from squarepak.geometry.core import enclosing_side
from squarepak.optimizers import ga
from squarepak.optimizers.insert import staged_relax
from squarepak.optimizers.squeeze import from_arrays
from squarepak.portfolio.store import load_portfolio, save_best
from squarepak.validation.checks import validate

sys.path.insert(0, __file__.rsplit('tests', 1)[0] + 'tests')
from test_v221_splice import _tilted_row  # noqa: E402


def _grid65():
    """A 6 x 5 grid of 30 upright squares, spaced 1e-9 apart.

    Returns:
        numpy.ndarray: (30, 3) array of (x, y, angle).
    """
    return np.array([[x * (1 + 1e-9) + 0.5, y * (1 + 1e-9) + 0.5, 0.0] for y in range(5) for x in range(6)])


def _mixed():
    """The 6 x 5 grid with a turned square in the bottom row and one more square at 20 degrees.

    Returns:
        numpy.ndarray: (30, 3) array of (x, y, angle).
    """
    a = _tilted_row(_grid65(), 0.5, 5.5)
    a[3, 2] = math.radians(20)
    return a


@pytest.mark.parametrize('kind', sorted(ga.MOVE_WEIGHTS))
def test_every_move_keeps_n_squares_and_changes_something(kind):
    """Each move keeps n squares, stays finite and changes the packing.

    Args:
        kind (str): the move tested (parametrized over ga.MOVE_WEIGHTS).
    """
    rng = np.random.default_rng(1)
    a = _mixed()
    changed = 0
    for _ in range(40):
        b = ga.mutate(a, 6.2, rng, kind, lambda: int(rng.integers(len(a))))
        assert b.shape == a.shape and np.isfinite(b).all()
        changed += np.abs(b - a).max() > 1e-12
    assert changed > 0, kind


def test_crossover_keeps_count_and_takes_mate_squares():
    """crossover keeps n squares and takes some from the mate."""
    rng = np.random.default_rng(2)
    a, m = _grid65(), _mixed()
    b = ga.crossover(a, m, 6.2, rng, 0.3)
    assert b.shape == a.shape and np.isfinite(b).all() and np.abs(b - a).max() > 0


@pytest.mark.parametrize('n', [29, 30])
def test_mirror_start_is_symmetric_and_symmetrize_keeps_it(n):
    """mirror_start is symmetric and symmetrize keeps it so after a move."""
    rng = np.random.default_rng(3)
    a, partner = ga.mirror_start(_mixed()[:n], 6.2)
    assert len(a) == n and sorted(partner) == list(range(n))
    assert np.allclose(a[partner], ga.mirror_of(a))
    b = ga.mutate(a, 6.2, rng, 'cluster_big', lambda: 0)
    s = ga.symmetrize(b, partner, np.abs(b - a).max(1) > 1e-12)
    assert np.allclose(s[partner], ga.mirror_of(s))


def test_select_keeps_elite_and_distinct():
    """select keeps the elite, drops infinite energies and picks distinct members."""
    rng = np.random.default_rng(4)
    P = np.stack([_grid65() + rng.normal(0, 0.01, (30, 3)) for _ in range(10)])
    E = np.arange(10, dtype=float)
    E[3] = np.inf
    keep = ga.select(P, E, 6.2, 5, 2, 0.0)
    assert keep[:2] == [0, 1] and len(set(keep)) == 5 and 3 not in keep


def test_move_weights_parse():
    """parse_weights reads name:weight pairs and rejects unknown moves."""
    w = ga.parse_weights('row_slide:6,region_swap:0')
    assert w['row_slide'] == 6 and w['region_swap'] == 0
    with pytest.raises(ValueError):
        ga.parse_weights('nope:1')


def test_staged_relax_calls_three_boxes():
    """staged_relax loosens, then squeezes in three boxes using all the steps."""
    calls = []

    class R:
        """Relaxer stand-in that records the box side and steps of each call."""
        def relax(self, Z, L, h0, steps=1, lr0=0, lr_min=0, **kw):
            """Record the call and return the copies unchanged.

            Args:
                Z (numpy.ndarray): (batch, n, 3) copies.
                L (float | numpy.ndarray): box side.
                h0 (float): overlap energy scale.
                steps (int): Adam steps. Defaults to 1.
                lr0 (float): start learning rate. Defaults to 0.
                lr_min (float): end learning rate. Defaults to 0.
                **kw: other relaxer settings, ignored.

            Returns:
                tuple[numpy.ndarray, numpy.ndarray]: Z and zero energies.
            """
            calls.append((float(np.max(L)), steps))
            return Z, np.zeros(len(Z))
    staged_relax(R(), np.zeros((2, 3, 3)), 5.0, 0.5, 400, 0.02, 1e-9, loosen=0.025)
    assert [round(c[0], 4) for c in calls] == [5.025, 5.005, 5.0] and sum(c[1] for c in calls) == 400
    calls.clear()
    staged_relax(R(), np.zeros((2, 3, 3)), 5.0, 0.5, 400, 0.02, 1e-9, loosen=0)
    assert calls == [(5.0, 400)]


def _args(tmp_path, **kw):
    """search-ga settings for a small, fast run.

    Returns:
        types.SimpleNamespace: the settings, as argparse would give them.

    Args:
        tmp_path (pathlib.Path): pytest's temporary folder for portfolios and output files.
        **kw: settings that replace the defaults.
    """
    a = dict(n='29', minutes=0.6, islands=3, mirror=1, pop=4, children=4, elite=2, diversity=0.0, crossover=0.2,
             cross_ratio=0.1, targeting=0.8, move_weights=None, soft=1e-10, shrink=2e-4, stall=60, legal_every=1,
             donors=None, backend='cpu', precision=64, steps=200, lr_start=0.005, lr_end=1e-7, lp_turn_seconds=0,
             job_limit=60, workers=2, seed=0, log_every=1, apply=True, portfolio=str(tmp_path / 'port'),
             output=str(tmp_path / 'ga.csv'))
    a.update(kw)
    return types.SimpleNamespace(**a)


def test_ga_finds_the_better_packing_from_an_n_plus_1_start(tmp_path, capsys):
    """From a better n = 30 the GA finds a smaller n = 29.

    Args:
        tmp_path (pathlib.Path): pytest's temporary folder for portfolios and output files.
        capsys (pytest.CaptureFixture): captures the printed log.
    """
    g = _grid65()
    bad = _tilted_row(g, 0.5, 5.5)
    bad29 = bad[np.argsort(-bad[:, 1] - bad[:, 0])][1:]          # side 6.158
    p29 = from_arrays(bad29, 'bad29')
    assert validate(p29, 0.0).valid
    save_best(p29, str(tmp_path / 'port'))
    save_best(from_arrays(g, 'grid30'), str(tmp_path / 'port'))
    ga.run(_args(tmp_path))
    out = capsys.readouterr().out
    assert '1 n+1..n+4 start packing(s)' in out and 'n=29: 6.15' in out and '->' in out, out[-3000:]
    new = enclosing_side(load_portfolio(str(tmp_path / 'port'))[29])
    assert new < 6.0 + 1e-6


def test_cli_lists_search_ga():
    """search-ga --help lists --islands, --mirror and --move-weights."""
    h = subprocess.run([sys.executable, '-m', 'squarepak', 'search-ga', '--help'], capture_output=True, text=True).stdout
    assert '--islands' in h and '--mirror' in h and '--move-weights' in h


def test_frames_are_saved_per_puzzle(tmp_path):
    """--frames saves PNGs in a folder per puzzle.

    Args:
        tmp_path (pathlib.Path): pytest's temporary folder for portfolios and output files.
    """
    g = _grid65()
    bad = _tilted_row(g, 0.5, 5.5)
    save_best(from_arrays(bad[np.argsort(-bad[:, 1] - bad[:, 0])][1:], 'bad29'), str(tmp_path / 'port'))
    ga.run(_args(tmp_path, minutes=0.1, frames=str(tmp_path / 'frames'), frames_every=2, apply=False))
    pngs = sorted((tmp_path / 'frames' / 'ga' / 'n29').glob('n29_*.png'))
    assert len(pngs) >= 2
