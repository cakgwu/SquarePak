"""Tests for V2.26 search-refill: upright candidates, the exact refill and core changes."""
import subprocess
import sys
import types

import numpy as np
import pytest

from squarepak.geometry.core import enclosing_side
from squarepak.optimizers import refill as rf
from squarepak.optimizers.squeeze import from_arrays
from squarepak.portfolio.store import load_portfolio, save_best
from squarepak.validation.checks import validate

N5 = np.array([[0.50000000005, 2.207106781578, 0.0], [2.207106781578, 2.207106781578, 0.0],
               [2.207106781578, 0.50000000005, 0.0], [0.50000000005, 0.50000000005, 0.0],
               [1.353553390814, 1.353553390814, 0.785398163397]])
# n = 11 record (5 squares at 40.18 degrees); upright (3.377, 1.345) is flush against the band, not on a grid
N11 = np.array([[0.50000000005, 3.377083592345, 0.0], [0.50000000005, 0.50000000005, 0.0],
                [3.377083592947, 1.34452527605, 0.0], [2.377083591847, 3.377083592947, 0.0],
                [3.377083592947, 3.377083592947, 0.0], [3.377083592947, 2.377083591847, 0.0],
                [1.452558175213, 2.604829695847, 0.701307105546], [0.704608169932, 1.940608697785, 0.701307105546],
                [2.188524891755, 1.917470763244, 0.701307105546], [1.440574886474, 1.253249765181, 0.701307105546],
                [2.340796411427, 0.704608169932, 0.701307105546]])


def test_empty_box_refill_is_the_grid():
    """Refilling an empty box gives the grid: 9 squares at side 3, 4 just below."""
    assert len(rf.max_upright_set(rf.candidates(3.0 + 1e-9, np.zeros((0, 3))))) == 9
    assert len(rf.max_upright_set(rf.candidates(2.999, np.zeros((0, 3))))) == 4


@pytest.mark.parametrize('a,need', [(N5, 4), (N11, 6)])
def test_refill_rebuilds_the_records_uprights(a, need):
    """Refilling around the tilted core rebuilds the record's upright squares.

    Args:
        need (int): its number of upright squares.
    """
    L = rf._side(a)
    core, up = rf.split(a, 0.5)
    U = rf.max_upright_set(rf.candidates(L + 1e-9, core))
    assert len(up) == need and len(U) == need
    full = np.vstack([core, np.column_stack([U, np.zeros(len(U))])])
    assert validate(from_arrays(full, 'refill'), 1e-8).valid


def test_staircase_candidate_is_flush_to_the_band():
    """The staircase candidates include the n = 11 square flush against the band."""
    L = rf._side(N11)
    core, _ = rf.split(N11, 0.5)
    P = rf.candidates(L + 1e-9, core)
    assert np.min(np.hypot(P[:, 0] - 3.377083592947, P[:, 1] - 1.34452527605)) < 1e-6


@pytest.mark.parametrize('kind', sorted(rf.KINDS))
def test_core_changes(kind):
    """Each core change keeps the core inside the box; insert and grow add a square, taper removes some.

    Args:
        kind (str): the core change tested (parametrized over refill.KINDS).
    """
    rng = np.random.default_rng(0)
    core, _ = rf.split(N11, 0.5)
    ok = 0
    for _ in range(20):
        c, note = rf.change_core(core, 3.9, rng, kind)
        if c is None:
            continue
        ok += 1
        h = rf.half_extent(c[:, 2])
        assert np.all(c[:, 0] - h > -1e-9) and np.all(c[:, 0] + h < 3.9 + 1e-9)
        if kind in ('insert', 'grow'):
            assert len(c) == len(core) + 1
        if kind == 'taper':
            assert len(c) < len(core)
    assert ok > 0, kind


def _args(tmp_path, **kw):
    """search-refill settings for a small, fast run.

    Returns:
        types.SimpleNamespace: the settings, as argparse would give them.

    Args:
        tmp_path (pathlib.Path): pytest's temporary folder for portfolios and output files.
        **kw: settings that replace the defaults.
    """
    a = dict(n='11', minutes=0.5, batch=6, kinds='none:1,reangle_small:1', upright_tol='0.5', fill_seconds=5, fill_slack=0.02, gap=1e-5,
             loosen=0.025, backend='cpu', precision=64, steps=800, lr_start=0.01, lr_end=1e-8, lp_finish=6,
             lp_turn_seconds=0, keep_going=False, job_limit=60, workers=2, seed=0, log_every=1, apply=True,
             portfolio=str(tmp_path / 'port'), output=str(tmp_path / 'rf.csv'))
    a.update(kw)
    return types.SimpleNamespace(**a)


def test_refill_recovers_a_loosened_record(tmp_path, capsys):
    """A loosened n = 11 record is refilled to a side 0.02 smaller.

    Args:
        tmp_path (pathlib.Path): pytest's temporary folder for portfolios and output files.
        capsys (pytest.CaptureFixture): captures the printed log.
    """
    loose = N11.copy()
    loose[:, :2] *= 1.01                                       # side 3.9059: every square 1 % apart
    p = from_arrays(loose, 'loose11')
    assert validate(p, 0.0).valid and enclosing_side(p) > 3.90
    save_best(p, str(tmp_path / 'port'))
    rf.run(_args(tmp_path, keep_going=True))
    out = capsys.readouterr().out
    assert '5 tilted, 6 upright' in out and 'n=11: 3.90' in out and '->' in out, out[-2000:]
    assert enclosing_side(load_portfolio(str(tmp_path / 'port'))[11]) < 3.8860       # 0.02 better than the start


def test_cli_lists_search_refill():
    """search-refill --help lists --kinds and --upright-tol."""
    h = subprocess.run([sys.executable, '-m', 'squarepak', 'search-refill', '--help'], capture_output=True, text=True).stdout
    assert '--kinds' in h and '--upright-tol' in h
