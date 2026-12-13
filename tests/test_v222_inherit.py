"""Tests for V2.22 search-inherit: starts built from a better n + 1."""
import subprocess
import sys
import types

import numpy as np

from squarepak.geometry.core import enclosing_side
from squarepak.optimizers import inherit as ih
from squarepak.optimizers.squeeze import from_arrays
from squarepak.portfolio.store import load_portfolio, save_best
from squarepak.validation.checks import validate

sys.path.insert(0, __file__.rsplit('tests', 1)[0] + 'tests')
from test_v221_splice import _tilted_row  # noqa: E402


def _args(tmp_path, **kw):
    """search-inherit settings for a small, fast run.

    Returns:
        types.SimpleNamespace: the settings, as argparse would give them.

    Args:
        tmp_path (pathlib.Path): pytest's temporary folder for portfolios and output files.
        **kw: settings that replace the defaults.
    """
    a = dict(n='29', from_k='1', straighten=4, donors=None, minutes=0.5, gap=1e-5, backend='cpu', precision=64,
             batch=8, steps=600, lr_start=0.02, lr_end=1e-9, polish=8, lp_finish=8, lp_turn=1, lp_turn_seconds=2,
             lp_turn_within=1e-3, keep_going=False, job_limit=60, squeeze_seconds=0, workers=2, seed=0,
             log_every=1, apply=True, portfolio=str(tmp_path / 'port'), output=str(tmp_path / 'o.csv'))
    a.update(kw)
    return types.SimpleNamespace(**a)


def _grid65():
    """A 6 x 5 grid of 30 upright squares, spaced 1e-9 apart.

    Returns:
        numpy.ndarray: (30, 3) array of (x, y, angle).
    """
    return np.array([[x * (1 + 1e-9) + 0.5, y * (1 + 1e-9) + 0.5, 0.0] for y in range(5) for x in range(6)])


def test_make_start_removes_k_and_straightens():
    """make_start removes k squares and sometimes straightens every tilt."""
    rng = np.random.default_rng(0)
    p = _tilted_row(_grid65(), 0.5, 5.5)                    # one tilted square
    seen_straight = False
    for _ in range(30):
        a, tag = ih.make_start(p, 2, 4, 6.2, rng)
        assert len(a) == 28 and tag.startswith('-2sq')
        if 'straight' in tag:
            seen_straight = True
            assert not ih.tilted(a).any()
    assert seen_straight


def test_filter_rejects_trivial_and_blocked():
    """trivial_or_blocked rejects starts with no tilt or with a full upright line."""
    g = _grid65()
    assert ih.trivial_or_blocked(g, 6.1) == 'no tilted square'
    t = _tilted_row(g, 4.5, 0.5)                            # rows 0-3 still hold 6 upright squares
    assert '6 upright squares' in ih.trivial_or_blocked(t, 6.0)
    assert ih.trivial_or_blocked(t, 6.2) is None


def test_inherit_builds_n_from_a_better_n_plus_1(tmp_path, capsys):
    """A better n = 30 gives n = 29 a smaller packing.

    Args:
        tmp_path (pathlib.Path): pytest's temporary folder for portfolios and output files.
        capsys (pytest.CaptureFixture): captures the printed log.
    """
    g = _grid65()                                            # n = 30 at side 6.000000005
    bad = _tilted_row(g, 0.5, 5.5)                           # bottom row has a turned square: side 6.158
    bad29 = bad[np.argsort(-bad[:, 1] - bad[:, 0])][1:]      # drop one top-row square: still 6.158
    p29, p30 = from_arrays(bad29, 'bad29'), from_arrays(g, 'grid30')
    assert validate(p29, 0.0).valid and validate(p30, 0.0).valid
    side29 = enclosing_side(p29)
    assert side29 > 6.15
    save_best(p29, str(tmp_path / 'port'))
    save_best(p30, str(tmp_path / 'port'))
    ih.run(_args(tmp_path))
    out = capsys.readouterr().out
    assert '1 parent(s): n30' in out and 'n=29: 6.15' in out and '->' in out, out
    new = enclosing_side(load_portfolio(str(tmp_path / 'port'))[29])
    assert new < 6.0 + 1e-6 and new < side29 - 0.15


def test_no_parent_is_reported(tmp_path, capsys):
    """A puzzle without a saved n + 1 is skipped with a message.

    Args:
        tmp_path (pathlib.Path): pytest's temporary folder for portfolios and output files.
        capsys (pytest.CaptureFixture): captures the printed log.
    """
    save_best(from_arrays(_tilted_row(_grid65(), 0.5, 5.5), 'x'), str(tmp_path / 'port'))
    ih.run(_args(tmp_path, n='30', from_k='1'))
    assert 'no parent packing of n+1; skipped' in capsys.readouterr().out


def test_cli_lists_search_inherit():
    """search-inherit --help lists --straighten and --from."""
    h = subprocess.run([sys.executable, '-m', 'squarepak', 'search-inherit', '--help'],
                       capture_output=True, text=True).stdout
    assert '--straighten' in h and '--from' in h
