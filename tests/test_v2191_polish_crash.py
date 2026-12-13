"""Tests for V2.19.1 and V2.19.6: polish-angles survives dying and hung workers."""
import types

from squarepak.optimizers.polish_run import parse_n, run
from squarepak.packing.grid import grid
from squarepak.portfolio.store import save_best


def test_parse_n_ranges():
    """parse_n expands comma lists and ranges."""
    assert parse_n('5,8-10, 12') == [5, 8, 9, 10, 12]


def test_run_survives_dying_worker(tmp_path, monkeypatch, capsys):
    """A worker that dies is restarted and the run finishes.

    Args:
        tmp_path (pathlib.Path): pytest's temporary folder for portfolios and output files.
        monkeypatch (pytest.MonkeyPatch): patches attributes, environment variables and sys.modules for this test only.
        capsys (pytest.CaptureFixture): captures the printed log.
    """
    port = tmp_path / 'port'
    for n in (5, 6, 7, 8, 10, 11):
        save_best(grid(n), str(port))
    monkeypatch.setenv('SQUAREPAK_TEST_CRASH_N', '7')
    args = types.SimpleNamespace(seeds=0, top_gaps=0, all=False, n='5-11', minutes=0.02, workers=2,
                                 seed=0, apply=False, portfolio=str(port), output=str(tmp_path / 'o.csv'))
    run(args)
    out = capsys.readouterr().out
    assert 'A worker process died' in out
    assert 'n=7: worker died again on this puzzle; skipped' in out
    for n in (5, 6, 8, 10, 11):                    # every other puzzle still finished
        assert f'n={n}: ' in out
    assert 'skipped (crashed or hung): [7]' in out


def test_run_skips_hung_puzzle(tmp_path, monkeypatch, capsys):
    """A puzzle past --hang-limit is skipped and the run finishes.

    Args:
        tmp_path (pathlib.Path): pytest's temporary folder for portfolios and output files.
        monkeypatch (pytest.MonkeyPatch): patches attributes, environment variables and sys.modules for this test only.
        capsys (pytest.CaptureFixture): captures the printed log.
    """
    port = tmp_path / 'port'
    for n in (5, 6, 7, 8, 10, 11):
        save_best(grid(n), str(port))
    monkeypatch.setenv('SQUAREPAK_TEST_HANG_N', '8')
    args = types.SimpleNamespace(seeds=0, top_gaps=0, all=False, n='5-11', minutes=0.02, workers=2,
                                 seed=0, apply=False, portfolio=str(port), output=str(tmp_path / 'o.csv'),
                                 hang_limit=0.1)
    run(args)
    out = capsys.readouterr().out
    assert 'n=8: still running after' in out
    for n in (5, 6, 7, 10, 11):
        assert f'n={n}: ' in out
    assert 'skipped (crashed or hung): [8]' in out
