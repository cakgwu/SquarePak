"""Tests for V2.28.5: skip.txt, make-skip, and the commands leaving the listed puzzles out."""
import types

import pytest

from squarepak.cli import build_parser, main
from squarepak.packing.constructive import constructive_seed
from squarepak.packing.grid import grid
from squarepak.portfolio.store import save_best
from squarepak.skiplist import apply_skip, classify, read_skip, write_skip


def test_read_skip_reads_lines_lists_ranges_and_comments(tmp_path):
    """read_skip takes one per line, comma lists, ranges and # comments; a bad entry names its line.

    Args:
        tmp_path (pathlib.Path): pytest's temporary folder for portfolios and output files.
    """
    f = tmp_path / 'skip.txt'
    f.write_text('# settled\n81\n72-75, 99  # trivial\n\n5 10\n')
    assert read_skip(f) == {81, 72, 73, 74, 75, 99, 5, 10}
    assert read_skip(tmp_path / 'missing.txt') == set()
    f.write_text('81\nabc\n')
    with pytest.raises(ValueError, match='line 2'):
        read_skip(f)


def test_classify_matches_the_spreadsheet_statuses():
    """classify gives the spreadsheet's settled statuses, and None for puzzles that may improve."""
    assert classify(81, 9.0) == 'Perfect square (proven)'
    assert classify(80, 9.000000001) == 'Trivial packing (proven)'
    assert classify(79, 9.0) == 'Trivial packing (proven)'
    assert classify(72, 9.000000001) == 'Trivial packing (best known)'
    assert classify(6, 3.0) == 'Trivial packing (proven)'
    assert classify(5, 2.707106781) == 'Proven optimal'
    assert classify(605, 24.999837546) is None
    assert classify(71, 8.944071566) is None


def test_apply_skip_filters_unless_no_skip(tmp_path, monkeypatch):
    """apply_skip drops listed puzzles and says so; --no-skip and a missing file change nothing.

    Args:
        tmp_path (pathlib.Path): pytest's temporary folder for portfolios and output files.
        monkeypatch (pytest.MonkeyPatch): patches attributes, environment variables and sys.modules
            for this test only.
    """
    monkeypatch.delenv('SQUAREPAK_NO_SKIP', raising=False)
    f = tmp_path / 'skip.txt'
    f.write_text('72-78\n')
    said = []
    args = types.SimpleNamespace(skip_file=str(f), no_skip=False)
    assert apply_skip([70, 71, 72, 77, 82], args, log=said.append) == [70, 71, 82]
    assert 'skipping 2 of 5' in said[0]
    assert apply_skip([72, 82], types.SimpleNamespace(skip_file=str(f), no_skip=True)) == [72, 82]
    assert apply_skip([72], types.SimpleNamespace(skip_file=str(tmp_path / 'none.txt'), no_skip=False)) == [72]
    pairs = [('n', 72), ('band', 9), ('n', 82)]
    assert apply_skip(pairs, args, key=lambda t: t[1] if t[0] == 'n' else None, log=said.append) == pairs[1:]


def test_make_skip_writes_settled_puzzles_from_the_portfolio(tmp_path, capsys):
    """make-skip lists grids at their trivial side but not a tilted packing that beats it.

    Args:
        tmp_path (pathlib.Path): pytest's temporary folder for portfolios and output files.
        capsys (pytest.CaptureFixture): captures the printed log.
    """
    port = tmp_path / 'port'
    save_best(constructive_seed(5), str(port))           # 2.707..., proven optimal
    for n in (11, 72):
        save_best(grid(n), str(port))
    out = tmp_path / 'skip.txt'
    main(['make-skip', '--portfolio', str(port), '--output', str(out)])
    skip = read_skip(out)
    assert {5, 72, 81, 4}.issubset(skip) and 11 in skip and 605 in skip
    assert 'make-skip:' in capsys.readouterr().out
    groups = write_skip({5: constructive_seed(5)}, out)
    assert 5 in groups['Proven optimal']


def test_polish_angles_leaves_skipped_puzzles_out(tmp_path, monkeypatch, capsys):
    """polish-angles skips what skip.txt lists, and --no-skip brings it back.

    Args:
        tmp_path (pathlib.Path): pytest's temporary folder for portfolios and output files.
        capsys (pytest.CaptureFixture): captures the printed log.
        monkeypatch (pytest.MonkeyPatch): patches attributes, environment variables and sys.modules
            for this test only.
    """
    monkeypatch.delenv('SQUAREPAK_NO_SKIP', raising=False)
    port = tmp_path / 'port'
    for n in (2, 3, 5):
        save_best(grid(n), str(port))
    skip = tmp_path / 'skip.txt'
    skip.write_text('2\n3\n')
    common = ['--n', '2,3,5', '--minutes', '0.02', '--workers', '1', '--portfolio', str(port),
              '--output', str(tmp_path / 'p.csv'), '--skip-file', str(skip)]
    main(['polish-angles', *common])
    out = capsys.readouterr().out
    assert 'skipping 2 of 3 puzzle(s)' in out and '1 puzzle(s)' in out
    main(['polish-angles', *common, '--no-skip'])
    assert '3 puzzle(s)' in capsys.readouterr().out


@pytest.mark.parametrize('cmd', ['polish-angles', 'search-ga', 'search-soft', 'search-refill', 'search-inherit',
                                 'search-splice', 'search-insert', 'search-basin', 'search-band', 'search-squeeze'])
def test_every_compute_command_has_the_skip_options(cmd):
    """polish-angles and every search-* command accept --skip-file and --no-skip.

    Args:
        cmd (str): the command (parametrized).
    """
    extra = ['--n', '5'] if cmd in ('search-ga', 'search-soft', 'search-refill', 'search-inherit') else []
    if cmd == 'search-splice':
        extra = ['--donors', 'donors.csv']
    args = build_parser().parse_args([cmd, *extra, '--skip-file', 'x.txt', '--no-skip'])
    assert args.skip_file == 'x.txt' and args.no_skip is True


def test_environment_variable_ignores_the_skip_file(tmp_path, monkeypatch):
    """SQUAREPAK_NO_SKIP=1 makes every command ignore the skip file.

    Args:
        tmp_path (pathlib.Path): pytest's temporary folder for portfolios and output files.
        monkeypatch (pytest.MonkeyPatch): patches attributes, environment variables and sys.modules
            for this test only.
    """
    f = tmp_path / 'skip.txt'
    f.write_text('72\n')
    args = types.SimpleNamespace(skip_file=str(f), no_skip=False)
    monkeypatch.setenv('SQUAREPAK_NO_SKIP', '1')
    assert apply_skip([72, 82], args) == [72, 82]
    monkeypatch.delenv('SQUAREPAK_NO_SKIP')
    assert apply_skip([72, 82], args, log=lambda s: None) == [82]
