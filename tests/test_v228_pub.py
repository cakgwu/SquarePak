"""Tests for V2.28 pub-fetch, gap, recombine, validate and pub-update (the public-file workflow)."""
import csv
import subprocess
import sys

import pytest

from squarepak import certify, gate, pub
from squarepak.cli import build_parser
from squarepak.geometry.core import enclosing_side
from squarepak.packing.constructive import five_square_seed
from squarepak.packing.grid import grid
from squarepak.portfolio.store import load_portfolio, save_best
from squarepak.submission import export_csv

FAKE_KAGGLE = '''
import sys, pathlib
a = sys.argv[1:]
if a[:2] == ['kernels', 'list']:
    print('Warning: a newer version of the API client is available')
    print('ref,title,author,lastRunTime,totalVotes')
    print('alice/best-nb,Best notebook,Alice,2026-12-19,10')
    print('geiserx/his-nb,His notebook,GeiserX,2026-12-19,5')
elif a[:2] == ['kernels', 'output']:
    out = pathlib.Path(a[a.index('-p') + 1])
    out.mkdir(parents=True, exist_ok=True)
    (out / 'submission.csv').write_text(pathlib.Path(sys.argv[0]).with_name('five.csv').read_text())
elif a[:2] == ['competitions', 'leaderboard']:
    print('teamId,teamName,submissionDate,score')
    print('1,Leader,2026-12-19,22.0399510810')
    print('2,Next,2026-12-19,22.05')
else:
    sys.exit(2)
'''


def _write(path, packings):
    """Write packings as a submission CSV.

    Args:
        path (pathlib.Path): file to write.
        packings (dict[int, Packing]): packings by n.
    """
    path.parent.mkdir(parents=True, exist_ok=True)
    export_csv(packings, str(path), only_improved=False, safety_gap=1e-9)


def _port(tmp_path):
    """A portfolio holding the n = 5 and n = 6 grids.

    Args:
        tmp_path (pathlib.Path): pytest's temporary folder for portfolios and output files.

    Returns:
        str: the portfolio folder.
    """
    port = str(tmp_path / 'port')
    save_best(grid(5), port)
    save_best(grid(6), port)
    return port


def _overlapping_five(path):
    """Write an n = 5 puzzle whose squares overlap (smaller than the record, so it must be rejected).

    Args:
        path (pathlib.Path): file to write.
    """
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open('w', newline='') as fh:
        w = csv.writer(fh)
        w.writerow(['id', 'n', 'square_id', 'x', 'y', 'angle'])
        for i, (x, y) in enumerate([(0.5, 0.5), (1.2, 0.5), (0.5, 1.2), (1.2, 1.2), (0.85, 0.85)]):
            w.writerow([i, 5, i, x, y, 0.0])


def test_best_from_files_keeps_only_better_valid_packings(tmp_path):
    """The record n = 5 is kept with its notebook as source; an overlapping one and the grid n = 6 are not.

    Args:
        tmp_path (pathlib.Path): pytest's temporary folder for portfolios and output files.
    """
    port = load_portfolio(_port(tmp_path))
    _write(tmp_path / 'pub' / 'alice__best-nb' / 'submission.csv', {5: five_square_seed(), 6: grid(6)})
    _overlapping_five(tmp_path / 'pub' / 'bob__bad-nb' / 'submission.csv')
    files = pub.files_from([str(tmp_path / 'pub' / '**' / '*.csv')])
    assert len(files) == 2
    best = pub.best_from_files(files, port, root=str(tmp_path / 'pub'), log=lambda s: None)
    assert set(best) == {5} and best[5][2] == 'alice/best-nb' and best[5][0] < 2.71
    assert pub.best_from_files(files, port, root=str(tmp_path / 'pub'), exclude='alice', log=lambda s: None) == {}


def test_gap_reports_the_available_gain(tmp_path, capsys):
    """gap prints your score, the gain the files offer, the leader gap and writes the list.

    Args:
        tmp_path (pathlib.Path): pytest's temporary folder for portfolios and output files.
        capsys (pytest.CaptureFixture): captures the printed log.
    """
    port = _port(tmp_path)
    _write(tmp_path / 'pub' / 'alice__best-nb' / 'submission.csv', {5: five_square_seed()})
    pub.gap(build_parser().parse_args(['gap', str(tmp_path / 'pub'), '--leader', '22.04', '--portfolio', port,
                                       '--output', str(tmp_path / 'gap.csv')]))
    out = capsys.readouterr().out
    assert 'beat you on 1 puzzle' in out and 'n=   5: 3.000000000 -> 2.707' in out and 'Leader 22.04' in out, out
    assert 'alice__best-nb' in (tmp_path / 'gap.csv').read_text() or 'submission.csv' in (tmp_path / 'gap.csv').read_text()


def test_recombine_dry_run_then_apply_with_polish(tmp_path, capsys, monkeypatch):
    """A dry run saves nothing; --apply saves the better packing, polishes it and lists the source.

    Args:
        tmp_path (pathlib.Path): pytest's temporary folder for portfolios and output files.
        capsys (pytest.CaptureFixture): captures the printed log.
        monkeypatch (pytest.MonkeyPatch): patches attributes, environment variables and sys.modules
            for this test only.
    """
    port = _port(tmp_path)
    _write(tmp_path / 'pub' / 'alice__best-nb' / 'submission.csv', {5: five_square_seed()})
    calls = []
    monkeypatch.setattr(pub, 'run_polish', lambda a: calls.append(a))
    base = ['recombine', str(tmp_path / 'pub'), '--portfolio', port, '--output', str(tmp_path / 'rc.csv')]
    pub.recombine(build_parser().parse_args(base), build_parser)
    assert enclosing_side(load_portfolio(port)[5]) == pytest.approx(3.0, abs=1e-6) and not calls
    pub.recombine(build_parser().parse_args(base + ['--apply', '--seconds', '30']), build_parser)
    out = capsys.readouterr().out
    assert enclosing_side(load_portfolio(port)[5]) < 2.71
    assert len(calls) == 1 and calls[0].n == '5' and calls[0].minutes == pytest.approx(0.5) and calls[0].apply
    assert 'Sources used' in out and 'recombine done' in out


def test_fetch_downloads_top_notebooks_and_skips_excluded(tmp_path, monkeypatch, capsys):
    """pub-fetch lists notebooks, skips excluded owners, downloads into owner__slug and records sources.

    Args:
        tmp_path (pathlib.Path): pytest's temporary folder for portfolios and output files.
        monkeypatch (pytest.MonkeyPatch): patches attributes, environment variables and sys.modules
            for this test only.
        capsys (pytest.CaptureFixture): captures the printed log.
    """
    fake = tmp_path / 'fake_kaggle.py'
    fake.write_text(FAKE_KAGGLE)
    _write(tmp_path / 'five.csv', {5: five_square_seed()})
    (tmp_path / 'follow.txt').write_text('carol/followed-nb  # always\n')
    kag = f'"{sys.executable}" "{fake}"'
    pub.fetch(build_parser().parse_args(['pub-fetch', '--top', '5', '--dest', str(tmp_path / 'pub'), '--kaggle', kag,
                                         '--follow', str(tmp_path / 'follow.txt')]))
    out = capsys.readouterr().out
    assert (tmp_path / 'pub' / 'alice__best-nb' / 'submission.csv').exists()
    assert (tmp_path / 'pub' / 'carol__followed-nb' / 'submission.csv').exists()
    assert not (tmp_path / 'pub' / 'geiserx__his-nb').exists() and 'skipped' in out
    rows = list(csv.DictReader((tmp_path / 'pub' / 'sources.csv').open()))
    assert [r['ref'] for r in rows] == ['alice/best-nb', 'carol/followed-nb'] and rows[0]['status'] == 'ok'
    assert pub.leader_score(pub.kaggle_cmd(kag)) == pytest.approx(22.039951081)


def test_validate_runs_export_certify_gate(tmp_path, monkeypatch, capsys):
    """validate saves --set-best, then runs export, certify --fix and gate with that best.

    Args:
        tmp_path (pathlib.Path): pytest's temporary folder for portfolios and output files.
        monkeypatch (pytest.MonkeyPatch): patches attributes, environment variables and sys.modules
            for this test only.
        capsys (pytest.CaptureFixture): captures the printed log.
    """
    monkeypatch.chdir(tmp_path)
    port = _port(tmp_path)
    pub.validate(build_parser().parse_args(['validate', '--set-best', '22.0787033466']), build_parser)
    seen = []
    monkeypatch.setattr(certify, 'run', lambda a: seen.append(('certify', a.fix, a.input)))

    def fake_gate(a):
        """Record the gate call and exit GREEN.

        Args:
            a (argparse.Namespace): gate's options.

        Raises:
            SystemExit: always, with code 0.
        """
        seen.append(('gate', a.best, a.input))
        raise SystemExit(0)

    monkeypatch.setattr(gate, 'run', fake_gate)
    with pytest.raises(SystemExit) as e:
        pub.validate(build_parser().parse_args(['validate', '--portfolio', port]), build_parser)
    assert e.value.code == 0
    assert (tmp_path / 'outputs' / 'submissions' / 'submission.csv').exists()
    assert seen[0][:2] == ('certify', True) and seen[1][0] == 'gate' and seen[1][1] == pytest.approx(22.0787033466)
    assert 'GREEN: upload' in capsys.readouterr().out


def test_cli_lists_the_pub_commands():
    """The five V2.28 commands are in the CLI."""
    h = subprocess.run([sys.executable, '-m', 'squarepak', '--help'], capture_output=True, text=True).stdout
    assert all(c in h for c in ('pub-fetch', 'gap', 'recombine', 'validate', 'pub-update'))


FAKE_BY_ORDER = '''
import sys, pathlib
a = sys.argv[1:]
if a[:2] == ['kernels', 'list']:
    order = a[a.index('--sort-by') + 1]
    if order == 'dateRun':
        sys.exit('429 Too Many Requests')
    print('ref,title,author,lastRunTime,totalVotes')
    print(f'owner/{order},{order},Owner,2026-12-19,1')
    print('owner/shared,Shared,Owner,2026-12-19,1')
elif a[:2] == ['kernels', 'output']:
    out = pathlib.Path(a[a.index('-p') + 1])
    out.mkdir(parents=True, exist_ok=True)
    (out / 'submission.csv').write_text('id,n,square_id,x,y,angle\\n')
else:
    sys.exit(2)
'''


def test_fetch_merges_orderings_and_survives_a_failed_list(tmp_path, capsys):
    """pub-fetch takes the top notebooks of every --sort ordering, each once, and carries on when one list fails.

    Args:
        tmp_path (pathlib.Path): pytest's temporary folder for portfolios and output files.
        capsys (pytest.CaptureFixture): captures the printed log.
    """
    fake = tmp_path / 'fake_by_order.py'
    fake.write_text(FAKE_BY_ORDER)
    kag = f'"{sys.executable}" "{fake}"'
    pub.fetch(build_parser().parse_args(['pub-fetch', '--dest', str(tmp_path / 'pub'), '--kaggle', kag,
                                         '--follow', str(tmp_path / 'none.txt')]))
    out = capsys.readouterr().out
    rows = [r['ref'] for r in csv.DictReader((tmp_path / 'pub' / 'sources.csv').open())]
    assert rows == ['owner/scoreAscending', 'owner/shared', 'owner/scoreDescending'], rows
    assert 'list by dateRun: FAILED' in out
    with pytest.raises(SystemExit):
        pub.fetch(build_parser().parse_args(['pub-fetch', '--sort', 'bestFirst', '--dest', str(tmp_path / 'pub'),
                                             '--kaggle', kag]))


FAKE_NEEDS_UTF8 = '''
import os, sys, pathlib
a = sys.argv[1:]
if os.environ.get('PYTHONIOENCODING') != 'utf-8' or os.environ.get('PYTHONUTF8') != '1':
    sys.exit("'charmap' codec can't encode character")
sys.stdout.reconfigure(encoding='utf-8')
if a[:2] == ['kernels', 'list']:
    print('ref,title,author,lastRunTime,totalVotes')
    print('alice/emoji-nb,\\U0001f4d0 Squares \\u2013 22.07,Alice,2026-12-19,3')
elif a[:2] == ['kernels', 'output']:
    out = pathlib.Path(a[a.index('-p') + 1])
    out.mkdir(parents=True, exist_ok=True)
    (out / 'submission.csv').write_text('id,n,square_id,x,y,angle\\n')
else:
    sys.exit(2)
'''


def test_fetch_reads_titles_with_emoji(tmp_path, capsys):
    """pub-fetch runs the Kaggle CLI in UTF-8 mode, so titles with emoji do not break it (Windows).

    Args:
        tmp_path (pathlib.Path): pytest's temporary folder for portfolios and output files.
        capsys (pytest.CaptureFixture): captures the printed log.
    """
    fake = tmp_path / 'fake_utf8.py'
    fake.write_text(FAKE_NEEDS_UTF8, encoding='utf-8')
    kag = f'"{sys.executable}" "{fake}"'
    pub.fetch(build_parser().parse_args(['pub-fetch', '--sort', 'dateRun', '--dest', str(tmp_path / 'pub'),
                                         '--kaggle', kag, '--follow', str(tmp_path / 'none.txt')]))
    rows = list(csv.DictReader((tmp_path / 'pub' / 'sources.csv').open(encoding='utf-8')))
    assert [r['ref'] for r in rows] == ['alice/emoji-nb'] and rows[0]['title'].startswith('\U0001f4d0')
