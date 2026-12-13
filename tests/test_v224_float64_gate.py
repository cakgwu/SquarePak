"""Tests for V2.24: certify's float64 check, its dilation ladder, and the gate verdict."""
import csv
import types
from decimal import Decimal

import pytest

from squarepak import certify, gate
from squarepak.certify import DILATIONS

FAKE_METRIC = '''
import math
from decimal import Decimal
def evaluate_single_puzzle(n, rows):
    """Toy stand-in for the official metric: upright squares only, exact decimals, and a contact
    (gap exactly 0) counts as an overlap, as an uncertifiable contact does in the real metric."""
    pts = [(Decimal(r["x"]), Decimal(r["y"])) for r in rows]
    for i in range(len(pts)):
        for j in range(i + 1, len(pts)):
            if max(abs(pts[i][0] - pts[j][0]), abs(pts[i][1] - pts[j][1])) <= 1:
                return n, float(math.ceil(math.sqrt(n)) / math.sqrt(n) - 1), None, f"infeasible: squares {i} and {j} touch or overlap"
    xs = [p[0] for p in pts]; ys = [p[1] for p in pts]
    side = float(max(max(xs) - min(xs), max(ys) - min(ys)) + 1)
    return n, side / math.sqrt(n) - 1, str(side), "ok"
'''


def _write(path, puzzles):
    """Write a submission CSV of upright squares, with coordinates as given.

    Args:
        path (pathlib.Path): file to write.
        puzzles (list[tuple[int, list[tuple[str, str]]]]): (n, [(x, y), ...]) pairs.
    """
    with open(path, 'w', newline='') as fh:
        w = csv.writer(fh)
        w.writerow(['id', 'n', 'square_id', 'x', 'y', 'angle'])
        rid = 0
        for n, sq in puzzles:
            for k, (x, y) in enumerate(sq):
                w.writerow([rid, n, k, x, y, '0'])
                rid += 1


def _metric(tmp_path):
    """Write the fake metric and make certify load it again.

    Returns:
        str: path of the fake metric file.

    Args:
        tmp_path (pathlib.Path): pytest's temporary folder for portfolios and output files.
    """
    m = tmp_path / 'fake_metric.py'
    m.write_text(FAKE_METRIC)
    certify._METRIC = None
    return str(m)


def test_ladder_is_smallest_first():
    """The dilation ladder runs from 1e-15 up to 1e-5, smallest first."""
    assert DILATIONS[0] == 1e-15 and DILATIONS[:3] == (1e-15, 2e-15, 5e-15)
    assert list(DILATIONS) == sorted(DILATIONS) and DILATIONS[-1] == 1e-5


def test_float64_rounding_is_caught_and_fixed(tmp_path, capsys):
    """A pair that touches only in float64 is caught and fixed by dilation.

    Args:
        tmp_path (pathlib.Path): pytest's temporary folder for portfolios and output files.
        capsys (pytest.CaptureFixture): captures the printed log.
    """
    metric = _metric(tmp_path)
    # the strings are 1e-17 apart (pass), but read as float64 they touch exactly (fail)
    sub = tmp_path / 'sub.csv'
    _write(sub, [(1, [('0.5', '0.5')]), (2, [('0.5', '0.5'), ('1.50000000000000001', '0.5')])])
    assert Decimal('1.50000000000000001') - Decimal('0.5') > 1 and float('1.50000000000000001') - 0.5 == 1.0
    args = types.SimpleNamespace(metric=metric, input=str(sub), workers=1, fix=True,
                                 output=str(tmp_path / 'cert.csv'), report=str(tmp_path / 'rep.csv'))
    certify.run(args)
    out = capsys.readouterr().out
    assert 'n=2: fixed with dilation 1e-15 (was: float64: infeasible' in out
    rep = {r['n']: r for r in csv.DictReader(open(tmp_path / 'rep.csv'))}
    assert rep['2']['status'] == 'fixed' and 'dilation 1e-15' in rep['2']['reason']   # the smallest step was enough
    rows = [r for r in csv.DictReader(open(tmp_path / 'cert.csv')) if r['n'] == '2']
    assert float(rows[1]['x']) - float(rows[0]['x']) > 1.0


def test_gate_green_and_red(tmp_path, capsys):
    """gate writes GREEN for a clean file and RED for a worse one.

    Args:
        tmp_path (pathlib.Path): pytest's temporary folder for portfolios and output files.
        capsys (pytest.CaptureFixture): captures the printed log.
    """
    metric = _metric(tmp_path)
    good = [(1, [('0.5', '0.5')]), (2, [('0.5', '0.5'), ('1.5000001', '0.5')]),
            (3, [('0.5', '0.5'), ('1.5000001', '0.5'), ('0.5', '1.5000001')])]
    sub = tmp_path / 'sub.csv'
    _write(sub, good)
    a = types.SimpleNamespace(input=str(sub), metric=metric, best=None, out=str(tmp_path / 'g'), workers=1, n_max=3)
    with pytest.raises(SystemExit) as e:
        gate.run(a)
    assert e.value.code == 0 and (tmp_path / 'g' / 'GREEN').exists()
    a.best = 0.0                                                   # cannot beat 0: RED
    with pytest.raises(SystemExit) as e:
        gate.run(a)
    assert e.value.code == 1 and (tmp_path / 'g' / 'RED').exists() and not (tmp_path / 'g' / 'GREEN').exists()
    _write(sub, good[:2] + [(3, [('0.5', '0.5'), ('1.50000000000000001', '0.5'), ('0.5', '1.6')])])
    a.best = None
    with pytest.raises(SystemExit):
        gate.run(a)
    rep = (tmp_path / 'g' / 'gate-report.txt').read_text()
    assert 'RED' in rep and 'n=3: float64: infeasible' in rep
    _write(sub, good[:2])                                          # n = 3 missing
    with pytest.raises(SystemExit):
        gate.run(a)
    assert 'n=3 is missing' in (tmp_path / 'g' / 'gate-report.txt').read_text()
