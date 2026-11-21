import math

import numpy as np
import pytest

from squarepak.importers.txt_import import import_npz, parse_npz
from squarepak.validation.checks import validate


def test_npz_record_n5(tmp_path):
    s = 2 + 2 ** -0.5
    xy = np.array([[.5, .5], [s - .5, .5], [.5, s - .5], [s - .5, s - .5], [s / 2, s / 2]])
    th = np.array([0, 0, 0, 0, math.pi / 4])
    f = tmp_path / 'n005.npz'
    np.savez(f, xy=xy, th=th, L=np.float64(s))
    n, L, rows = parse_npz(f)
    assert n == 5 and abs(L - s) < 1e-12
    n, pk, msg = import_npz(f)
    v = validate(pk, tolerance=0.0)
    assert v.valid and abs(v.side - s) < 1e-8


def test_npz_name_mismatch_and_pickle_refused(tmp_path):
    f = tmp_path / 'n004.npz'
    np.savez(f, xy=np.zeros((3, 2)) + [[.5, .5], [1.5, .5], [.5, 1.5]], th=np.zeros(3), L=np.float64(2))
    n, pk, msg = import_npz(f)
    assert pk is None and 'n=4' in msg
    g = tmp_path / 'n001.npz'
    np.savez(g, xy=np.array([{'a': 1}], dtype=object), th=np.zeros(1))
    with pytest.raises(ValueError):
        parse_npz(g)
