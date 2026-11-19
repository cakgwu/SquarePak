import types

import numpy as np

from squarepak.optimizers.band import (Blueprint, SHAPES, band_axes, construct, mutate,
                                       penetration, random_blueprint)
from squarepak.optimizers.band_run import search_one
from squarepak.packing.grid import grid


def test_penetration_signs():
    a = np.array([0.5, 0.5, 0.0])
    assert penetration(a, np.array([[1.5, 0.5, 0.0]]))[0] <= 1e-12        # touching
    assert penetration(a, np.array([[1.2, 0.5, 0.3]]))[0] > 0.1           # overlapping
    assert penetration(a, np.array([[3.0, 3.0, 0.4]]))[0] < 0             # apart


def test_shapes_have_axes():
    rng = np.random.default_rng(0)
    for s in SHAPES:
        bp = random_blueprint(rng, (s,))
        assert bp.shape == s and len(band_axes(bp, 12.0)) == (2 if s in ('double', 'v') else 1)
        m = mutate(bp, rng)
        assert m.shape == s and 1 <= m.width <= 5


def test_construct_counts_and_shape():
    bp = Blueprint('straight', 45, 25, 2, 0.0, 0.3)
    a, m = construct(bp, 8.9, 60, tol=0.05)
    assert m >= 60 and a.shape == (60, 3) and np.isfinite(a).all()
    a, m = construct(bp, 8.9, 10 ** 4, tol=0.05)
    assert a is None and m < 10 ** 4


def test_v_shape_builds():
    bp = Blueprint('v', 55, 25, 1, 0.0, 0.0, vertex=0.5, lift=0.5)
    _, m = construct(bp, 10.5, 1, tol=0.05)
    a, _ = construct(bp, 10.5, m, tol=0.05)
    tilted = np.abs(a[:, 2]) > 1e-6
    assert m > 80 and tilted.sum() >= 6


def test_search_one_cpu_smoke(tmp_path):
    class Pool:
        def map(self, f, xs):
            return map(f, xs)
    rows = []
    args = types.SimpleNamespace(minutes=0.15, shapes='straight', candidates=2, polish=1,
                                 squeeze_seconds=2, tol=0.05, steps=10, apply=False,
                                 portfolio=str(tmp_path))
    first, best = search_one(27, grid(27), args, Pool(), None, np.random.default_rng(2),
                             types.SimpleNamespace(writerow=rows.append), log=lambda s: None)
    assert best <= first
