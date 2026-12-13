"""Tests for V2.17 band blueprints: penetration, shapes, construction and search."""
import math
import types

import numpy as np

from squarepak.optimizers.band import (
    SHAPES,
    Blueprint,
    band_axes,
    construct,
    mutate,
    penetration,
    random_blueprint,
)
from squarepak.optimizers.band_run import search_one
from squarepak.optimizers.squeeze import to_arrays
from squarepak.packing.grid import grid


def test_penetration_signs():
    """penetration is zero when touching, positive when overlapping and negative when apart."""
    a = np.array([0.5, 0.5, 0.0])
    assert penetration(a, np.array([[1.5, 0.5, 0.0]]))[0] <= 1e-12        # touching
    assert penetration(a, np.array([[1.2, 0.5, 0.3]]))[0] > 0.1           # overlapping
    assert penetration(a, np.array([[3.0, 3.0, 0.4]]))[0] < 0             # apart


def test_shapes_have_axes():
    """Each blueprint shape has the expected number of band axes."""
    rng = np.random.default_rng(0)
    want = {'straight': 1, 'herringbone': 1, 'corner': 1, 'double': 2, 'v': 2, 'composition': 2,
            'patch': 0, 'redesign': 0}
    for s in SHAPES:
        bp = random_blueprint(rng, (s,))
        n_axes = len(band_axes(bp, 12.0))
        if s in ('stacks', 'lframe'):
            assert n_axes == (2 if bp.wh else 1)
        else:
            assert bp.shape == s and n_axes == want[s]
        m = mutate(bp, rng)
        assert m.shape == s and 1 <= m.width <= 8


def test_construct_counts_and_shape():
    """construct fills at least n squares, or returns None when n does not fit."""
    bp = Blueprint('straight', 45, 25, 2, 0.0, 0.3)
    a, m = construct(bp, 8.9, 60, tol=0.05)
    assert m >= 60 and a.shape == (60, 3) and np.isfinite(a).all()
    a, m = construct(bp, 8.9, 10 ** 4, tol=0.05)
    assert a is None and m < 10 ** 4


def test_v_shape_builds():
    """The V shape builds with at least six tilted squares."""
    bp = Blueprint('v', 55, 25, 1, 0.0, 0.0, vertex=0.5, lift=0.5)
    _, m = construct(bp, 10.5, 1, tol=0.05)
    a, _ = construct(bp, 10.5, m, tol=0.05)
    tilted = np.abs(a[:, 2]) > 1e-6
    assert m > 80 and tilted.sum() >= 6


def test_search_one_cpu_smoke(tmp_path):
    """A short CPU search_one runs and never returns a worse side.

    Args:
        tmp_path (pathlib.Path): pytest's temporary folder for portfolios and output files.
    """
    class Pool:
        """Stand-in for a worker pool that runs every job in this process."""
        def map(self, f, xs):
            """Run f over xs in this process.

            Args:
                f (Callable): the job function.
                xs (Iterable): the job arguments.

            Returns:
                Iterator: f(x) for each x, lazily.
            """
            return map(f, xs)
    rows = []
    args = types.SimpleNamespace(minutes=0.15, shapes='straight,redesign', candidates=2, polish=1,
                                 squeeze_seconds=2, tol=0.05, steps=10, apply=False,
                                 portfolio=str(tmp_path))
    first, best = search_one(27, grid(27), args, Pool(), None, np.random.default_rng(2),
                             types.SimpleNamespace(writerow=rows.append), log=lambda s: None)
    assert best <= first


def test_new_shapes_build():
    """The corner, herringbone, patch, composition and redesign shapes all build."""
    base = to_arrays(grid(60))
    for s in ('corner', 'herringbone', 'patch', 'composition', 'redesign'):
        bp = random_blueprint(np.random.default_rng(5), (s,))
        a, m = construct(bp, 8.9, 1, tol=0.05, base=base)
        assert m > 40, (s, m)
        assert a is not None and np.isfinite(a).all()


def test_herringbone_has_both_tilts():
    """A herringbone layout holds squares tilted both ways."""
    bp = Blueprint('herringbone', 45, 25, 2, 0.0, 0.3)
    _, m = construct(bp, 10.6, 1, tol=0.05)
    a, _ = construct(bp, 10.6, m, tol=0.05)
    t = np.degrees(a[:, 2])
    assert (t > 1).any() and (t < -1).any()


def test_redesign_keeps_upright_region():
    """A redesign of a 7 x 7 grid keeps all 49 squares."""
    base = to_arrays(grid(49))                    # 7x7 grid, side 7
    bp = Blueprint('redesign', 45, 25, 1, 0.0, 0.8, cx=0.8, cy=0.2, r=1.6)
    a, m = construct(bp, 7.0, 49, tol=0.05, base=base)
    assert m == 49


def test_margin_cap_below_integer():
    """The side cap stays just below the next integer."""
    best = 18.8228757
    cap = math.floor(best) + 1 - 1e-3
    assert cap < 19 and min(best + 0.15, cap) == best + 0.15 and min(best + 0.25, cap) == cap
