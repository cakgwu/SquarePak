"""Tests for the V2.9 squeeze: energy gradient, exact solve, neighbor seeds and monotone fill."""
import math

import numpy as np

from squarepak.geometry.core import enclosing_side
from squarepak.optimizers.squeeze import (
    PAIR_RADIUS,
    _pairs,
    energy_grad,
    from_arrays,
    improve,
    insertion_seeds,
    monotone_fill,
    removal_seeds,
    solve_at,
    squeeze,
    to_arrays,
)
from squarepak.packing import diagonal
from squarepak.packing.grid import grid
from squarepak.validation.checks import validate


def test_gradient_matches_finite_differences():
    """energy_grad matches finite differences."""
    rng = np.random.default_rng(0)
    n, L = 10, 3.0
    a = np.column_stack([rng.uniform(.3, 2.7, n), rng.uniform(.3, 2.7, n), rng.uniform(-1, 1, n)])
    z = a.T.ravel()
    pairs = _pairs(a, PAIR_RADIUS)
    e, g = energy_grad(z, n, L, pairs, .5)
    assert e > 0
    h = 1e-7
    for k in range(len(z)):
        zp, zm = z.copy(), z.copy()
        zp[k] += h
        zm[k] -= h
        num = (energy_grad(zp, n, L, pairs, .5)[0] - energy_grad(zm, n, L, pairs, .5)[0]) / (2 * h)
        assert abs(num - g[k]) < 1e-5


def test_solve_at_returns_exactly_valid_packing():
    """solve_at turns an overlapping start into an exactly valid packing."""
    a = to_arrays(grid(9)) * np.array([0.9, 0.9, 1.0])   # overlapping start
    sol = solve_at(a, 3.0 + 1e-6)
    assert sol is not None
    p = from_arrays(sol, 't')
    assert validate(p, tolerance=0.).valid
    assert enclosing_side(p) <= 3.0 + 1e-6


def test_squeeze_improves_n19_and_stays_valid():
    """squeeze improves the n = 19 diagonal seed and stays valid."""
    shapes = diagonal.enumerate_shapes(1, 40, 6)
    seed = diagonal.construct(shapes[19][1])
    r = squeeze(seed, time_limit=15, seed=1)
    assert r.packing is not None and r.packing.n == 19
    assert validate(r.packing, tolerance=0.).valid
    assert r.best_side < enclosing_side(seed) - 1e-3


def test_neighbor_seeds_have_right_counts():
    """Removal seeds hold n - 1 squares and insertion seeds n + 1."""
    p = grid(20)
    assert all(s.n == 19 for s in removal_seeds(p, 5))
    assert all(s.n == 21 for s in insertion_seeds(p, 4))


def test_monotone_fill_valid_and_monotone():
    """monotone_fill keeps sides non-decreasing in n and every packing valid."""
    shapes = diagonal.enumerate_shapes(1, 60, 6)
    port = {n: (diagonal.construct(shapes[n][1]) if n in shapes and shapes[n][0] < math.ceil(math.sqrt(n))
                else grid(n)) for n in range(1, 61)}
    changed = monotone_fill(port, max_n=60)
    assert changed
    port.update(changed)
    for n, p in changed.items():
        assert p.n == n and validate(p, tolerance=0.).valid
    for n in range(1, 60):
        assert enclosing_side(port[n]) <= enclosing_side(port[n + 1]) + 1e-9


def test_improve_never_returns_worse_or_invalid():
    """improve returns only valid packings below the grid side."""
    port = {n: grid(n) for n in range(10, 13)}
    r = improve(11, port, time_limit=4)
    if r.packing is not None:
        assert validate(r.packing, tolerance=0.).valid
        assert r.best_side < 4.0
