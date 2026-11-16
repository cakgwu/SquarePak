import math
import numpy as np
from squarepak.models import Packing, Square
from squarepak.packing.grid import grid
from squarepak.packing import diagonal
from squarepak.validation.checks import validate
from squarepak.geometry.core import enclosing_side
from squarepak.optimizers.squeeze import (energy_grad, _pairs, PAIR_RADIUS, squeeze, solve_at,
                                          from_arrays, to_arrays, removal_seeds, insertion_seeds,
                                          monotone_fill, improve)


def test_gradient_matches_finite_differences():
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
    a = to_arrays(grid(9)) * np.array([0.9, 0.9, 1.0])   # overlapping start
    sol = solve_at(a, 3.0 + 1e-6)
    assert sol is not None
    p = from_arrays(sol, 't')
    assert validate(p, tolerance=0.).valid
    assert enclosing_side(p) <= 3.0 + 1e-6


def test_squeeze_improves_n19_and_stays_valid():
    shapes = diagonal.enumerate_shapes(1, 40, 6)
    seed = diagonal.construct(shapes[19][1])
    r = squeeze(seed, time_limit=15, seed=1)
    assert r.packing is not None and r.packing.n == 19
    assert validate(r.packing, tolerance=0.).valid
    assert r.best_side < enclosing_side(seed) - 1e-3


def test_neighbor_seeds_have_right_counts():
    p = grid(20)
    assert all(s.n == 19 for s in removal_seeds(p, 5))
    assert all(s.n == 21 for s in insertion_seeds(p, 4))


def test_monotone_fill_valid_and_monotone():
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
    port = {n: grid(n) for n in range(10, 13)}
    r = improve(11, port, time_limit=4)
    if r.packing is not None:
        assert validate(r.packing, tolerance=0.).valid
        assert r.best_side < 4.0
