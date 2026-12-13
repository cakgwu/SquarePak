"""Tests for V2.19: the fixed-angle LP, angle classes, polish, stacks, lframe and gap fill."""
import math

import numpy as np

from squarepak.optimizers.band import construct, gap_fill, random_blueprint
from squarepak.optimizers.lp_polish import angle_classes, lp_solve, polish
from squarepak.optimizers.squeeze import from_arrays, to_arrays
from squarepak.packing.grid import grid
from squarepak.validation.checks import validate


def test_lp_shrinks_loose_grid_to_exact_side():
    """lp_solve shrinks a spread-out 3 x 3 grid back to side 3."""
    a = to_arrays(grid(9))
    a[:, :2] *= 1.05                               # spread out: side 3.15
    P, L = lp_solve(a[:, :2], a[:, 2])
    assert abs(L - 3.0) < 1e-6
    assert validate(from_arrays(np.column_stack([P, a[:, 2]]), 't'), 0.0).valid


def test_lp_keeps_tilted_packing_valid():
    # n=5 record: 4 corners + 1 square at 45 degrees, side 2 + 1/sqrt(2)
    """lp_solve keeps the n = 5 record valid and near its side."""
    s = 2 + 1 / math.sqrt(2)
    a = np.array([[.5, .5, 0], [s - .5, .5, 0], [.5, s - .5, 0], [s - .5, s - .5, 0],
                  [s / 2, s / 2, math.pi / 4]])
    a[:, :2] *= 1.01
    P, L = lp_solve(a[:, :2], a[:, 2])
    assert L < s * 1.0101 and abs(L - s) < 1e-3
    assert validate(from_arrays(np.column_stack([P, a[:, 2]]), 't'), 0.0).valid


def test_angle_classes_group_by_tilt():
    """angle_classes groups squares tilted alike."""
    T = np.radians([0, 0, 0.1, 25, 25.2, -20])
    groups = angle_classes(T, bin_deg=0.5)
    sizes = sorted(len(g) for g in groups)
    assert sizes == [1, 2, 3]


def test_polish_returns_valid():
    """polish returns a valid packing no larger than the grid side."""
    a = to_arrays(grid(10))
    a[:, :2] *= 1.02
    out, L = polish(a, seconds=3)
    assert L <= 4.0 + 1e-6 and validate(from_arrays(out, 't'), 0.0).valid


def test_stacks_and_lframe_build():
    """The stacks and lframe shapes build more than 130 squares."""
    for s in ('stacks', 'lframe'):
        bp = random_blueprint(np.random.default_rng(3), (s,))
        _, m = construct(bp, 12.8, 1, tol=0.05)
        assert m > 130, (s, m)


def test_gap_fill_adds_square_in_hole():
    """gap_fill puts a square back into an empty corner."""
    a = to_arrays(grid(9))
    a = a[np.argsort(a[:, 0] + a[:, 1])][1:]       # remove the corner square
    b = gap_fill(a, 3.0, 0.05)
    assert len(b) == 9


def test_polish_options_accepted():
    """polish accepts each tuning option and stays valid."""
    a = to_arrays(grid(10))
    a[:, :2] *= 1.02
    for opts in ({'deltas': (1e-2, 1e-3)}, {'bin_deg': 2.0}, {'trust': 0.5}, {'single_upright': True}):
        out, L = polish(a, seconds=2, **opts)
        assert L <= 4.0 + 1e-6 and validate(from_arrays(out, 't'), 0.0).valid
