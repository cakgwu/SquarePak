import math
import types

import numpy as np

from squarepak.optimizers.basin_core import NumpyOps, batched_energy, padded_pairs, perturb, make_batch
from squarepak.optimizers.basin import load_reference, top_gaps, search_one
from squarepak.optimizers.squeeze import energy_grad, to_arrays
from squarepak.packing.grid import grid


def test_reference_covers_all_n():
    ref = load_reference()
    assert len(ref) == 1000
    assert all(r['best'] <= math.ceil(math.sqrt(n)) + 1e-12 for n, r in ref.items())


def test_top_gaps_on_grid_portfolio():
    port = {n: grid(n) for n in range(2, 60)}
    ns = top_gaps(port, 5)
    assert len(ns) == 5 and all(math.isqrt(n) ** 2 != n for n in ns)


def test_batched_energy_matches_scalar():
    rng = np.random.default_rng(3)
    n, L, h0 = 12, 3.4, 0.5
    Zs = np.stack([np.column_stack([rng.uniform(.3, 3.1, n), rng.uniform(.3, 3.1, n), rng.uniform(-1, 1, n)])
                   for _ in range(2)])
    pi, pj, mask, _ = padded_pairs(Zs)
    E = batched_energy(NumpyOps, Zs, pi, pj, mask, np.full(2, L), h0)
    for b in range(2):
        sel = mask[b] > 0
        e, _ = energy_grad(Zs[b].T.ravel(), n, L, np.column_stack([pi[b][sel], pj[b][sel]]).astype(np.int64), h0)
        assert abs(E[b] - e) <= 1e-12 * max(1.0, abs(e))


def test_perturb_and_batch_finite():
    rng = np.random.default_rng(0)
    a = to_arrays(grid(7))
    for _ in range(20):
        b, names = perturb(a, rng)
        assert b.shape == a.shape and np.isfinite(b).all() and names
    Zs, names = make_batch(a, 2.9, 8, rng)
    assert Zs.shape == (8, 7, 3) and len(names) == 8


def test_search_one_cpu_runs(tmp_path):
    class Pool:
        def map(self, f, xs):
            return map(f, xs)
    rows = []
    w = types.SimpleNamespace(writerow=rows.append)
    args = types.SimpleNamespace(minutes=0.05, backend='cpu', polish=2, batch=4, steps=10,
                                 apply=False, portfolio=str(tmp_path))
    first, best = search_one(5, grid(5), args, Pool(), None, np.random.default_rng(1), w, log=lambda s: None)
    assert best <= first


def test_square_violation_grid_is_clean():
    from squarepak.optimizers.basin_core import square_violation
    a = to_arrays(grid(9))
    assert square_violation(a, 3.0).max() < 1e-9
    a[0, :2] = a[1, :2] + 0.3
    assert square_violation(a, 3.0).max() > 0.1


def test_seed_gain_counts_extensions():
    from squarepak.optimizers.seeds import seed_gain, current_sides
    from squarepak.packing.lextend import count_for
    sides = current_sides({}, 200)                    # all grid sides
    gain, imp = seed_gain(5, 2.708, sides, 200)       # n=5 record side, vs grid 3
    assert 5 in imp and count_for(5, 2.708, 1) in imp and gain > 0


def test_rank_seeds_skips_records_by_default():
    from squarepak.optimizers.seeds import rank_seeds
    ref = {n: {'best': float(math.ceil(math.sqrt(n)))} for n in range(1, 61)}
    assert rank_seeds({}, ref, seed_max_n=60, max_n=60) == []
