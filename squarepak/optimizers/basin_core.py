"""V2.15 basin search core: batched energy, perturbation moves, CPU polish.

This module never imports TensorFlow, so worker processes and tests can use
it on any machine. The GPU engine (basin_tf.py) evaluates the same batched
energy through a TensorFlow implementation of the small ops layer below.

Batched energy (one value per copy b of the packing):

    E_b = sum over listed pairs (i, j) of relu(p_ij)^2      p = SAT penetration,
        + sum over squares of relu(wall violation)^2         the smallest overlap
                                                             over the 4 edge axes
Squares are inflated to half-side h0 = (1 + eps) / 2, exactly as in squeeze.py.
"""
from __future__ import annotations

import math

import numpy as np
from scipy.spatial import cKDTree

from squarepak.optimizers.squeeze import _fit_into, solve_at, PAIR_RADIUS

HALF_PI = math.pi / 2


# --------------------------------------------------------------------------- ops layer

class NumpyOps:
    """The few array operations the batched energy needs, in NumPy."""
    cos = staticmethod(np.cos)
    sin = staticmethod(np.sin)
    abs = staticmethod(np.abs)

    @staticmethod
    def gather(x, idx):                 # x (B, n), idx (B, P) -> (B, P)
        return np.take_along_axis(x, idx, axis=1)

    @staticmethod
    def min_of(terms):                  # list of (B, P) -> elementwise min
        return np.minimum.reduce(terms)

    @staticmethod
    def relu(x):
        return np.maximum(x, 0.0)

    @staticmethod
    def sum_last(x):                    # (B, k) -> (B,)
        return np.sum(x, axis=-1)


def batched_energy(ops, Z, pi, pj, pmask, L, h0):
    """Z (B, n, 3) of x, y, angle; pi/pj (B, P) pair indices; pmask (B, P) 1/0; L (B,)."""
    x, y, t = Z[..., 0], Z[..., 1], Z[..., 2]
    xi, yi, ti = ops.gather(x, pi), ops.gather(y, pi), ops.gather(t, pi)
    xj, yj, tj = ops.gather(x, pj), ops.gather(y, pj), ops.gather(t, pj)
    terms = []
    for xa, ya, ta, xb, yb, tb in ((xi, yi, ti, xj, yj, tj), (xj, yj, tj, xi, yi, ti)):
        for off in (0.0, HALF_PI):
            phi = ta + off
            d = (xb - xa) * ops.cos(phi) + (yb - ya) * ops.sin(phi)
            alpha = tb - phi
            r = h0 * (ops.abs(ops.cos(alpha)) + ops.abs(ops.sin(alpha)))
            terms.append(h0 + r - ops.abs(d))
    p = ops.relu(ops.min_of(terms))
    energy = ops.sum_last(p * p * pmask)
    ext = h0 * (ops.abs(ops.cos(t)) + ops.abs(ops.sin(t)))
    Lb = L[:, None]
    for v in (ext - x, x + ext - Lb, ext - y, y + ext - Lb):
        w = ops.relu(v)
        energy = energy + ops.sum_last(w * w)
    return energy


def padded_pairs(Zs: np.ndarray, size: int | None = None, radius: float = PAIR_RADIUS + 0.4):
    """Per-copy candidate pairs from a KD-tree, padded to one width with a 0/1 mask.

    Returns pi, pj (int32), mask (float64) of shape (B, P) and the width P.
    Padding entries are the pair (0, 0) with mask 0.
    """
    lists = []
    for a in Zs:
        p = cKDTree(a[:, :2]).query_pairs(radius, output_type='ndarray')
        lists.append(p.astype(np.int32) if len(p) else np.zeros((0, 2), np.int32))
    need = max(len(p) for p in lists)
    width = size if size is not None and size >= need else int(math.ceil(max(need, 8) * 1.25))
    B = len(Zs)
    pi = np.zeros((B, width), np.int32)
    pj = np.zeros((B, width), np.int32)
    mask = np.zeros((B, width), np.float64)
    for b, p in enumerate(lists):
        k = len(p)
        pi[b, :k], pj[b, :k], mask[b, :k] = p[:, 0], p[:, 1], 1.0
    return pi, pj, mask, width


# --------------------------------------------------------------------------- perturbation moves

MOVES = ('jitter', 'region', 'swap', 'rotate_block', 'reinsert')


def _region(a: np.ndarray, rng, rmin: float, rmax: float) -> np.ndarray:
    c = a[rng.integers(len(a)), :2]
    R = rng.uniform(rmin, rmax)
    return np.nonzero(np.hypot(a[:, 0] - c[0], a[:, 1] - c[1]) <= R)[0]


def _holes(a: np.ndarray, skip: np.ndarray, count: int, rng) -> list[np.ndarray]:
    keep = np.ones(len(a), bool)
    keep[skip] = False
    others = a[keep, :2]
    lo = a[:, :2].min(axis=0)
    hi = a[:, :2].max(axis=0)
    pts = rng.uniform(lo, hi, size=(max(400, 40 * count), 2))
    if len(others):
        dist, _ = cKDTree(others).query(pts)
    else:
        dist = np.ones(len(pts))
    out: list[np.ndarray] = []
    for k in np.argsort(-dist):
        q = pts[k]
        if all(np.hypot(*(q - o)) > 0.9 for o in out):
            out.append(q)
        if len(out) >= count:
            break
    return out


def perturb(a: np.ndarray, rng, moves: tuple[str, ...] = MOVES) -> tuple[np.ndarray, str]:
    """Apply 1-2 random structural moves. Returns a new array and the move names."""
    b = a.copy()
    names = []
    for _ in range(1 + int(rng.random() < 0.35)):
        m = moves[rng.integers(len(moves))]
        names.append(m)
        if m == 'jitter':
            s = rng.choice([0.01, 0.03, 0.08])
            b[:, :2] += rng.normal(0, s, (len(b), 2))
            b[:, 2] += rng.normal(0, s, len(b))
        elif m == 'region':
            idx = _region(b, rng, 1.5, 4.0)
            b[idx, :2] += rng.normal(0, 0.25, (len(idx), 2))
            b[idx, 2] += rng.normal(0, 0.3, len(idx))
        elif m == 'swap':
            i = rng.integers(len(b))
            d = np.hypot(b[:, 0] - b[i, 0], b[:, 1] - b[i, 1])
            near = np.nonzero((d > 0) & (d < 2.2))[0]
            if len(near):
                diff = np.abs(((b[near, 2] - b[i, 2]) + math.pi / 4) % HALF_PI - math.pi / 4)
                pool = near[diff > 0.05] if (diff > 0.05).any() else near
                j = pool[rng.integers(len(pool))]
                b[[i, j], :2] = b[[j, i], :2]
        elif m == 'rotate_block':
            idx = _region(b, rng, 2.0, 5.0)
            if len(idx):
                c = b[idx, :2].mean(axis=0)
                phi = rng.normal(0, 0.12)
                cs, sn = math.cos(phi), math.sin(phi)
                rel = b[idx, :2] - c
                b[idx, 0] = c[0] + cs * rel[:, 0] - sn * rel[:, 1]
                b[idx, 1] = c[1] + sn * rel[:, 0] + cs * rel[:, 1]
                b[idx, 2] += phi
        elif m == 'reinsert':
            k = int(rng.integers(1, 4))
            idx = rng.choice(len(b), size=min(k, len(b)), replace=False)
            for s, q in zip(idx, _holes(b, idx, len(idx), rng)):
                b[s, :2] = q
                b[s, 2] = rng.choice([0.0, math.pi / 4, rng.uniform(-math.pi / 4, math.pi / 4)])
    return b, '+'.join(names)


def make_batch(best: np.ndarray, L_try: float, B: int, rng) -> tuple[np.ndarray, list[str]]:
    """B perturbed copies of the best packing, each scaled into an L_try box."""
    Zs = np.empty((B, len(best), 3))
    names = []
    for k in range(B):
        p, nm = perturb(best, rng)
        Zs[k] = _fit_into(p, L_try)
        names.append(nm)
    return Zs, names


# --------------------------------------------------------------------------- CPU polish (worker processes)

def polish_worker(args):
    """float64 L-BFGS at fixed L, then the inflated-square feasibility proof (squeeze.solve_at)."""
    a, L, eps = args
    try:
        return solve_at(np.asarray(a, dtype=float), L, eps=eps, max_chunks=20)
    except Exception:
        return None


def square_violation(a: np.ndarray, L: float, h0: float = 0.5) -> np.ndarray:
    """Per-square overlap depth (pairs plus walls) for one packing, for display."""
    a = np.asarray(a, dtype=float)
    n = len(a)
    pi, pj, mask, _ = padded_pairs(a[None])
    x, y, t = a[:, 0], a[:, 1], a[:, 2]
    i, j = pi[0], pj[0]
    terms = []
    for ia, ib in ((i, j), (j, i)):
        for off in (0.0, HALF_PI):
            phi = t[ia] + off
            d = (x[ib] - x[ia]) * np.cos(phi) + (y[ib] - y[ia]) * np.sin(phi)
            alpha = t[ib] - phi
            r = h0 * (np.abs(np.cos(alpha)) + np.abs(np.sin(alpha)))
            terms.append(h0 + r - np.abs(d))
    p = np.maximum(np.minimum.reduce(terms), 0.0) * mask[0]
    v = np.zeros(n)
    np.maximum.at(v, i, p)
    np.maximum.at(v, j, p)
    ext = h0 * (np.abs(np.cos(t)) + np.abs(np.sin(t)))
    wall = np.maximum.reduce([ext - x, x + ext - L, ext - y, y + ext - L, np.zeros(n)])
    return np.maximum(v, wall)
