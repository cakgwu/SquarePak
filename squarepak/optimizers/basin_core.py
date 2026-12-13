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

from squarepak.optimizers.squeeze import PAIR_RADIUS, _fit_into, solve_at

HALF_PI = math.pi / 2


# --------------------------------------------------------------------------- ops layer

class NumpyOps:
    """The few array operations batched_energy needs, in NumPy (TFOps is the TensorFlow twin).

    Attributes:
        cos, sin, abs: element-wise NumPy functions.
    """
    cos = staticmethod(np.cos)
    sin = staticmethod(np.sin)
    abs = staticmethod(np.abs)

    @staticmethod
    def gather(x, idx):                 # x (B, n), idx (B, P) -> (B, P)
        """Per-copy gather: element idx[b, k] of row b.

        Args:
            x: array of shape (B, n).
            idx: integer array of shape (B, P).

        Returns:
            array of shape (B, P): x[b, idx[b, k]].
        """
        return np.take_along_axis(x, idx, axis=1)

    @staticmethod
    def min_of(terms):                  # list of (B, P) -> elementwise min
        """Element-wise minimum of a list of equally shaped arrays.

        Args:
            terms (list[numpy.ndarray]): arrays of shape (B, P).

        Returns:
            numpy.ndarray: (B, P) minimum.
        """
        return np.minimum.reduce(terms)

    @staticmethod
    def relu(x):
        """max(x, 0) element-wise.

        Args:
            x (numpy.ndarray): any shape.

        Returns:
            numpy.ndarray: same shape.
        """
        return np.maximum(x, 0.0)

    @staticmethod
    def sum_last(x):                    # (B, k) -> (B,)
        """Sum over the last axis.

        Args:
            x (numpy.ndarray): (B, k).

        Returns:
            numpy.ndarray: (B,).
        """
        return np.sum(x, axis=-1)

    @staticmethod
    def sqrt(x):
        """Square root element-wise.

        Args:
            x (numpy.ndarray): any shape, non-negative.

        Returns:
            numpy.ndarray: same shape.
        """
        return np.sqrt(x)

    @staticmethod
    def where(cond, a, b):
        """Element-wise choice: a where cond is true, else b.

        Args:
            cond (numpy.ndarray): boolean array.
            a (numpy.ndarray): values where cond is true.
            b (numpy.ndarray): values where cond is false.

        Returns:
            numpy.ndarray: the chosen values.
        """
        return np.where(cond, a, b)


def batched_energy(ops, Z, pi, pj, pmask, L, h0):
    """Overlap energy of B packings: squared pair penetrations plus squared wall penetrations.

    For each candidate pair the penetration is the smallest overlap along the four edge
    axes of the two squares (0 if any axis separates them); squares are treated as half
    side h0 (0.5 for exact unit squares, slightly more to demand a margin).

    Args:
        ops (type): NumpyOps or TFOps (array backend).
        Z (array): (B, n, 3) x, y, angle per square.
        pi (array): (B, P) first square of each candidate pair.
        pj (array): (B, P) second square of each candidate pair.
        pmask (array): (B, P) 1 for real pairs, 0 for padding.
        L (array): (B,) box side per copy (box [0, L] x [0, L]).
        h0 (float): half side of the squares.

    Returns:
        array: (B,) energy per copy (0 means no overlaps and inside the box).
    """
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


def soft_energy(ops, Z, pi, pj, pmask, L, hc, r):
    """Overlap energy of B packings of rounded squares (V2.27, search-soft).

    Each shape is a square of half side hc with every point pushed out by r (a square with
    rounded corners of radius r). Its width across the flat sides is 2 (hc + r): with
    hc + r = 0.5 it is 1 wide for every r, a disk of diameter 1 at hc = 0 and the unit square
    at r = 0. Two shapes overlap by 2r minus the signed distance between their inner squares:

        * inner squares overlapping: signed distance = -(their SAT penetration), the smallest
          overlap over the four edge axes, as in batched_energy;
        * inner squares apart: signed distance = the smallest distance from a corner of one
          inner square to the other (filled) inner square, which for two convex polygons that
          do not touch is their exact distance.

    At r = 0 this is batched_energy with h0 = hc. Walls use the shape's reach along x and y,
    hc (|cos t| + |sin t|) + r.

    Args:
        ops (type): NumpyOps or TFOps (array backend).
        Z (array): (B, n, 3) x, y, angle per shape.
        pi (array): (B, P) first shape of each candidate pair.
        pj (array): (B, P) second shape of each candidate pair.
        pmask (array): (B, P) 1 for real pairs, 0 for padding.
        L (array): (B,) box side per copy (box [0, L] x [0, L]).
        hc (float): half side of the inner square (0 for disks).
        r (float): corner radius.

    Returns:
        array: (B,) energy per copy (0 means no overlaps and inside the box).
    """
    x, y, t = Z[..., 0], Z[..., 1], Z[..., 2]
    xi, yi, ti = ops.gather(x, pi), ops.gather(y, pi), ops.gather(t, pi)
    xj, yj, tj = ops.gather(x, pj), ops.gather(y, pj), ops.gather(t, pj)
    shapes = ((xi, yi, ti, xj, yj, tj), (xj, yj, tj, xi, yi, ti))
    terms = []
    for xa, ya, ta, xb, yb, tb in shapes:
        for off in (0.0, HALF_PI):
            phi = ta + off
            d = (xb - xa) * ops.cos(phi) + (yb - ya) * ops.sin(phi)
            alpha = tb - phi
            reach = hc * (ops.abs(ops.cos(alpha)) + ops.abs(ops.sin(alpha)))
            terms.append(hc + reach - ops.abs(d))
    core = ops.min_of(terms)                     # > 0: inner squares overlap by this much
    dist2 = []
    for xa, ya, ta, xb, yb, tb in shapes:         # corners of a against the filled inner square of b
        ca, sa, cb, sb = ops.cos(ta), ops.sin(ta), ops.cos(tb), ops.sin(tb)
        for u0, v0 in ((hc, hc), (hc, -hc), (-hc, hc), (-hc, -hc)):
            dx = xa + u0 * ca - v0 * sa - xb
            dy = ya + u0 * sa + v0 * ca - yb
            u = dx * cb + dy * sb
            v = dy * cb - dx * sb
            eu = ops.relu(ops.abs(u) - hc)
            ev = ops.relu(ops.abs(v) - hc)
            dist2.append(eu * eu + ev * ev)
    apart = ops.sqrt(ops.min_of(dist2) + 1e-24)  # the small term keeps the gradient finite at 0
    signed = ops.where(core > 0, -core, apart)
    p = ops.relu(2.0 * r - signed)
    energy = ops.sum_last(p * p * pmask)
    ext = hc * (ops.abs(ops.cos(t)) + ops.abs(ops.sin(t))) + r
    Lb = L[:, None]
    for v in (ext - x, x + ext - Lb, ext - y, y + ext - Lb):
        w = ops.relu(v)
        energy = energy + ops.sum_last(w * w)
    return energy


def padded_pairs(Zs: np.ndarray, size: int | None = None, radius: float = PAIR_RADIUS + 0.4):
    """Candidate pairs per copy (centers closer than radius), padded to one width with a 0/1 mask.

    Args:
        Zs (numpy.ndarray): (B, n, 3) packings.
        size (int | None): width to use if at least the largest pair count; otherwise
            1.25 x that count (at least 8) is used. Defaults to None.
        radius (float): center distance below which a pair is a candidate. Defaults to
            PAIR_RADIUS + 0.4.

    Returns:
        tuple[numpy.ndarray, numpy.ndarray, numpy.ndarray, int]: pi, pj (int32), mask
            (float64), each (B, P), and the width P. Padding entries are pair (0, 0) with mask 0.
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
    """Squares within a random radius of a random square's center.

    Args:
        a (numpy.ndarray): (n, 3) packing.
        rng (numpy.random.Generator): random source.
        rmin (float): smallest radius.
        rmax (float): largest radius.

    Returns:
        numpy.ndarray: indices of the squares in the disc.
    """
    c = a[rng.integers(len(a)), :2]
    R = rng.uniform(rmin, rmax)
    return np.nonzero(np.hypot(a[:, 0] - c[0], a[:, 1] - c[1]) <= R)[0]


def _holes(a: np.ndarray, skip: np.ndarray, count: int, rng) -> list[np.ndarray]:
    """Points far from all squares except the skipped ones (the largest empty spots).

    Args:
        a (numpy.ndarray): (n, 3) packing.
        skip (numpy.ndarray): indices to ignore (the squares being moved).
        count (int): how many points to return.
        rng (numpy.random.Generator): random source for the sample points.

    Returns:
        list[numpy.ndarray]: up to count points (x, y), at least 0.9 apart, emptiest first.
    """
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
    """Apply 1-2 random structural moves to a copy of a packing.

    Moves: "jitter" (all squares, small noise), "region" (a disc of squares, larger noise),
    "swap" (exchange two nearby squares of different angle), "rotate_block" (turn a disc of
    squares together) and "reinsert" (move a few squares into the emptiest spots).

    Args:
        a (numpy.ndarray): (n, 3) packing.
        rng (numpy.random.Generator): random source.
        moves (tuple[str, ...]): moves to choose from. Defaults to MOVES.

    Returns:
        tuple[numpy.ndarray, str]: (the new array, the move names joined by "+").
    """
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
    """B perturbed copies of the best packing, each scaled to fit a box of side L_try.

    Args:
        best (numpy.ndarray): (n, 3) packing.
        L_try (float): target box side.
        B (int): number of copies.
        rng (numpy.random.Generator): random source.

    Returns:
        tuple[numpy.ndarray, list[str]]: ((B, n, 3) copies, the move names per copy).
    """
    Zs = np.empty((B, len(best), 3))
    names = []
    for k in range(B):
        p, nm = perturb(best, rng)
        Zs[k] = _fit_into(p, L_try)
        names.append(nm)
    return Zs, names


# --------------------------------------------------------------------------- CPU polish (worker processes)

def polish_worker(args):
    """Worker job: float64 L-BFGS at fixed L, then the inflated-square feasibility proof (squeeze.solve_at).

    Args:
        args (tuple): (a: array (n, 3), L: float box side, eps: float inflation).

    Returns:
        The solve_at result, or None if it raised.
    """
    a, L, eps = args
    try:
        return solve_at(np.asarray(a, dtype=float), L, eps=eps, max_chunks=20)
    except Exception:
        return None


def square_violation(a: np.ndarray, L: float, h0: float = 0.5) -> np.ndarray:
    """Per-square overlap depth (deepest pair or wall penetration) of one packing.

    Used to color overlapping squares and to aim moves at them.

    Args:
        a (numpy.ndarray): (n, 3) packing.
        L (float): box side (box [0, L] x [0, L]).
        h0 (float): half side of the squares. Defaults to 0.5.

    Returns:
        numpy.ndarray: (n,) depth per square (0 for a square with no overlap).
    """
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
