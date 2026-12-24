"""V2.26 search-refill: change the tilted core, then refill the upright squares exactly.

After Chris Deotte's Kaggle notebook "Squares in Squares: FTMC + Exact Staircase MILP Refill"
(kaggle.com/code/cdeotte/squares-in-squares-ftmc-milp-refill-22-311), which works on rectangular
gadgets; here the whole box is the gadget. Written for SquarePak from that description.

Why: in a large packing most squares are upright and can slide; a big change to the whole packing
knocks the upright rows out of line and the relaxation jams before the tilted part can reorganize.
So search-refill separates the two parts:

  1. Core: the tilted squares (turned more than --upright-tol degrees; the rest count as upright).
  2. One change to the core (--kinds):
       none              keep the core (does a better upright fill exist?)
       reangle_small     turn one angle group rigidly by 0.1-2 degrees
       reangle_rational  turn one angle group to a rational slope within 10 degrees: atan(1/2) 26.57,
                         28.07, atan(2/3) 33.69, atan(3/4) 36.87, 40, 45 degrees (or 90 minus these)
       shift             move one angle group by up to 0.3
       insert            open a slot in a tilted row (the squares beyond move one place on) and put
                         one more tilted square in it
       grow              add one tilted square at the end of a tilted row (an upright becomes tilted)
       taper             remove 1-3 tilted squares from one tip of an angle group
       grow_taper        both: grow one end, remove 1-3 from the other tip
  3. Exact upright refill (fill_rect): candidate upright positions are the integer grids anchored on
     each wall, plus staircase positions pushed flush against the tilted squares' exact edges (up to
     4 steps deep) on every candidate row and column. Candidates that hit the core or a wall are
     dropped. Among the rest, squares whose overlapping neighbors all overlap each other are taken
     at once (a simplicial vertex is always in some largest set); the remaining components go to an
     exact maximum-independent-set MILP (HiGHS). A start counts only if core + uprights >= n.
     The refill box is your side plus a random 0 ... --fill-slack (a jammed packing has no room to be
     refilled in a smaller box).
  4. The starts are relaxed together (GPU, loosen-then-squeeze by default) at your side minus --gap,
     and the lowest-energy ones go to the exact fixed-angle LP; a result below your side is checked
     exactly and kept, then polished with angle turns.
"""
from __future__ import annotations

import csv
import math
import time
from pathlib import Path

import numpy as np
from scipy.optimize import Bounds, LinearConstraint, milp
from scipy.sparse import coo_matrix
from scipy.spatial import cKDTree

from squarepak.optimizers.ga import CpuRelaxer
from squarepak.optimizers.insert import (
    Workers,
    _valid,
    gather,
    lp_finish_worker,
    lp_turn_worker,
    parse_bands,
    side_of,
    staged_relax,
)
from squarepak.optimizers.splice import origin
from squarepak.optimizers.squeeze import to_arrays
from squarepak.portfolio.store import load_portfolio, save_best
from squarepak.skiplist import apply_skip
from squarepak.spinner import status as spin_status

Q = math.pi / 2
TOL = 1e-9
SAME = 0.01
RATIONAL = (math.degrees(math.atan(0.5)), 28.07, math.degrees(math.atan(2 / 3)), math.degrees(math.atan(0.75)),
            40.0, 45.0)
KINDS = {'none': 1.0, 'reangle_small': 3.0, 'reangle_rational': 1.0, 'shift': 2.0, 'insert': 2.0, 'grow': 2.0,
         'taper': 2.0, 'grow_taper': 2.0}


def _amod(t):
    """Distance of an angle from upright, modulo 90 degrees (0 ... 45 degrees, in radians).

    Args:
        t (array-like): angles, radians.

    Returns:
        numpy.ndarray: the distances.
    """
    return np.abs(((np.asarray(t) + Q / 2) % Q) - Q / 2)


def corners(a: np.ndarray) -> np.ndarray:
    """Corner points of unit squares.

    Args:
        a (numpy.ndarray): (k, 3) x, y, angle.

    Returns:
        numpy.ndarray: (k, 4, 2) corners.
    """
    a = np.atleast_2d(np.asarray(a, float))
    c, s = np.cos(a[:, 2]) * 0.5, np.sin(a[:, 2]) * 0.5
    dx = np.stack([-c + s, c + s, c - s, -c - s], 1)
    dy = np.stack([-s - c, s - c, s + c, -s + c], 1)
    return np.stack([a[:, None, 0] + dx, a[:, None, 1] + dy], -1)


def half_extent(t):
    """Half-width of the bounding box of unit squares at angle t.

    Args:
        t (array-like): angles, radians.

    Returns:
        numpy.ndarray: 0.5 x (|cos t| + |sin t|).
    """
    return 0.5 * (np.abs(np.cos(t)) + np.abs(np.sin(t)))


def separation(px, py, core: np.ndarray) -> np.ndarray:
    """Separating-axis gap between an upright unit square at (px, py) and each core square.

    Args:
        px (float): upright square center x.
        py (float): upright square center y.
        core (numpy.ndarray): (k, 3) tilted squares.

    Returns:
        numpy.ndarray: (k,) gaps; negative means overlap, 0 means touching.
    """
    dx, dy = core[:, 0] - px, core[:, 1] - py
    a = core[:, 2]
    c, s = np.cos(a), np.sin(a)
    p = np.maximum.reduce([np.abs(dx), np.abs(dy), np.abs(dx * c + dy * s), np.abs(-dx * s + dy * c)])
    r = 0.5 * (1.0 + np.abs(c) + np.abs(s))
    return p - r


def _strip_range(poly: np.ndarray, lo: float, hi: float, axis: int):
    """Range of one coordinate over a convex polygon, restricted to a strip of the other coordinate.

    Args:
        poly (numpy.ndarray): (4, 2) polygon corners.
        lo (float): strip start.
        hi (float): strip end.
        axis (int): 0 if the strip is in x (returns the y range), 1 if in y (returns the x range).

    Returns:
        tuple[float, float] | None: (min, max), or None if the polygon misses the strip.
    """
    o = 1 - axis
    vals = [p[o] for p in poly if lo - 1e-12 <= p[axis] <= hi + 1e-12]
    for k in range(4):
        p, q = poly[k], poly[(k + 1) % 4]
        for cut in (lo, hi):
            if (p[axis] - cut) * (q[axis] - cut) < 0:
                t = (cut - p[axis]) / (q[axis] - p[axis])
                vals.append(p[o] + t * (q[o] - p[o]))
    return (min(vals), max(vals)) if vals else None


def _free_intervals(polys, idx, v, axis, lo, hi):
    """Free stretches of an upright square's center line, between lo and hi, not blocked by the given core squares.

    Args:
        polys (numpy.ndarray): (k, 4, 2) core polygons.
        idx (Iterable[int]): core squares to consider.
        v (float): the center line position (x if axis is 0, else y).
        axis (int): 0 for a vertical line, 1 for a horizontal line.
        lo (float): window start (center coordinate).
        hi (float): window end.

    Returns:
        list[tuple[float, float]]: free (start, end) edge ranges along the line.
    """
    blocks = []
    for j in idx:
        r = _strip_range(polys[j], v - 0.5, v + 0.5, axis)
        if r is not None and r[1] > lo - 0.5 and r[0] < hi + 0.5:
            blocks.append(r)
    blocks.sort()
    out, start = [], lo - 0.5
    for b0, b1 in blocks:
        if b0 > start:
            out.append((start, b0))
        start = max(start, b1)
    if hi + 0.5 > start:
        out.append((start, hi + 0.5))
    return out


def candidates(L: float, core: np.ndarray, steps: int = 4) -> np.ndarray:
    """Upright candidate centers for the refill.

    The integer grids anchored on each wall, plus staircase positions pushed flush against
    the core's exact edges (up to steps deep). Staircase lines come from each core square's
    own extent and are only followed in a window around that square, so the count grows with
    the core, not with L^2 x core. Candidates that hit the core or a wall are dropped.

    Args:
        L (float): box side.
        core (numpy.ndarray): (k, 3) tilted squares.
        steps (int): staircase depth. Defaults to 4.

    Returns:
        numpy.ndarray: (m, 2) candidate centers.
    """
    m = int(math.floor(L - 1 + 1e-9))
    wall = np.unique(np.round(np.concatenate([0.5 + np.arange(m + 1), L - 0.5 - np.arange(m + 1)]), 12))
    wall = wall[(wall >= 0.5 - TOL) & (wall <= L - 0.5 + TOL)]
    pts = [np.array(np.meshgrid(wall, wall)).reshape(2, -1).T]
    if len(core):
        polys = corners(core)
        ext = [(polys[..., 0].min(1), polys[..., 0].max(1)), (polys[..., 1].min(1), polys[..., 1].max(1))]
        tree = cKDTree(core[:, :2])
        for j in range(len(core)):
            near = tree.query_ball_point(core[j, :2], 2.0 + steps)
            for axis in (0, 1):
                lo_e, hi_e = ext[axis]
                o_lo, o_hi = ext[1 - axis]
                lines = [hi_e[j] + 0.5 + k for k in range(steps)] + [lo_e[j] - 0.5 - k for k in range(steps)]
                lines += [w for w in wall if lo_e[j] - 0.5 < w < hi_e[j] + 0.5]          # wall lines crossing j
                win_lo = max(0.5, o_lo[j] - 0.5 - steps)
                win_hi = min(L - 0.5, o_hi[j] + 0.5 + steps)
                for v in lines:
                    if not (0.5 - TOL <= v <= L - 0.5 + TOL):
                        continue
                    idx = [i for i in near if hi_e[i] > v - 0.5 and lo_e[i] < v + 0.5]
                    for a0, a1 in _free_intervals(polys, idx, v, axis, win_lo, win_hi):
                        if a1 - a0 < 1 - TOL:
                            continue
                        w = np.concatenate([a0 + 0.5 + np.arange(steps), a1 - 0.5 - np.arange(steps)])
                        w = w[(w >= a0 + 0.5 - TOL) & (w <= a1 - 0.5 + TOL) & (w >= 0.5 - TOL) & (w <= L - 0.5 + TOL)]
                        if len(w):
                            pts.append(np.column_stack([np.full(len(w), v), w]) if axis == 0 else
                                       np.column_stack([w, np.full(len(w), v)]))
    P = np.unique(np.round(np.clip(np.vstack(pts), 0.5, L - 0.5), 9), axis=0)
    if len(core) and len(P):
        tree = cKDTree(core[:, :2])
        ok = np.ones(len(P), bool)
        for i, near in enumerate(tree.query_ball_point(P, 1.3)):
            if near and np.min(separation(P[i, 0], P[i, 1], core[near])) < -TOL:
                ok[i] = False
        P = P[ok]
    return P


def _greedy(P, rest, E):
    """Fallback set for very large or unsolved leftovers: repeatedly take the candidate with the fewest neighbors.

    Args:
        P (numpy.ndarray): (m, 2) all candidates.
        rest (numpy.ndarray): indices of the undecided candidates.
        E (numpy.ndarray): (q, 2) overlapping pairs among them.

    Returns:
        numpy.ndarray: chosen candidate indices (into P).
    """
    loc = {v: k for k, v in enumerate(rest)}
    nb = [[] for _ in rest]
    for i, j in E:
        nb[loc[i]].append(loc[j])
        nb[loc[j]].append(loc[i])
    alive = np.ones(len(rest), bool)
    deg = np.array([len(x) for x in nb])
    out = []
    for k in np.argsort(deg, kind='stable'):
        if alive[k]:
            out.append(rest[k])
            alive[k] = False
            alive[nb[k]] = False
    return np.array(out, int)


def max_upright_set(P: np.ndarray, need: int | None = None, seconds: float = 10.0, max_vars: int = 2000):
    """Largest set of non-overlapping upright squares among candidate centers (touching allowed).

    Simplicial reduction first (a candidate whose overlapping candidates all overlap each
    other is always in some largest set), then an exact MILP (HiGHS, time-limited) on what
    is left. More than max_vars undecided candidates (V2.26.1), or no MILP solution in time,
    use a greedy set instead, since HiGHS can overrun its time limit on very large leftovers.

    Args:
        P (numpy.ndarray): (m, 2) candidate centers.
        need (int | None): squares needed (for reporting; the largest set is returned). Defaults to None.
        seconds (float): MILP time limit. Defaults to 10.0.
        max_vars (int): largest MILP size. Defaults to 2000.

    Returns:
        numpy.ndarray: (j, 2) chosen centers.
    """
    if not len(P):
        return P
    pairs = cKDTree(P).query_pairs(1.0, p=np.inf, output_type='ndarray')
    if len(pairs):
        d = np.abs(P[pairs[:, 0]] - P[pairs[:, 1]])
        pairs = pairs[(d[:, 0] < 1 - TOL) & (d[:, 1] < 1 - TOL)]          # touching is allowed
    m = len(P)
    if len(pairs):
        ii = np.concatenate([pairs[:, 0], pairs[:, 1]])
        jj = np.concatenate([pairs[:, 1], pairs[:, 0]])
        order = np.argsort(ii, kind='stable')
        ii, jj = ii[order], jj[order]
        start = np.searchsorted(ii, np.arange(m + 1))
    else:
        jj, start = np.zeros(0, int), np.zeros(m + 1, int)
    alive = np.ones(m, bool)
    chosen = []
    queue = list(range(m - 1, -1, -1))
    inq = np.ones(m, bool)
    while queue:
        v = queue.pop()
        inq[v] = False
        if not alive[v]:
            continue
        N = jj[start[v]:start[v + 1]]
        N = N[alive[N]]
        if len(N):
            Qx = np.append(P[N, 0], P[v, 0])
            Qy = np.append(P[N, 1], P[v, 1])
            if np.ptp(Qx) >= 1 - TOL or np.ptp(Qy) >= 1 - TOL:
                continue                               # its neighbors do not all overlap each other
        chosen.append(v)
        alive[v] = False
        alive[N] = False
        for j in N:
            for k in jj[start[j]:start[j + 1]]:
                if alive[k] and not inq[k]:
                    queue.append(int(k))
                    inq[k] = True
    rest = np.nonzero(alive)[0]
    if len(rest):
        pos = -np.ones(m, int)
        pos[rest] = np.arange(len(rest))
        keep = alive[pairs[:, 0]] & alive[pairs[:, 1]] if len(pairs) else np.zeros(0, bool)
        E = pairs[keep] if len(pairs) else np.zeros((0, 2), int)
        if not len(E):
            chosen.extend(rest.tolist())
        elif len(rest) > max_vars:
            chosen.extend(_greedy(P, rest, E).tolist())
        else:
            r = len(E)
            A = coo_matrix((np.ones(2 * r), (np.repeat(np.arange(r), 2), pos[E].ravel())),
                           shape=(r, len(rest))).tocsr()
            res = milp(-np.ones(len(rest)), constraints=LinearConstraint(A, -np.inf, 1),
                       integrality=np.ones(len(rest)), bounds=Bounds(0, 1),
                       options=dict(time_limit=float(seconds), disp=False))
            if res.x is not None:
                chosen.extend(rest[np.nonzero(res.x > 0.5)[0]].tolist())
            else:                                              # no solution in time: a greedy set
                chosen.extend(_greedy(P, rest, E).tolist())
    return P[np.array(sorted(chosen), int)]


# --------------------------------------------------------------------------- core changes

def groups(core: np.ndarray) -> list[np.ndarray]:
    """Core squares grouped by angle (same angle modulo 90 degrees, within 0.01 rad).

    Args:
        core (numpy.ndarray): (k, 3) tilted squares.

    Returns:
        list[numpy.ndarray]: index arrays, largest group first.
    """
    out, left = [], list(range(len(core)))
    while left:
        i = left[0]
        g = [j for j in left if _amod(core[j, 2] - core[i, 2]) < SAME]
        out.append(np.array(g))
        left = [j for j in left if j not in set(g)]
    return sorted(out, key=len, reverse=True)


def _rotate(a, sel, th):
    """Turn the selected squares rigidly about their mean center by th, in place.

    Args:
        a (numpy.ndarray): (k, 3) squares (modified).
        sel (numpy.ndarray): boolean mask.
        th (float): angle, radians.

    Returns:
        None.
    """
    cx, cy = a[sel, 0].mean(), a[sel, 1].mean()
    dx, dy = a[sel, 0] - cx, a[sel, 1] - cy
    c, s = math.cos(th), math.sin(th)
    a[sel, 0] = cx + c * dx - s * dy
    a[sel, 1] = cy + s * dx + c * dy
    a[sel, 2] += th


def _row(a, i0, dr):
    """The row of same-angle squares through square i0 along direction dr.

    Args:
        a (numpy.ndarray): (k, 3) squares.
        i0 (int): a square in the row.
        dr (float): row direction, radians.

    Returns:
        tuple[numpy.ndarray, numpy.ndarray, float, float]: (row mask, position of every
            square along the direction relative to i0, direction x, direction y).
    """
    ux, uy = math.cos(dr), math.sin(dr)
    rx, ry = a[:, 0] - a[i0, 0], a[:, 1] - a[i0, 1]
    along, perp = rx * ux + ry * uy, -rx * uy + ry * ux
    same = _amod(a[:, 2] - a[i0, 2]) < SAME
    return same & (np.abs(perp) < 0.3), along, ux, uy


def change_core(core: np.ndarray, L: float, rng, kind: str):
    """Apply one change to the tilted core (see the module description for the kinds).

    The changed core is moved back inside the box as a whole if it pokes out.

    Args:
        core (numpy.ndarray): (k, 3) tilted squares.
        L (float): box side.
        rng (numpy.random.Generator): random source.
        kind (str): one of KINDS.

    Returns:
        tuple[numpy.ndarray | None, str]: (changed core, description), or (None, reason) if
            the change is impossible (no core, no rational slope near, group too small, core
            wider than the box).

    Raises:
        ValueError: for an unknown kind.
    """
    a = np.array(core, float)
    if kind == 'none':
        return a, 'none'
    if not len(a):
        return None, 'no core'
    G = groups(a)
    g = G[int(rng.integers(len(G)))] if rng.random() < 0.5 else G[0]
    sel = np.zeros(len(a), bool)
    sel[g] = True
    if kind == 'reangle_small':
        th = math.radians(rng.uniform(0.1, 2.0)) * (1 if rng.random() < 0.5 else -1)
        _rotate(a, sel, th)
        note = f'turn {len(g)} squares {math.degrees(th):+.2f} deg'
    elif kind == 'reangle_rational':
        cur = math.degrees(float(np.mean(a[g, 2] % Q)))
        targets = [t for r in RATIONAL for t in (r, 90 - r) if 0.05 < abs(t - cur) < 10]
        if not targets:
            return None, 'no rational slope within 10 degrees'
        t = float(rng.choice(targets))
        _rotate(a, sel, math.radians(t - cur))
        note = f'turn {len(g)} squares {cur:.2f} -> {t:.2f} deg'
    elif kind == 'shift':
        d = rng.uniform(-0.3, 0.3, 2)
        a[sel, :2] += d
        note = f'shift {len(g)} squares by ({d[0]:+.3f}, {d[1]:+.3f})'
    elif kind in ('insert', 'grow', 'grow_taper'):
        i0 = int(rng.choice(g))
        dr = a[i0, 2] + int(rng.integers(0, 4)) * Q
        row, along, ux, uy = _row(a, i0, dr)
        if kind == 'insert':
            cut = float(rng.choice(along[row]))
            beyond = row & (along > cut + 0.5)
            a[beyond, 0] += ux
            a[beyond, 1] += uy
            new = [a[i0, 0] + (cut + 1.0) * ux, a[i0, 1] + (cut + 1.0) * uy, a[i0, 2]]
            note = f'insert into a row of {int(row.sum())}'
        else:
            end = float(np.max(along[row]))
            new = [a[i0, 0] + (end + 1.0) * ux, a[i0, 1] + (end + 1.0) * uy, a[i0, 2]]
            note = f'grow a row of {int(row.sum())}'
        a = np.vstack([a, new])
        if kind == 'grow_taper':
            k = int(rng.integers(1, 4))
            proj = (a[g, 0] - a[i0, 0]) * ux + (a[g, 1] - a[i0, 1]) * uy
            drop = g[np.argsort(proj)[:k]]                        # the opposite tip
            a = np.delete(a, drop, axis=0)
            note += f', drop {k} from the other tip'
    elif kind == 'taper':
        k = min(int(rng.integers(1, 4)), max(len(g) - 1, 0))
        if k == 0:
            return None, 'group too small'
        c = a[g, :2] - a[g, :2].mean(0)
        if len(g) > 1:
            _, _, vt = np.linalg.svd(c, full_matrices=False)
            proj = c @ vt[0]
        else:
            proj = np.zeros(1)
        order = np.argsort(proj if rng.random() < 0.5 else -proj)
        a = np.delete(a, g[order[:k]], axis=0)
        note = f'drop {k} from a tip of {len(g)}'
    else:
        raise ValueError(kind)
    # move the core back inside the box as a whole if needed
    h = half_extent(a[:, 2])
    lo = np.array([np.min(a[:, 0] - h), np.min(a[:, 1] - h)])
    hi = np.array([np.max(a[:, 0] + h), np.max(a[:, 1] + h)])
    if np.any(hi - lo > L + 1e-9):
        return None, 'core wider than the box'
    shift = np.maximum(0.0, -lo) - np.maximum(0.0, hi - L)
    a[:, :2] += shift
    return a, note


def split(a: np.ndarray, upright_tol_deg: float):
    """Split a packing into the tilted core and the upright squares.

    Args:
        a (numpy.ndarray): (n, 3) packing.
        upright_tol_deg (float): squares turned less than this many degrees count as upright.

    Returns:
        tuple[numpy.ndarray, numpy.ndarray]: (core, uprights).
    """
    tilt = np.degrees(_amod(a[:, 2])) > upright_tol_deg
    return a[tilt], a[~tilt]


def refill_worker(args):
    """Worker job: change the core, then refill the upright squares exactly.

    Args:
        args (tuple): (a: (n, 3) your packing at the origin, n: int, L: float refill box side
            (>= your side), kind: str core change, tol_deg: float upright tolerance,
            fill_seconds: float MILP limit, seed: int[, max_milp: int = 2000]).

    Returns:
        tuple[numpy.ndarray | None, dict]: ((n, 3) start of core plus uprights, or None if the
            change failed or the refill fell short; info dict with kind, note, core, need and got).
    """
    a, n, L, kind, tol_deg, fill_seconds, seed, max_milp = (tuple(args) + (2000,))[:8]
    rng = np.random.default_rng(seed)
    a = np.asarray(a, float)                       # your packing in [0, side]; L >= side is the refill box
    core, _ = split(a, tol_deg)
    core, note = change_core(core, L, rng, kind)
    info = dict(kind=kind, note=note, core=0 if core is None else len(core), need=0, got=0)
    if core is None:
        return None, info
    need = n - len(core)
    info['need'] = need
    if need < 0:
        return None, info
    try:
        U = max_upright_set(candidates(L, core), need, fill_seconds, max_milp)
    except Exception as e:                                       # noqa: BLE001
        info['note'] += f'; fill failed: {e}'
        return None, info
    info['got'] = len(U)
    if len(U) < need:
        return None, info
    if len(U) > need:
        U = U[rng.choice(len(U), need, replace=False)]
    out = np.vstack([core, np.column_stack([U, np.zeros(len(U))])]) if need else core
    return out, info


def _side(a):
    """Enclosing side of an array packing.

    Args:
        a (numpy.ndarray): (n, 3) packing.

    Returns:
        float: the side.
    """
    h = half_extent(a[:, 2])
    return max(np.ptp(np.r_[a[:, 0] - h, a[:, 0] + h]), np.ptp(np.r_[a[:, 1] - h, a[:, 1] + h]))


# --------------------------------------------------------------------------- search

def parse_kinds(text: str | None) -> dict:
    """Core-change weights from --kinds.

    Args:
        text (str | None): e.g. "reangle_small:3,taper:2" (a name without weight counts 1);
            None or empty gives the defaults (KINDS).

    Returns:
        dict[str, float]: change name -> weight.

    Raises:
        ValueError: for an unknown change name.
    """
    if not text:
        return dict(KINDS)
    w = {}
    for tok in str(text).split(','):
        k, _, v = tok.partition(':')
        k = k.strip()
        if k not in KINDS:
            raise ValueError(f'unknown change {k!r}; changes: {", ".join(KINDS)}')
        w[k] = float(v) if v else 1.0
    return w


def refill_one(n, cur, base, args, pool, relaxer, rng, log=print):
    """Run search-refill on one puzzle for --minutes.

    Each round makes --batch starts on the CPU workers (change + refill at your side plus a
    random slack), relaxes the complete ones together (GPU, loosen-then-squeeze), and gives
    the --lp-finish lowest energies the exact LP; a result below your side is kept.

    Args:
        n (int): puzzle size.
        cur (float): your side.
        base (numpy.ndarray): (n, 3) your packing at the origin.
        args (argparse.Namespace): kinds, upright_tol, batch, fill_slack, fill_seconds,
            max_milp, gap, loosen, steps, lr_start, lr_end, lp_finish, keep_going, minutes,
            job_limit and log_every.
        pool (Workers): CPU workers.
        relaxer (Relaxer | CpuRelaxer): relaxer for the starts.
        rng (numpy.random.Generator): random source.
        log (Callable[[str], None]): output function. Defaults to print.

    Returns:
        tuple[tuple[Packing, float, str] | None, int, dict]: ((packing, side, how) of the
            best improvement or None, rounds run, counters starts, filled, short (squares
            short -> count) and lp).
    """
    kinds = parse_kinds(getattr(args, 'kinds', None))
    names = [k for k, v in kinds.items() if v > 0]
    pw = np.array([kinds[k] for k in names], float)
    pw /= pw.sum()
    tols = [float(x) for x in str(args.upright_tol).split(',')]
    L_t = cur - args.gap
    cap = cur - 1e-9
    best, best_side, best_lp = None, cur, math.inf
    stats = dict(starts=0, filled=0, short={}, lp=0)
    t_end = time.time() + args.minutes * 60
    rounds = 0
    while time.time() < t_end:
        rounds += 1
        jobs = []
        for _ in range(args.batch):
            kind = names[int(rng.choice(len(names), p=pw))]
            L_fill = cur + 1e-9 + float(rng.uniform(0.0, args.fill_slack))
            jobs.append((kind, pool.submit(refill_worker, (base, n, L_fill, kind, float(rng.choice(tols)),
                                                           args.fill_seconds, int(rng.integers(1 << 31)),
                                                           int(getattr(args, 'max_milp', 2000))))))
        res, _ = gather(pool, [f for _, f in jobs], args.job_limit, log, f'n={n}: round {rounds}: refill')
        seeds = []
        for (kind, _), r in zip(jobs, res):
            stats['starts'] += 1
            if r is None:
                continue
            arr, info = r
            if arr is None:
                if info.get('need'):
                    s = info['need'] - info['got']
                    stats['short'][s] = stats['short'].get(s, 0) + 1
                continue
            stats['filled'] += 1
            seeds.append((arr, f"{kind} ({info['note']}), core {info['core']} + {info['need']} uprights"))
        if seeds:
            Zs = np.stack([s for s, _ in seeds])
            Z, E = staged_relax(relaxer, Zs, L_t, 0.5, args.steps, args.lr_start, args.lr_end, loosen=args.loosen)
            order = [k for k in np.argsort(E) if np.isfinite(E[k])][:args.lp_finish]
            lr, _ = gather(pool, [pool.submit(lp_finish_worker, (Z[k], best_side - 1e-9)) for k in order],
                           args.job_limit, log, f'n={n}: round {rounds}: LP')
            stats['lp'] += len(order)
            for r, k in zip(lr, order):
                if r is None:
                    continue
                arr, side, _ = r
                best_lp = min(best_lp, side)
                if arr is not None:
                    p, s = _valid(arr, f'refill-{n}|{seeds[k][1]}')
                    if p is not None and s < best_side - 1e-12:
                        best, best_side = (p, s, seeds[k][1]), s
                        log(f'  n={n}: round {rounds}: side {s:.9f} ({s - cur:+.2e}) via {seeds[k][1]}')
        if best is not None and not args.keep_going:
            break
        if rounds % args.log_every == 0:
            short = ', '.join(f'{k} short: {v}' for k, v in sorted(stats['short'].items())[:4])
            log(f'  n={n}: round {rounds}: {stats["starts"]} starts, {stats["filled"]} refilled to n squares'
                f'{"; " + short if short else ""}; best LP side {best_lp:.9f} ({best_lp - cur:+.2e} from yours); '
                f'{max(0.0, t_end - time.time()) / 60:.1f} min left')
    _ = cap
    return best, rounds, stats


def run(args) -> None:
    """Run search-refill on the chosen puzzles; dry run unless --apply.

    Args:
        args (argparse.Namespace): portfolio, n, backend, precision, the refill options (see
            refill_one), lp_turn_seconds, workers, seed, output and apply.

    Returns:
        None. Prints progress and each improvement, writes a CSV report and, with --apply, saves.
    """
    port = load_portfolio(args.portfolio)
    targets = [n for n in (int(x) for x in parse_bands(args.n)) if 2 <= n <= 1000 and math.isqrt(n) ** 2 != n]
    targets = apply_skip(targets, args)
    bits = int(getattr(args, 'precision', 64) or 64) if args.backend == 'gpu' else 64
    print(f'search-refill: {len(targets)} puzzle(s); {args.batch} starts per round; changes '
          f'{getattr(args, "kinds", None) or "all"}; upright below {args.upright_tol} degrees; {args.minutes:g} min '
          f'each; backend {args.backend} ({bits}-bit); {args.workers} CPU workers; '
          f'{"apply" if args.apply else "DRY RUN, add --apply to save"}', flush=True)
    rng = np.random.default_rng(args.seed)
    out = Path(args.output)
    out.parent.mkdir(parents=True, exist_ok=True)
    total, improved = 0.0, 0
    log = lambda s: print(s, flush=True)                               # noqa: E731
    with out.open('w', newline='', encoding='utf-8') as fh, Workers(args.workers) as pool:
        if args.backend == 'gpu':
            # Lazy import: basin_tf loads TensorFlow (optional, slow); only GPU runs need it.
            from squarepak.optimizers.basin_tf import relaxer_for, setup_gpu
            if not setup_gpu():
                print('WARNING: TensorFlow sees no GPU; relaxing on the CPU through TensorFlow (slow). '
                      'Use --backend cpu.', flush=True)
            relaxer = relaxer_for(bits)
        else:
            relaxer = CpuRelaxer(pool, args.job_limit, log)
        w = csv.writer(fh)
        w.writerow(['n', 'old_side', 'new_side', 'score_gain', 'how', 'rounds', 'starts', 'refilled', 'seconds'])
        for k_target, n in enumerate(targets, 1):
            spin_status(f'search-refill n={n} (puzzle {k_target}/{len(targets)})')
            if n not in port:
                print(f'n={n}: not in the portfolio; skipped', flush=True)
                continue
            cur = side_of(port, n)
            base = origin(to_arrays(port[n]))
            core, up = split(base, min(float(x) for x in str(args.upright_tol).split(',')))
            print(f'n={n}: current side {cur:.9f}; {len(core)} tilted, {len(up)} upright', flush=True)
            if not len(core):
                print(f'n={n}: no tilted squares; skipped', flush=True)
                continue
            t0 = time.time()
            res, rounds, st = refill_one(n, cur, base, args, pool, relaxer, rng, log)
            if res is None:
                print(f'n={n}: no improvement in {rounds} round(s) ({st["starts"]} starts, {st["filled"]} refilled '
                      f'to n squares)', flush=True)
                continue
            p, side, how = res
            if args.lp_turn_seconds > 0:
                r, _ = gather(pool, [pool.submit(lp_turn_worker, (to_arrays(p), side - 1e-9, args.lp_turn_seconds,
                                                                  int(rng.integers(1 << 30))))],
                              args.lp_turn_seconds + args.job_limit, log, f'n={n}: angle turns')
                if r[0] is not None and r[0][0] is not None:
                    q, s2 = _valid(r[0][0], f'refill-{n}|turns')
                    if q is not None and s2 < side - 1e-12:
                        p, side, how = q, s2, how + ' + angle turns'
            gain = (cur - side) / math.sqrt(n)
            saved = bool(save_best(p, args.portfolio)) if args.apply else False
            port[n] = p
            total += gain
            improved += 1
            print(f'n={n}: {cur:.9f} -> {side:.9f} (+{gain:.3e}) via {how}{"; saved" if saved else ""}', flush=True)
            w.writerow([n, f'{cur:.12f}', f'{side:.12f}', f'{gain:.6e}', how, rounds, st['starts'], st['filled'],
                        f'{time.time() - t0:.0f}'])
            fh.flush()
    print(f'search-refill done: {improved} of {len(targets)} puzzle(s) improved; total gain {total:.6e}; report {out}'
          + ('' if args.apply else ' (dry run: nothing saved)'), flush=True)
