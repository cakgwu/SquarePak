"""V2.25 search-ga: island genetic algorithm with GPU relaxation and an exact LP finish.

The design is Jeroen Cottaar's 1st-place solution of Kaggle Santa 2025 ("genetic algorithm and GPU
relaxation", github.com/jcottaar/packing) as carried over to unit squares by grennwolf's public
notebook "Squares in Squares - island GA" (diagonal-mirror islands, square-specific moves with
measured weights, overlap targeting, float64 legalization and an exact LP polish). This module is
written for SquarePak from those descriptions; it reuses SquarePak's own relaxer (Adam on the SAT
penetration energy, GPU or CPU), the exact fixed-angle LP and polish-angles' angle turns.

For one puzzle n at a time:

  * Islands (--islands, default 8) sit on a ring. Each holds --pop packings and works at its own box
    side L_i, starting --start-below (2e-4) below your current side; it tolerates small overlaps.
  * Starts: your packing (lightly nudged), n+1..n+4 packings with squares removed (from the portfolio
    and --donors), and diagonal-mirror starts (half the squares, plus their mirror images across the
    diagonal; --mirror islands keep every child exactly symmetric before it is relaxed).
  * Each generation every island makes --children children; a child is a copy of a random member with
    ONE move (weighted, --move-weights) or, with --crossover share, a crossover with a mate from the
    same island or from an island up to two steps away on the ring. 80 % (--targeting) of the squares
    a move picks are at or next to an overlap of the island's best packing.
  * All children of all islands are relaxed together (one batch, each at its island's side).
  * Selection: the --elite lowest energies, then by energy every packing that differs enough from
    those kept (8 x 8 grid of square counts and tilt; --diversity), until --pop are kept.
  * When an island's best is overlap-free its side shrinks by --shrink. V2.26.2: "overlap-free" is
    calibrated per puzzle as --floor-factor x the energy your own packing relaxes to at your side
    (printed in the log), because on large puzzles the relax never reaches a fixed 1e-10 x n.
  * Every --legal-every generations each island's best goes through the exact fixed-angle LP; a
    result below your current side is checked exactly and kept. The island's side follows the LP.
  * Restarts: an island that has not halved its energy in --stall generations, or whose side is more
    than 1e-3 above the best island's after 100 generations, gets a new start (the island with the
    smallest side is protected). A stuck mirror island is, half of the time, copied with small nudges
    into the weakest free island ("released") and goes on without the symmetry.

Measured by the notebook's author (score units, many GPU hours): row slide, band re-angle and small
jiggles made the most new island bests; crossover far fewer. Expect small, steady gains per night.
"""
from __future__ import annotations

import csv
import math
import time
from pathlib import Path

import numpy as np
from scipy.spatial import cKDTree

from squarepak.optimizers.basin_core import square_violation
from squarepak.optimizers.inherit import make_start
from squarepak.optimizers.insert import (
    Workers,
    _valid,
    cpu_relax_worker,
    gather,
    lp_finish_worker,
    lp_turn_worker,
    parse_bands,
    side_of,
)
from squarepak.optimizers.splice import load_donors, origin
from squarepak.optimizers.squeeze import _fit_into, to_arrays
from squarepak.portfolio.store import load_portfolio, save_best
from squarepak.skiplist import apply_skip
from squarepak.spinner import status as spin_status
from squarepak.visualization.live import LiveView

Q = math.pi / 2
H0 = 0.5
SAME = 0.01                       # radians: squares at the same angle (mod 90 degrees)
TILT = 0.01

# new island bests per 10,000 children, as measured in grennwolf's notebook (block rotate, arm extend
# and join 4 were added later there and carry the weights that notebook uses for them)
MOVE_WEIGHTS = {'row_slide': 4.56, 'band_reangle': 3.98, 'jiggle_small': 3.07, 'twist': 2.33,
                'jiggle_big': 2.08, 'arm_extend': 2.0, 'block_rotate': 1.0, 'cluster_big': 0.87,
                'region_mirror': 0.84, 'cluster_small': 0.78, 'rotate45': 0.65, 'join4': 0.5,
                'region_swap': 0.20}


def parse_weights(text: str | None) -> dict:
    """Move weights: the defaults (MOVE_WEIGHTS) with changes from --move-weights.

    Args:
        text (str | None): e.g. "row_slide:6,region_swap:0"; None keeps the defaults.

    Returns:
        dict[str, float]: move name -> weight.

    Raises:
        ValueError: for an unknown move name.
    """
    w = dict(MOVE_WEIGHTS)
    for tok in str(text or '').split(','):
        if ':' in tok:
            k, v = tok.split(':')
            k = k.strip()
            if k not in w:
                raise ValueError(f'unknown move {k!r}; moves: {", ".join(sorted(w))}')
            w[k] = float(v)
    return w


def _amod(t):
    """Distance of an angle from upright, modulo 90 degrees (0 ... 45 degrees, in radians).

    Args:
        t (array-like): angles, radians.

    Returns:
        numpy.ndarray: the distances.
    """
    return np.abs(((np.asarray(t) + Q / 2) % Q) - Q / 2)


def _same(t, t0):
    """Whether angles t equal t0 modulo 90 degrees (within SAME = 0.01 rad).

    Args:
        t (array-like): angles.
        t0 (float): reference angle.

    Returns:
        numpy.ndarray: boolean mask.
    """
    return _amod(np.asarray(t) - t0) < SAME


def _rotate(a, sel, cx, cy, th):
    """Turn the selected squares rigidly about (cx, cy) by th, in place (positions and angles).

    Args:
        a (numpy.ndarray): (n, 3) packing (modified).
        sel (numpy.ndarray): boolean mask or indices of the squares to turn.
        cx (float): center x.
        cy (float): center y.
        th (float): angle, radians.

    Returns:
        None.
    """
    dx, dy = a[sel, 0] - cx, a[sel, 1] - cy
    c, s = np.cos(th), np.sin(th)
    a[sel, 0] = cx + c * dx - s * dy
    a[sel, 1] = cy + s * dx + c * dy
    a[sel, 2] = a[sel, 2] + th


# --------------------------------------------------------------------------- moves (one per child)

def mutate(a: np.ndarray, L: float, rng, kind: str, pick) -> np.ndarray:
    """Apply one move to a copy of a packing.

    Moves: jiggle_small / jiggle_big (one square), cluster_small / cluster_big (2-8
    neighbors), twist (a swirl fading with distance), row_slide (a row of same-angle
    squares slides along itself), band_reangle (every square of one tilt turns by up to 1.2
    degrees), region_mirror, region_swap, rotate45 (1-9 squares turn by 45 degrees), join4
    (4 neighbors snap into a 2 x 2 block), block_rotate (a same-angle patch of 4-40 squares
    turns rigidly), arm_extend (an upright square turns and joins the end of a tilted row).

    Args:
        a (numpy.ndarray): (n, 3) parent.
        L (float): the island's box side.
        rng (numpy.random.Generator): random source.
        kind (str): move name (a key of MOVE_WEIGHTS).
        pick (Callable[[], int]): returns a square index (overlap-targeted or random).

    Returns:
        numpy.ndarray: the changed copy (it may overlap; the relax fixes that).

    Raises:
        ValueError: for an unknown move.
    """
    a = np.array(a, float)
    n = len(a)

    def center():
        """A point near a picked square (within 0.5 in x and y).

        Returns:
            numpy.ndarray: (2,) point.
        """
        return a[pick(), :2] + rng.uniform(-0.5, 0.5, 2)

    if kind in ('jiggle_small', 'jiggle_big'):
        xy, th = (0.05, math.pi / 6) if kind == 'jiggle_small' else (0.1, math.pi)
        i = pick()
        a[i] += [rng.uniform(-xy, xy), rng.uniform(-xy, xy), rng.uniform(-th, th)]
    elif kind in ('cluster_small', 'cluster_big'):
        xy, th = (0.05, math.pi / 6) if kind == 'cluster_small' else (0.1, math.pi)
        c = center()
        o = np.argsort(np.hypot(a[:, 0] - c[0], a[:, 1] - c[1]))[:int(rng.integers(2, 9))]
        a[o, 0] += rng.uniform(-xy, xy, len(o))
        a[o, 1] += rng.uniform(-xy, xy, len(o))
        a[o, 2] += rng.uniform(-th, th, len(o))
    elif kind == 'twist':
        c = center()
        R, A = rng.uniform(0.5, 2.0), rng.uniform(-math.pi, math.pi)
        dx, dy = a[:, 0] - c[0], a[:, 1] - c[1]
        t = A * np.clip(1.0 - np.hypot(dx, dy) / R, 0.0, 1.0)
        a[:, 0] = c[0] + np.cos(t) * dx - np.sin(t) * dy
        a[:, 1] = c[1] + np.sin(t) * dx + np.cos(t) * dy
        a[:, 2] += t
    elif kind == 'row_slide':                     # a row of same-angle squares slides along itself
        i0 = pick()
        a0 = a[i0, 2] + int(rng.integers(0, 2)) * Q
        ux, uy = math.cos(a0), math.sin(a0)
        perp = -(a[:, 0] - a[i0, 0]) * uy + (a[:, 1] - a[i0, 1]) * ux
        sel = _same(a[:, 2], a[i0, 2]) & (np.abs(perp) < 0.3)
        d = rng.uniform(-0.3, 0.3)
        a[sel, 0] += d * ux
        a[sel, 1] += d * uy
    elif kind == 'band_reangle':                  # every square of one tilt turns by up to 1.2 degrees
        tl = np.nonzero(_amod(a[:, 2]) > TILT)[0]
        if len(tl):
            i0 = tl[rng.integers(len(tl))]
            sel = _same(a[:, 2], a[i0, 2]) & (_amod(a[:, 2]) > TILT)
            _rotate(a, sel, a[sel, 0].mean(), a[sel, 1].mean(), rng.uniform(-0.021, 0.021))
    elif kind == 'region_mirror':
        cx, cy = rng.uniform(0, L, 2)
        hw, hh = rng.uniform(1.5, max(2.0, L / 4), 2)
        sel = (np.abs(a[:, 0] - cx) < hw) & (np.abs(a[:, 1] - cy) < hh)
        if rng.random() < 0.5:
            a[sel, 0] = 2 * cx - a[sel, 0]
        else:
            a[sel, 1] = 2 * cy - a[sel, 1]
        a[sel, 2] = -a[sel, 2]
    elif kind == 'region_swap':
        w, h = rng.uniform(2.0, max(2.5, L / 3), 2)
        ax, bx = rng.uniform(0, 1, 2) * max(L - w, 0)
        ay, by = rng.uniform(0, 1, 2) * max(L - h, 0)
        inA = (a[:, 0] >= ax) & (a[:, 0] < ax + w) & (a[:, 1] >= ay) & (a[:, 1] < ay + h)
        inB = (a[:, 0] >= bx) & (a[:, 0] < bx + w) & (a[:, 1] >= by) & (a[:, 1] < by + h)
        ao, bo = inA & ~inB, inB & ~inA
        a[ao, 0] += bx - ax
        a[ao, 1] += by - ay
        a[bo, 0] += ax - bx
        a[bo, 1] += ay - by
    elif kind == 'rotate45':
        c = center()
        o = np.argsort(np.hypot(a[:, 0] - c[0], a[:, 1] - c[1]))[:int(rng.integers(1, 10))]
        sel = np.zeros(n, bool)
        sel[o] = True
        _rotate(a, sel, a[sel, 0].mean(), a[sel, 1].mean(), math.pi / 4 * (1 if rng.random() < 0.5 else -1))
    elif kind == 'join4':                         # four neighbors snap into one 2 x 2 block
        i0 = pick()
        o = np.argsort(np.hypot(a[:, 0] - a[i0, 0], a[:, 1] - a[i0, 1]))[:4]
        th = a[i0, 2]
        cen = a[o, :2].mean(0)
        rel = a[o, :2] - cen
        ang = (np.arctan2(rel[:, 1], rel[:, 0]) - th + math.pi) % (2 * math.pi) - math.pi
        c, s = math.cos(th), math.sin(th)
        for j, (ox, oy) in zip(o[np.argsort(ang)], ((-0.5, -0.5), (0.5, -0.5), (0.5, 0.5), (-0.5, 0.5))):
            a[j] = [cen[0] + c * ox - s * oy, cen[1] + s * ox + c * oy, th]
    elif kind == 'block_rotate':                  # a same-angle patch of 4-40 squares turns rigidly
        i0 = pick()
        d = np.hypot(a[:, 0] - a[i0, 0], a[:, 1] - a[i0, 1]) + 1e6 * ~_same(a[:, 2], a[i0, 2])
        o = np.argsort(d)[:int(rng.integers(4, 41))]
        o = o[d[o] < 1e5]
        sel = np.zeros(n, bool)
        sel[o] = True
        mag = rng.uniform(5, 20) if rng.random() < 0.3 else rng.uniform(0.5, 3)
        _rotate(a, sel, a[sel, 0].mean(), a[sel, 1].mean(), math.radians(mag) * (1 if rng.random() < 0.5 else -1))
    elif kind == 'arm_extend':                    # an upright square turns and joins the end of a tilted row
        tilt = _amod(a[:, 2]) > TILT
        tl = np.nonzero(tilt)[0]
        if len(tl) and (~tilt).any():
            i0 = tl[rng.integers(len(tl))]
            dr = a[i0, 2] + int(rng.integers(0, 4)) * Q
            ux, uy = math.cos(dr), math.sin(dr)
            rx, ry = a[:, 0] - a[i0, 0], a[:, 1] - a[i0, 1]
            along, perp = rx * ux + ry * uy, -rx * uy + ry * ux
            row = _same(a[:, 2], a[i0, 2]) & (np.abs(perp) < 0.3)
            end = float(np.max(np.where(row, along, -1e9)))
            tx, ty = a[i0, 0] + (end + 1.0) * ux, a[i0, 1] + (end + 1.0) * uy
            d2 = (a[:, 0] - tx) ** 2 + (a[:, 1] - ty) ** 2 + 1e6 * tilt
            j = int(np.argmin(d2))
            if d2[j] < 2.25:
                a[j] = [tx, ty, a[i0, 2]]
    else:
        raise ValueError(kind)
    return a


def crossover(a: np.ndarray, mate: np.ndarray, L: float, rng, ratio: float) -> np.ndarray:
    """Replace the k squares of the child nearest a random point with the k squares of the mate nearest another random point.

    The mate's squares are turned by a multiple of 90 degrees, possibly mirrored, and moved
    so the two groups share a center. k is random, 2 ... ratio x n.

    Args:
        a (numpy.ndarray): (n, 3) child (copy of a parent).
        mate (numpy.ndarray): (n, 3) mate.
        L (float): box side.
        rng (numpy.random.Generator): random source.
        ratio (float): largest share of squares replaced.

    Returns:
        numpy.ndarray: the new child.
    """
    a = np.array(a, float)
    n = len(a)
    k = int(rng.integers(2, max(2, int(ratio * n)) + 1))
    s = L * math.sqrt(k / n)
    cc = rng.random(2) * max(L - s, 0) + s / 2
    mc = rng.random(2) * max(L - s, 0) + s / 2
    oc = np.argsort(np.abs(a[:, :2] - cc).max(1))[:k]
    om = np.argsort(np.abs(mate[:, :2] - mc).max(1))[:k]
    Pm = np.array(mate[om], float)
    cen_c, cen_m = a[oc, :2].mean(0), Pm[:, :2].mean(0)
    dx, dy, th = Pm[:, 0] - cen_m[0], Pm[:, 1] - cen_m[1], Pm[:, 2]
    if rng.random() < 0.5:
        dy, th = -dy, -th
    r = int(rng.integers(0, 4)) * Q
    a[oc, 0] = cen_c[0] + math.cos(r) * dx - math.sin(r) * dy
    a[oc, 1] = cen_c[1] + math.sin(r) * dx + math.cos(r) * dy
    a[oc, 2] = th + r
    return a


# --------------------------------------------------------------------------- mirror symmetry

def mirror_of(a: np.ndarray) -> np.ndarray:
    """Reflection across the box diagonal y = x: (x, y, angle) -> (y, x, -angle).

    Args:
        a (numpy.ndarray): (..., 3) squares.

    Returns:
        numpy.ndarray: the reflected squares.
    """
    a = np.asarray(a, float)
    return np.stack([a[..., 1], a[..., 0], -a[..., 2]], -1)


def mirror_start(base: np.ndarray, L: float):
    """A diagonal-mirror start: the n//2 squares furthest below the diagonal plus their mirror images (and one square on the diagonal if n is odd).

    Args:
        base (numpy.ndarray): (n, 3) packing to take the half from.
        L (float): box side.

    Returns:
        tuple[numpy.ndarray, numpy.ndarray]: ((n, 3) symmetric start, partner index per
            square: partner[i] is the mirror image of i; a diagonal square is its own partner).
    """
    b = np.asarray(base, float)
    n = len(b)
    d = b[:, 0] - b[:, 1]
    order = np.argsort(-d)
    m = n // 2
    keep = b[order[:m]].copy()
    keep[:, 0] = np.maximum(keep[:, 0], keep[:, 1] + 0.5)      # strictly below the diagonal
    parts = [keep, mirror_of(keep)]
    partner = list(range(m, 2 * m)) + list(range(m))
    if n % 2:
        c = b[order[m]]
        u = 0.5 * (c[0] + c[1])
        ang = 0.0 if _amod(c[2]) < math.pi / 8 else math.pi / 4
        parts.append(np.array([[u, u, ang]]))
        partner.append(2 * m)
    a = np.vstack(parts)
    a[:, :2] = np.clip(a[:, :2], 0.5, L - 0.5)
    return a, np.array(partner)


def symmetrize(a: np.ndarray, partner: np.ndarray, changed: np.ndarray) -> np.ndarray:
    """Copy each changed square's mirror image onto its partner (squares on the diagonal are put back on it).

    Args:
        a (numpy.ndarray): (n, 3) packing.
        partner (numpy.ndarray): (n,) partner indices from mirror_start.
        changed (numpy.ndarray): (n,) boolean mask of squares a move changed.

    Returns:
        numpy.ndarray: the symmetric copy.
    """
    a = np.array(a, float)
    for i in np.nonzero(changed)[0]:
        j = partner[i]
        if j == i:
            u = 0.5 * (a[i, 0] + a[i, 1])
            a[i] = [u, u, 0.0 if _amod(a[i, 2]) < math.pi / 8 else math.pi / 4]
        elif not changed[j] or i < j:
            a[j] = mirror_of(a[i])
    return a


# --------------------------------------------------------------------------- selection

def features(a: np.ndarray, L: float, cells: int = 8) -> np.ndarray:
    """Diversity features: square count per cell of a grid (relative to the mean) and mean tilt per cell (in units of 45 degrees).

    Args:
        a (numpy.ndarray): (n, 3) packing.
        L (float): box side.
        cells (int): grid size per axis. Defaults to 8.

    Returns:
        numpy.ndarray: (2 x cells^2,) feature vector.
    """
    n = len(a)
    ix = np.clip((a[:, 0] / L * cells).astype(int), 0, cells - 1)
    iy = np.clip((a[:, 1] / L * cells).astype(int), 0, cells - 1)
    cell = ix * cells + iy
    cnt = np.bincount(cell, minlength=cells * cells).astype(float)
    tilt = np.bincount(cell, weights=_amod(a[:, 2]) / (math.pi / 4), minlength=cells * cells)
    tilt = np.where(cnt > 0, tilt / np.maximum(cnt, 1), 0.0)
    return np.concatenate([cnt / max(n / cells ** 2, 1e-9), tilt])


def select(P: np.ndarray, E: np.ndarray, L: float, pop: int, elite: int, diversity: float):
    """Survivors of an island.

    The elite lowest energies, then (by energy) each packing at least `diversity` away
    (mean absolute feature difference) from all kept, then the lowest energies left.

    Args:
        P (numpy.ndarray): (m, n, 3) parents and children.
        E (numpy.ndarray): (m,) energies (non-finite ones are dropped).
        L (float): box side.
        pop (int): survivors wanted.
        elite (int): lowest energies always kept.
        diversity (float): minimum feature distance.

    Returns:
        list[int]: indices of the survivors.
    """
    order = [k for k in np.argsort(E) if np.isfinite(E[k])]
    kept = order[:elite]
    F = {k: features(P[k], L) for k in order}
    for k in order[elite:]:
        if len(kept) >= pop:
            break
        if all(np.mean(np.abs(F[k] - F[j])) >= diversity for j in kept):
            kept.append(k)
    for k in order:
        if len(kept) >= pop:
            break
        if k not in kept:
            kept.append(k)
    return kept


def overlap_weights(a: np.ndarray, L: float) -> np.ndarray:
    """Weight of each square for overlap targeting: its deepest overlap, spread to the squares within 1.5 of it.

    So the squares that block an overlapping one are picked too.

    Args:
        a (numpy.ndarray): (n, 3) packing (the island's best).
        L (float): box side.

    Returns:
        numpy.ndarray: (n,) weights (all 0 if nothing overlaps).
    """
    v = square_violation(a, L, H0)
    if not np.any(v > 0):
        return np.zeros(len(a))
    t = cKDTree(a[:, :2])
    w = v.copy()
    for i in np.nonzero(v > 0)[0]:
        for j in t.query_ball_point(a[i, :2], 1.5):
            w[j] = max(w[j], 0.5 * v[i])
    return w


# --------------------------------------------------------------------------- relaxers

class CpuRelaxer:
    """The relaxer interface on the CPU workers: one cpu_relax_worker job per copy, each at its own side.

    Attributes:
        pool (Workers): CPU workers.
        limit (float | None): seconds per job.
        log (Callable[[str], None]): output function for restarts.
    """

    def __init__(self, pool: Workers, limit: float | None, log):
        """Create the relaxer.

        Args:
            pool (Workers): CPU workers.
            limit (float | None): seconds per job.
            log (Callable[[str], None]): output function.
        """
        self.pool, self.limit, self.log = pool, limit, log

    def relax(self, Zs, L, h0, steps=300, lr0=0.005, lr_min=1e-7, **_):
        """Relax every copy on the CPU (same interface as Relaxer.relax).

        Args:
            Zs (numpy.ndarray): (B, n, 3) copies.
            L (float | numpy.ndarray): box side, one or one per copy.
            h0 (float): half side of the squares.
            steps (int): Adam steps. Defaults to 300.
            lr0 (float): starting learning rate. Defaults to 0.005.
            lr_min (float): final learning rate. Defaults to 1e-7.
            **_: ignored (callback, every).

        Returns:
            tuple[numpy.ndarray, numpy.ndarray]: (relaxed copies, energies; a copy whose job
                failed is returned unchanged with energy inf).
        """
        Ls = np.broadcast_to(np.asarray(L, float), (len(Zs),))
        res, _ = gather(self.pool, [self.pool.submit(cpu_relax_worker, (z, float(l), h0, steps, lr0, lr_min))
                                    for z, l in zip(Zs, Ls)], self.limit, self.log, 'GA CPU relax')
        Z = np.stack([r[0] if r is not None else z for r, z in zip(res, Zs)])
        E = np.array([r[1] if r is not None else math.inf for r in res])
        return Z, E


# --------------------------------------------------------------------------- islands

class Island:
    """One island of the GA: a population working at its own box side.

    Attributes:
        idx (int): position on the ring.
        mirror (bool): children are kept mirror-symmetric across the diagonal.
        L (float): current box side.
        P (numpy.ndarray): (pop, n, 3) population.
        E (numpy.ndarray): (pop,) energies at L.
        partner (numpy.ndarray | None): mirror partners (mirror islands only).
        label (str): how the island was started.
        age (int): generations since the last start.
        ref_E (float): energy at the last halving (for the stall rule).
        since (int): generations since the best energy last halved.
        weights (numpy.ndarray | None): overlap-targeting weights.
        rerelax (bool): re-relax the members next generation (after the side changed).
        lp_side (float): last exact LP side of the island's best.
    """
    def __init__(self, idx: int, mirror: bool):
        """Create an empty island.

        Args:
            idx (int): position on the ring.
            mirror (bool): keep children mirror-symmetric.
        """
        self.idx, self.mirror = idx, mirror
        self.L = math.inf
        self.P = None                 # (pop, n, 3)
        self.E = None                 # (pop,)
        self.partner = None
        self.label = ''
        self.age = 0
        self.ref_E = math.inf         # stall: generations since the best energy last halved
        self.since = 0
        self.weights = None
        self.rerelax = True
        self.lp_side = math.inf

    @property
    def best(self):
        """The member with the lowest energy.

        Returns:
            numpy.ndarray: (n, 3) packing.
        """
        return self.P[int(np.argmin(self.E))]

    @property
    def best_E(self):
        """The lowest energy in the population.

        Returns:
            float: the energy.
        """
        return float(np.min(self.E))


def _nudge(a, rng, pos=(0.002, 0.01), deg=(0.2, 1.0)):
    """Copy of a packing with every square moved and turned a little in a random direction.

    Args:
        a (numpy.ndarray): (n, 3) packing.
        rng (numpy.random.Generator): random source.
        pos (tuple[float, float]): (min, max) move size. Defaults to (0.002, 0.01).
        deg (tuple[float, float]): (min, max) turn in degrees. Defaults to (0.2, 1.0).

    Returns:
        numpy.ndarray: the nudged copy.
    """
    a = np.array(a, float)
    n = len(a)
    a[:, :2] += rng.uniform(*pos, (n, 2)) * rng.choice([-1, 1], (n, 2))
    a[:, 2] += np.radians(rng.uniform(*deg, n)) * rng.choice([-1, 1], n)
    return a


def new_start(isl: Island, base: np.ndarray, parents, L: float, pop: int, rng):
    """Fill an island with a fresh population and reset its counters.

    A mirror start for mirror islands; otherwise (50/50) an n+k parent with k squares
    removed, or your packing nudged. The start is fitted into the L box and copied pop
    times with small nudges.

    Args:
        isl (Island): the island (modified).
        base (numpy.ndarray): (n, 3) your (or the best) packing.
        parents (list[tuple[str, int, numpy.ndarray]]): (name, k, (n + k, 3) array) per parent.
        L (float): box side to start at.
        pop (int): population size.
        rng (numpy.random.Generator): random source.

    Returns:
        None.
    """
    n = len(base)
    isl.partner = None
    if isl.mirror:
        a, isl.partner = mirror_start(base, L)
        isl.label = 'mirror'
    elif parents and rng.random() < 0.5:
        name, k, par = parents[int(rng.integers(len(parents)))]
        a, tag = make_start(par, k, 2, L, rng)
        if len(a) != n:
            a, tag = _nudge(base, rng, (1e-4, 2e-3), (0.01, 0.2)), 'best (nudged)'
        else:
            tag = f'{name}{tag}'
        isl.label = tag
    else:
        a = _nudge(base, rng, (1e-4, 2e-3), (0.01, 0.2))
        isl.label = 'best (nudged)'
    a = origin(np.asarray(a, float))
    if max(np.ptp(a[:, 0]), np.ptp(a[:, 1])) + 1.0 > L:
        a = _fit_into(a, L)
    copies = [a] + [(_nudge(a, rng, (1e-4, 1e-3), (0.01, 0.1)) if isl.partner is None else
                     symmetrize(_nudge(a, rng, (1e-4, 1e-3), (0.01, 0.1)), isl.partner, np.ones(n, bool)))
                    for _ in range(pop - 1)]
    isl.P = np.stack(copies)
    isl.E = np.full(pop, math.inf)
    isl.L = L
    isl.age, isl.since, isl.ref_E = 0, 0, math.inf
    isl.weights, isl.rerelax, isl.lp_side = None, True, math.inf


def ga_one(n: int, cur: float, base: np.ndarray, parents, args, pool: Workers, relaxer, rng, log=print, viewer=None):
    """Run the island GA on one puzzle for --minutes.

    Args:
        n (int): puzzle size.
        cur (float): your side.
        base (numpy.ndarray): (n, 3) your packing at the origin.
        parents (list[tuple[str, int, numpy.ndarray]]): n+1 ... n+4 parents.
        args (argparse.Namespace): islands, mirror, pop, children, elite, diversity,
            crossover, cross_ratio, targeting, move_weights, soft, floor_factor,
            start_below, shrink, stall, legal_every, steps, lr_start, lr_end, minutes,
            job_limit, frames_every and log_every.
        pool (Workers): CPU workers (LP finishes).
        relaxer (Relaxer | CpuRelaxer): relaxer for the children.
        rng (numpy.random.Generator): random source.
        log (Callable[[str], None]): output function. Defaults to print.
        viewer (LiveView | None): frame writer, or None. Defaults to None.

    Returns:
        tuple[tuple[Packing, float, str] | None, int, dict]: ((packing, side, how) of the
            best find or None, generations run, counters children, lp, restarts, released,
            finds and moves (new island bests per move)).
    """
    weights = parse_weights(getattr(args, 'move_weights', None))
    kinds = [k for k, w in weights.items() if w > 0]
    pw = np.array([weights[k] for k in kinds], float)
    pw /= pw.sum()
    pop, C = args.pop, args.children
    I = max(1, args.islands)
    soft = args.soft * n
    below = float(getattr(args, 'start_below', 2e-4) or 0.0)
    factor = float(getattr(args, 'floor_factor', 1.0) or 0.0)
    if factor > 0:
        # V2.26.2: calibrate "overlap-free" to what the relaxer reaches on your own packing at your own
        # side (nudged like an island start). On large tight packings Adam stops around 1e-7 ... 1e-5,
        # far above a fixed 1e-10 x n, so with the fixed value no island ever shrank its box.
        probe = np.stack([_nudge(base, rng, (1e-4, 2e-3), (0.01, 0.2)) for _ in range(min(pop, 16))])
        _, Ep = relaxer.relax(probe, np.full(len(probe), cur), H0, steps=args.steps, lr0=args.lr_start,
                              lr_min=args.lr_end)
        Ep = Ep[np.isfinite(Ep)]
        floor = float(np.median(Ep)) if len(Ep) else 0.0
        if floor > 0:
            soft = factor * floor                  # the calibrated floor decides (not the fixed --soft x n)
        log(f'  n={n}: relax floor on your packing at your side {floor:.1e}; an island counts as overlap-free '
            f'below {soft:.1e}; islands start {below:.0e} below your side')
    best = None
    best_side = cur
    stats = dict(children=0, lp=0, restarts=0, released=0, finds=0, moves={})
    islands = [Island(i, i < min(args.mirror, I)) for i in range(I)]
    for isl in islands:
        new_start(isl, base, parents, cur - below, pop, rng)
    t_end = time.time() + args.minutes * 60
    gen = 0

    def consider(arr, how):
        """Keep an LP result if it validates and beats the best side so far.

        Args:
            arr (numpy.ndarray): (n, 3) arrangement.
            how (str): how it was made.

        Returns:
            bool: True if it was kept.
        """
        nonlocal best, best_side
        p, side = _valid(arr, f'ga-{n}|{how}')
        if p is not None and side < best_side - 1e-12:
            best, best_side = (p, side, how), side
            stats['finds'] += 1
            log(f'  n={n}: generation {gen}: side {side:.9f} ({side - cur:+.2e}) via {how}')
            draw(True, how)
            return True
        return False

    def draw(improved=False, how=''):
        """Save a frame: best so far (left) and the best member of the smallest-box island (right).

        Args:
            improved (bool): this frame marks an improvement. Defaults to False.
            how (str): how the improvement was made. Defaults to "".

        Returns:
            None.
        """
        if viewer is None:
            return
        isl = min(islands, key=lambda s: (s.L, s.best_E))
        left = to_arrays(best[0]) if best else base
        viewer.update(n, gen, left, best_side, isl.best, isl.L, isl.label, f'{best_side - isl.L:.1e}',
                      improved=improved, force=True,
                      left_title=f'n={n}  best side {best_side:.9f}  ({best_side - cur:+.2e} from yours)',
                      note=(f'generation {gen}: island {isl.idx} ({isl.label}) at side {isl.L:.6f}, energy '
                            f'{isl.best_E:.1e}\nred: still overlapping'),
                      heading=(f'Improved! {how}' if improved else
                               f'search-ga n={n}: left = best so far, right = best member of the smallest-box island'))

    while time.time() < t_end:
        gen += 1
        # ---- children of every island, plus the members of islands whose side changed
        batch, Ls, owner = [], [], []
        for isl in islands:
            if isl.rerelax:
                for k in range(len(isl.P)):
                    batch.append(isl.P[k]); Ls.append(isl.L); owner.append((isl.idx, 'member', k))
            if isl.weights is None or gen % 5 == 0:
                isl.weights = overlap_weights(isl.best, isl.L)
            w = isl.weights
            wsum = float(w.sum())

            def pick(_w=w, _s=wsum):
                """A square index for a move: overlap-targeted with probability --targeting, else uniform.

                Args:
                    _w (numpy.ndarray): the island's overlap weights (bound at definition).
                    _s (float): their sum (bound at definition).

                Returns:
                    int: square index.
                """
                if _s > 0 and rng.random() < args.targeting:
                    return int(rng.choice(n, p=_w / _s))
                return int(rng.integers(n))
            for _ in range(C):
                parent = isl.P[int(rng.integers(len(isl.P)))]
                if not isl.mirror and rng.random() < args.crossover:
                    if rng.random() < 0.7:
                        mate = isl.P[int(rng.integers(len(isl.P)))]
                    else:
                        o = islands[(isl.idx + int(rng.choice([-2, -1, 1, 2]))) % I]
                        stuck = isl.since >= args.stall // 2
                        mate = o.best if (o.L >= isl.L or stuck) and o.P is not None else isl.P[int(rng.integers(len(isl.P)))]
                    child, kind = crossover(parent, mate, isl.L, rng, args.cross_ratio), 'crossover'
                else:
                    kind = kinds[int(rng.choice(len(kinds), p=pw))]
                    child = mutate(parent, isl.L, rng, kind, pick)
                    if isl.partner is not None:
                        child = symmetrize(child, isl.partner, np.abs(child - parent).max(1) > 1e-12)
                batch.append(child); Ls.append(isl.L); owner.append((isl.idx, kind, -1))
        stats['children'] += sum(1 for o in owner if o[2] < 0)
        Zs = np.stack(batch)
        Lv = np.array(Ls)
        Zs[..., 0] = np.clip(Zs[..., 0], 0.5, Lv[:, None] - 0.5)
        Zs[..., 1] = np.clip(Zs[..., 1], 0.5, Lv[:, None] - 0.5)
        Z, E = relaxer.relax(Zs, Lv, H0, steps=args.steps, lr0=args.lr_start, lr_min=args.lr_end)
        # ---- selection per island
        for isl in islands:
            rows = [b for b, o in enumerate(owner) if o[0] == isl.idx]
            members = [b for b in rows if owner[b][1] == 'member']
            if isl.rerelax and members:
                isl.P, isl.E = Z[members], E[members]
                isl.rerelax = False
            kids = [b for b in rows if owner[b][1] != 'member']
            P = np.concatenate([isl.P, Z[kids]])
            En = np.concatenate([isl.E, E[kids]])
            prev = isl.best_E
            keep = select(P, En, isl.L, pop, args.elite, args.diversity)
            for j in keep:
                if j >= len(isl.P) and math.isfinite(prev) and En[j] < prev:
                    kd = owner[kids[j - len(isl.P)]][1]
                    stats['moves'][kd] = stats['moves'].get(kd, 0) + 1
            isl.P, isl.E = P[keep], En[keep]
            isl.age += 1
            if isl.best_E < 0.5 * isl.ref_E:
                isl.ref_E, isl.since = isl.best_E, 0
            else:
                isl.since += 1
            if isl.best_E < soft:                    # overlap-free: the box shrinks
                isl.L -= args.shrink
                isl.rerelax = True
                isl.ref_E, isl.since = math.inf, 0
        # ---- exact LP on each island's best
        if gen % args.legal_every == 0:
            cap = best_side - 1e-9
            res, _ = gather(pool, [pool.submit(lp_finish_worker, (isl.best, cap)) for isl in islands],
                            args.job_limit, log, f'n={n}: generation {gen}: LP')
            stats['lp'] += len(islands)
            for isl, r in zip(islands, res):
                if r is None:
                    continue
                arr, side, full = r
                isl.lp_side = side
                if arr is not None:
                    consider(arr, f'GA island {isl.idx} ({isl.label}), generation {gen}, LP')
                if full is not None and side < isl.L - args.shrink:      # the box follows the LP
                    isl.L = side
                    isl.rerelax = True
        # ---- restarts
        Lmin = min(isl.L for isl in islands)
        protect = min(islands, key=lambda s: (s.L, s.best_E)).idx
        for isl in islands:
            if isl.idx == protect:
                continue
            stalled = isl.since >= args.stall
            behind = isl.age >= 100 and isl.L > Lmin + 1e-3
            if not (stalled or behind):
                continue
            if isl.mirror and stalled and rng.random() < 0.5:
                free = [s for s in islands if not s.mirror and s.idx != protect]
                if free:
                    weak = max(free, key=lambda s: (s.L, s.best_E))
                    weak.P = np.stack([_nudge(isl.best, rng) for _ in range(pop)])
                    weak.E = np.full(pop, math.inf)
                    weak.L, weak.partner, weak.label = isl.L, None, f'released from mirror island {isl.idx}'
                    weak.age, weak.since, weak.ref_E, weak.rerelax, weak.weights = 0, 0, math.inf, True, None
                    stats['released'] += 1
            new_start(isl, to_arrays(best[0]) if best else base,
                      parents, (best_side if best else cur) - below, pop, rng)
            stats['restarts'] += 1
        if viewer is not None and gen % max(1, int(getattr(args, 'frames_every', 10) or 10)) == 0:
            draw()
        if gen % args.log_every == 0:
            boxes = ' '.join(f'{s.L - cur:+.1e}' for s in islands)
            top = sorted(stats['moves'].items(), key=lambda kv: -kv[1])[:4]
            log(f'  n={n}: generation {gen}: island sides vs yours {boxes}; best energy '
                f'{min(s.best_E for s in islands):.1e}; best LP side {min(s.lp_side for s in islands):.9f}; '
                f'{stats["restarts"]} restarts; moves making new island bests: '
                f'{", ".join(f"{k} {v}" for k, v in top) or "none yet"}; {max(0.0, t_end - time.time()) / 60:.1f} min left')
    return best, gen, stats


def run(args) -> None:
    """Run search-ga on the chosen puzzles; dry run unless --apply.

    Args:
        args (argparse.Namespace): portfolio, n, donors, backend, precision, the GA options
            (see ga_one), lp_turn_seconds, workers, seed, frames, frames_every, output and apply.

    Returns:
        None. Prints progress and each improvement, writes a CSV report and, with --apply, saves.
    """
    port = load_portfolio(args.portfolio)
    targets = [n for n in (int(x) for x in parse_bands(args.n)) if 2 <= n <= 1000 and math.isqrt(n) ** 2 != n]
    targets = apply_skip(targets, args)
    donors = load_donors(args.donors) if args.donors else []
    bits = int(getattr(args, 'precision', 64) or 64) if args.backend == 'gpu' else 64
    print(f'search-ga: {len(targets)} puzzle(s); {args.islands} islands ({args.mirror} mirror) x {args.pop} packings, '
          f'{args.children} children each per generation; {args.minutes:g} min each; backend {args.backend} '
          f'({bits}-bit); {args.workers} CPU workers; {"apply" if args.apply else "DRY RUN, add --apply to save"}',
          flush=True)
    rng = np.random.default_rng(args.seed)
    out = Path(args.output)
    out.parent.mkdir(parents=True, exist_ok=True)
    total, improved = 0.0, 0
    viewer, frames_root = None, None
    if getattr(args, 'frames', None):
        frames_root = Path(args.frames) / out.stem                        # one folder per run (per --output)
        viewer = LiveView(every=1, title='SquarePak search-ga', show=False)
        print(f'  saving images under {frames_root}\\n<N>\\ (one folder per puzzle): every '
              f'{int(getattr(args, "frames_every", 10) or 10)} generations and at each improvement', flush=True)
    with out.open('w', newline='', encoding='utf-8') as fh, Workers(args.workers) as pool:
        if args.backend == 'gpu':
            # Lazy import: basin_tf loads TensorFlow (optional, slow); only GPU runs need it.
            from squarepak.optimizers.basin_tf import relaxer_for, setup_gpu
            if not setup_gpu():
                print('WARNING: TensorFlow sees no GPU; relaxing on the CPU through TensorFlow (slow). '
                      'Use --backend cpu.', flush=True)
            relaxer = relaxer_for(bits)
        else:
            relaxer = CpuRelaxer(pool, args.job_limit, lambda s: print(s, flush=True))
        w = csv.writer(fh)
        w.writerow(['n', 'old_side', 'new_side', 'score_gain', 'how', 'generations', 'children', 'restarts',
                    'released', 'seconds'])
        for k_target, n in enumerate(targets, 1):
            spin_status(f'search-ga n={n} (puzzle {k_target}/{len(targets)})')
            if n not in port:
                print(f'n={n}: not in the portfolio; skipped', flush=True)
                continue
            cur = side_of(port, n)
            base = origin(to_arrays(port[n]))
            n45 = int(np.sum(np.abs(_amod(base[:, 2]) - math.pi / 4) < 1e-6))
            parents = []
            for k in (1, 2, 3, 4):
                m = n + k
                if m <= 1000 and m in port:
                    parents.append((f'n{m}', k, origin(to_arrays(port[m]))))
                for name, d in donors:
                    if m in d and len(d[m]) == m:
                        parents.append((f'{name}:n{m}', k, origin(np.asarray(d[m], float))))
            print(f'n={n}: current side {cur:.9f}; {len(parents)} n+1..n+4 start packing(s)'
                  + (f'; note: {n45} squares at 45 degrees (the GA rarely changes such structures)' if n45 >= 5 else ''),
                  flush=True)
            t0 = time.time()
            if viewer is not None:
                viewer.set_save_dir(frames_root / f'n{n}')
            res, gens, st = ga_one(n, cur, base, parents, args, pool, relaxer, rng, log=lambda s: print(s, flush=True),
                                   viewer=viewer)
            if res is None:
                print(f'n={n}: no improvement in {gens} generation(s) ({st["children"]} children, '
                      f'{st["restarts"]} restarts)', flush=True)
                continue
            p, side, how = res
            if args.lp_turn_seconds > 0:
                r, _ = gather(pool, [pool.submit(lp_turn_worker, (to_arrays(p), side - 1e-9, args.lp_turn_seconds,
                                                                  int(rng.integers(1 << 30))))],
                              args.lp_turn_seconds + args.job_limit, lambda s: print(s, flush=True), f'n={n}: angle turns')
                if r[0] is not None and r[0][0] is not None:
                    q, s2 = _valid(r[0][0], f'ga-{n}|turns')
                    if q is not None and s2 < side - 1e-12:
                        p, side, how = q, s2, how + ' + angle turns'
            gain = (cur - side) / math.sqrt(n)
            saved = bool(save_best(p, args.portfolio)) if args.apply else False
            port[n] = p
            total += gain
            improved += 1
            print(f'n={n}: {cur:.9f} -> {side:.9f} (+{gain:.3e}) via {how}{"; saved" if saved else ""}', flush=True)
            w.writerow([n, f'{cur:.12f}', f'{side:.12f}', f'{gain:.6e}', how, gens, st['children'], st['restarts'],
                        st['released'], f'{time.time() - t0:.0f}'])
            fh.flush()
    print(f'search-ga done: {improved} of {len(targets)} puzzle(s) improved; total gain {total:.6e}; report {out}'
          + ('' if args.apply else ' (dry run: nothing saved)'), flush=True)
    if improved and args.apply:
        print('Next: search-extend --apply (a better n can also help larger n), then export, certify --fix and gate.',
              flush=True)
