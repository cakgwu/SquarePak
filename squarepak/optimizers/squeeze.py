"""V2.9 fast squeeze optimizer and neighbor transfer.

Squeeze
    Fix a container side L and minimise a smooth overlap penalty with L-BFGS.
    The penalty for each nearby pair is the squared SAT penetration depth
    (the smallest overlap over the four separating axes), with an analytic
    gradient. Container walls add squared violations. Everything is vectorised
    with numpy; candidate pairs come from a KD-tree.

    The optimisation uses squares inflated by a factor (1 + eps). If the
    inflated penetration is below eps/2 everywhere, the true unit squares are
    provably separated (see _feasible). Every result is then re-checked with
    the exact SAT validator before it is returned.

    An outer loop bisects on L: shrink, re-solve, keep the result if feasible.

Neighbor transfer
    Seed puzzle n from puzzle n+1 with one square removed, or from n-1 with
    one square inserted in the largest hole, then squeeze. Only results that
    beat the incumbent for n are returned.

Pure numpy/scipy. No external coordinates are read.
"""
from __future__ import annotations

import math
import time
from dataclasses import dataclass, field

import numpy as np
from scipy.optimize import minimize
from scipy.spatial import cKDTree

from squarepak.models import Packing, Square
from squarepak.geometry.core import enclosing_side
from squarepak.validation.checks import validate

HALF_PI = math.pi / 2
PAIR_RADIUS = math.sqrt(2.0) + 0.35   # centre distance that can still overlap, plus margin


# --------------------------------------------------------------------------- arrays

def to_arrays(p: Packing) -> np.ndarray:
    """A packing as an array.

    Args:
        p (Packing): the packing.

    Returns:
        numpy.ndarray: (n, 3) x, y, angle (radians).
    """
    return np.array([(s.x, s.y, s.angle) for s in p.squares], dtype=float)


def _half_extent(t: np.ndarray, h0: float) -> np.ndarray:
    """Half-width of the axis-aligned bounding box of squares of half side h0.

    Args:
        t (numpy.ndarray): angles, radians.
        h0 (float): half side (0.5 for unit squares).

    Returns:
        numpy.ndarray: h0 x (|cos t| + |sin t|).
    """
    return h0 * (np.abs(np.cos(t)) + np.abs(np.sin(t)))


def _bbox(a: np.ndarray, h0: float = 0.5):
    """Axis-aligned bounding box of an array packing.

    Args:
        a (numpy.ndarray): (n, 3) x, y, angle.
        h0 (float): half side of the squares. Defaults to 0.5.

    Returns:
        tuple[float, float, float, float]: (xmin, ymin, xmax, ymax).
    """
    w = _half_extent(a[:, 2], h0)
    return ((a[:, 0] - w).min(), (a[:, 1] - w).min(),
            (a[:, 0] + w).max(), (a[:, 1] + w).max())


def from_arrays(a: np.ndarray, source: str) -> Packing:
    """Turn an array into a Packing: shift the bounding box to the origin and fold angles into [-45, 45) degrees.

    Args:
        a (numpy.ndarray): (n, 3) x, y, angle.
        source (str): provenance label.

    Returns:
        Packing: the packing (not validated).
    """
    xmin, ymin, _, _ = _bbox(a)
    t = (a[:, 2] + math.pi / 4) % HALF_PI - math.pi / 4
    return Packing.from_squares(
        (Square(float(x - xmin), float(y - ymin), float(tt))
         for (x, y, _), tt in zip(a, t)), source)


# --------------------------------------------------------------------------- energy

def _pairs(a: np.ndarray, radius: float) -> np.ndarray:
    """Index pairs of squares whose centres are within radius (KD-tree).

    Args:
        a (numpy.ndarray): (n, 3) array.
        radius (float): centre distance limit.

    Returns:
        numpy.ndarray: (P, 2) int64 pairs, i < j.
    """
    if len(a) < 2:
        return np.zeros((0, 2), dtype=np.int64)
    p = cKDTree(a[:, :2]).query_pairs(radius, output_type='ndarray')
    return p.astype(np.int64)


def _pair_terms(a: np.ndarray, pairs: np.ndarray, h0: float):
    """Penetration of each pair along its best separating axis, plus the pieces its gradient needs.

    Args:
        a (numpy.ndarray): (n, 3) array.
        pairs (numpy.ndarray): (P, 2) pairs.
        h0 (float): half side of the squares.

    Returns:
        tuple of numpy.ndarray, each (P,): penetration (positive = overlap), owner square of
            the axis, other square, axis x and y, centre offsets dx and dy, projected distance
            d, and cos/sin of the relative angle.
    """
    i, j = pairs[:, 0], pairs[:, 1]
    # Four candidate axes: two edge normals of i, two of j.
    owner = np.stack([i, i, j, j])                      # (4, P)
    other = np.stack([j, j, i, i])
    offset = np.array([0.0, HALF_PI, 0.0, HALF_PI])[:, None]
    phi = a[owner, 2] + offset
    ux, uy = np.cos(phi), np.sin(phi)
    dx = a[other, 0] - a[owner, 0]
    dy = a[other, 1] - a[owner, 1]
    d = dx * ux + dy * uy
    alpha = a[other, 2] - phi
    ca, sa = np.cos(alpha), np.sin(alpha)
    r = h0 * (np.abs(ca) + np.abs(sa))
    o = h0 + r - np.abs(d)
    k = np.argmin(o, axis=0)                            # separating axis per pair
    col = np.arange(len(i))
    pick = lambda m: m[k, col]
    return (pick(o), pick(owner), pick(other), pick(ux), pick(uy),
            pick(dx), pick(dy), pick(d), pick(ca), pick(sa))


def energy_grad(z: np.ndarray, n: int, L: float, pairs: np.ndarray, h0: float):
    """Overlap energy and its analytic gradient for L-BFGS (pairs plus the walls of [0, L]^2).

    Args:
        z (numpy.ndarray): flat variables: all x, then all y, then all angles (length 3n).
        n (int): number of squares.
        L (float): box side.
        pairs (numpy.ndarray): (P, 2) candidate pairs.
        h0 (float): half side of the squares.

    Returns:
        tuple[float, numpy.ndarray]: (energy, gradient in the same flat layout as z).
    """
    a = z.reshape(3, n).T
    g = np.zeros((n, 3))
    e = 0.0
    if len(pairs):
        o, own, oth, ux, uy, dx, dy, d, ca, sa = _pair_terms(a, pairs, h0)
        m = o > 0
        if m.any():
            o, own, oth = o[m], own[m], oth[m]
            ux, uy, dx, dy, d, ca, sa = ux[m], uy[m], dx[m], dy[m], d[m], ca[m], sa[m]
            e += float(np.dot(o, o))
            w = 2.0 * o
            s = np.sign(d)
            dr = h0 * (-np.sign(ca) * sa + np.sign(sa) * ca)    # d r / d alpha
            dperp = -dx * uy + dy * ux                          # (c_b - c_a) . u_perp
            np.add.at(g[:, 0], own, w * s * ux)
            np.add.at(g[:, 1], own, w * s * uy)
            np.add.at(g[:, 0], oth, -w * s * ux)
            np.add.at(g[:, 1], oth, -w * s * uy)
            np.add.at(g[:, 2], own, w * (-dr - s * dperp))
            np.add.at(g[:, 2], oth, w * dr)
    # Container [0, L]^2.
    t = a[:, 2]
    c, sn = np.cos(t), np.sin(t)
    ext = h0 * (np.abs(c) + np.abs(sn))
    dext = h0 * (-np.sign(c) * sn + np.sign(sn) * c)
    for axis in (0, 1):
        lo = ext - a[:, axis]
        hi = a[:, axis] + ext - L
        for v, sgn in ((lo, -1.0), (hi, 1.0)):
            m = v > 0
            if m.any():
                vv = v[m]
                e += float(np.dot(vv, vv))
                g[m, axis] += 2 * vv * sgn
                g[m, 2] += 2 * vv * dext[m]
    return e, g.T.ravel()


def max_violation(a: np.ndarray, L: float, h0: float) -> float:
    """Largest penetration (pairs or walls) for squares of half side h0; <= 0 means none.

    Args:
        a (numpy.ndarray): (n, 3) array.
        L (float): box side.
        h0 (float): half side of the squares.

    Returns:
        float: the worst violation.
    """
    worst = -math.inf
    pairs = _pairs(a, PAIR_RADIUS)
    if len(pairs):
        worst = max(worst, float(_pair_terms(a, pairs, h0)[0].max()))
    ext = _half_extent(a[:, 2], h0)
    for axis in (0, 1):
        worst = max(worst, float((ext - a[:, axis]).max()),
                    float((a[:, axis] + ext - L).max()))
    return worst


def _feasible(a: np.ndarray, L: float, eps: float) -> bool:
    """Proof of feasibility with inflated squares: if squares of half side (1 + eps)/2 violate by less than eps/2, unit squares fit with no overlap.

    Every overlap along an axis drops by at least eps, and every wall violation by at
    least eps/2, when the squares shrink back to unit size.

    Args:
        a (numpy.ndarray): (n, 3) array.
        L (float): box side.
        eps (float): inflation.

    Returns:
        bool: True if the unit squares neither overlap nor leave [0, L]^2.
    """
    return max_violation(a, L, 0.5 * (1 + eps)) < 0.5 * eps


# --------------------------------------------------------------------------- solve at fixed L

@dataclass
class SolveStats:
    """Counters for solve_at.

    Attributes:
        evaluations (int): energy evaluations.
        chunks (int): L-BFGS chunks run.
    """
    evaluations: int = 0
    chunks: int = 0


def solve_at(a0: np.ndarray, L: float, eps: float = 2e-7, chunk: int = 150,
             max_chunks: int = 30, stats: SolveStats | None = None):
    """Minimise the inflated-square overlap energy inside [0, L]^2 with L-BFGS, in chunks, until provably feasible.

    Args:
        a0 (numpy.ndarray): (n, 3) start.
        L (float): box side.
        eps (float): inflation of the squares, the safety margin. Defaults to 2e-7.
        chunk (int): L-BFGS iterations per chunk (pairs are refreshed between chunks).
            Defaults to 150.
        max_chunks (int): largest number of chunks. Defaults to 30.
        stats (SolveStats | None): counters to update. Defaults to None.

    Returns:
        numpy.ndarray | None: a feasible (n, 3) array, or None if the energy stalled above 0.
    """
    n = len(a0)
    h0 = 0.5 * (1 + eps)
    z = a0.T.ravel().copy()
    prev = math.inf
    for _ in range(max_chunks):
        a = z.reshape(3, n).T
        pairs = _pairs(a, PAIR_RADIUS)
        res = minimize(energy_grad, z, args=(n, L, pairs, h0), jac=True, method='L-BFGS-B',
                       options={'maxiter': chunk, 'ftol': 0.0, 'gtol': 1e-16, 'maxcor': 20})
        z = res.x
        if stats is not None:
            stats.evaluations += int(res.nfev)
            stats.chunks += 1
        a = z.reshape(3, n).T
        if _feasible(a, L, eps):
            return a.copy()
        # Stalled in a non-zero local minimum: give up at this L.
        if res.fun > 0.999 * prev and res.fun > 1e-14:
            return None
        prev = res.fun
    return None


def _check(a: np.ndarray, source: str) -> Packing | None:
    """Strictly validate an array packing.

    Args:
        a (numpy.ndarray): (n, 3) array.
        source (str): provenance label.

    Returns:
        Packing | None: the packing if valid, else None.
    """
    p = from_arrays(a, source)
    return p if validate(p, tolerance=0.0).valid else None


# --------------------------------------------------------------------------- squeeze

@dataclass
class SqueezeResult:
    """Outcome of squeeze().

    Attributes:
        packing (Packing | None): best validated packing (None if none was found).
        start_side (float): side of the input.
        best_side (float): side of packing (inf if none).
        accepted_steps (int): successful side reductions.
        attempts (int): sides tried.
        seconds (float): wall time.
        log (list): progress lines.
    """
    packing: Packing | None
    start_side: float
    best_side: float
    accepted_steps: int = 0
    attempts: int = 0
    seconds: float = 0.0
    log: list = field(default_factory=list)


def _fit_into(a: np.ndarray, L: float) -> np.ndarray:
    """Scale the centres about the bounding box so the packing targets side L (angles unchanged).

    Args:
        a (numpy.ndarray): (n, 3) array.
        L (float): target side.

    Returns:
        numpy.ndarray: the scaled copy, bounding box starting near the origin.
    """
    xmin, ymin, xmax, ymax = _bbox(a)
    side = max(xmax - xmin, ymax - ymin)
    b = a.copy()
    b[:, 0] -= xmin
    b[:, 1] -= ymin
    if side > 0:
        f = L / side
        b[:, 0] = (b[:, 0] - side / 2) * f + L / 2
        b[:, 1] = (b[:, 1] - side / 2) * f + L / 2
    return b


def squeeze(p: Packing, start_step: float | None = None, min_step: float = 2e-6,
            time_limit: float = 60.0, jitter: float = 0.0, retries: int = 0,
            seed: int = 0, eps: float = 2e-7, target: float | None = None) -> SqueezeResult:
    """Shrink the box side by bisection from a valid packing: try a smaller side, keep it if solve_at proves it feasible.

    Args:
        p (Packing): the packing.
        start_step (float | None): first side reduction; default max(1e-3, 0.004 x side).
        min_step (float): stop when the step falls below this. Defaults to 2e-6.
        time_limit (float): seconds. Defaults to 60.0.
        jitter (float): random noise added before a retry. Defaults to 0.0.
        retries (int): retries with jitter at a failed side. Defaults to 0.
        seed (int): random seed. Defaults to 0.
        eps (float): inflation used by solve_at. Defaults to 2e-7.
        target (float | None): if given, the first attempt is made directly at this side
            (neighbor transfer, where the start does not fit the incumbent side). Defaults to None.

    Returns:
        SqueezeResult: the best validated packing (None if target was given and nothing
            succeeded) and counters.
    """
    rng = np.random.default_rng(seed)
    t0 = time.time()
    a = to_arrays(p)
    n = len(a)
    start = enclosing_side(p)
    best_a, best_L = (a, start) if target is None else (None, math.inf)
    step = start_step if start_step is not None else max(1e-3, 0.004 * start)
    out = SqueezeResult(None, start, best_L)
    first = target
    while time.time() - t0 < time_limit:
        if first is not None:
            L, base = first, a
            first = None
        else:
            if best_a is None or step < min_step:
                break
            L, base = best_L - step, best_a
            if L < math.sqrt(n):
                step /= 2
                continue
        ok = None
        for attempt in range(1 + retries):
            init = _fit_into(base, L)
            if attempt or jitter:
                # Escalating shakes help jammed packings change contact topology.
                scale = jitter if jitter else (0.02, 0.06, 0.15, 0.3)[(attempt - 1) % 4]
                init[:, :2] += rng.normal(0, scale, (n, 2))
                init[:, 2] += rng.normal(0, scale, n)
            out.attempts += 1
            sol = solve_at(init, L, eps=eps)
            if sol is not None:
                cand = _check(sol, p.source)
                if cand is not None:
                    ok = (sol, enclosing_side(cand))
                    break
        if ok is not None and ok[1] < best_L:
            best_a, best_L = ok
            out.accepted_steps += 1
            out.log.append(('ok', L, best_L))
            step *= 1.6
        else:
            out.log.append(('fail', L))
            step /= 2
    out.seconds = time.time() - t0
    if best_a is not None and (target is not None or best_L < start):
        out.packing = from_arrays(best_a, f'squeeze|{p.source}')
        out.best_side = enclosing_side(out.packing)
    return out


# --------------------------------------------------------------------------- neighbor transfer

def removal_seeds(parent: Packing, count: int, seed: int = 0) -> list[Packing]:
    """The parent packing with one square removed, for several choices (corner and wall squares first).

    Args:
        parent (Packing): the n+1 packing.
        count (int): how many variants.
        seed (int): random seed for the remaining choices. Defaults to 0.

    Returns:
        list[Packing]: variants with n = parent.n - 1.
    """
    a = to_arrays(parent)
    xmin, ymin, xmax, ymax = _bbox(a)
    w = _half_extent(a[:, 2], 0.5)
    wall = np.minimum.reduce([a[:, 0] - w - xmin, xmax - a[:, 0] - w,
                              a[:, 1] - w - ymin, ymax - a[:, 1] - w])
    order = list(np.argsort(wall))
    corners = [int(np.argmin(np.hypot(a[:, 0] - cx, a[:, 1] - cy)))
               for cx in (xmin, xmax) for cy in (ymin, ymax)]
    rng = np.random.default_rng(seed)
    picks: list[int] = []
    for k in corners + order[:max(0, count // 2)] + list(rng.permutation(len(a))):
        if k not in picks:
            picks.append(int(k))
        if len(picks) >= count:
            break
    return [Packing.from_squares(parent.squares[:k] + parent.squares[k + 1:],
                                 f'transfer-remove-{parent.n}-{k}') for k in picks]


def insertion_seeds(parent: Packing, count: int, resolution: float = 0.08) -> list[Packing]:
    """The parent packing with one square added at the emptiest points of its box (upright and at 45 degrees).

    Args:
        parent (Packing): the n-1 packing.
        count (int): how many variants.
        resolution (float): grid spacing for the empty-point search. Defaults to 0.08.

    Returns:
        list[Packing]: variants with n = parent.n + 1 (they may overlap until squeezed).
    """
    a = to_arrays(parent)
    xmin, ymin, xmax, ymax = _bbox(a)
    side = max(xmax - xmin, ymax - ymin)
    g = np.arange(0.5, max(side - 0.5, 0.5) + 1e-9, resolution)
    gx, gy = np.meshgrid(g + xmin, g + ymin)
    pts = np.column_stack([gx.ravel(), gy.ravel()])
    dist, _ = cKDTree(a[:, :2]).query(pts)
    seeds = []
    taken: list[np.ndarray] = []
    for idx in np.argsort(-dist):
        q = pts[idx]
        if any(np.hypot(*(q - t)) < 1.0 for t in taken):
            continue
        taken.append(q)
        for ang in (0.0, math.pi / 4):
            seeds.append(Packing.from_squares(
                parent.squares + (Square(float(q[0]), float(q[1]), ang),),
                f'transfer-insert-{parent.n}'))
        if len(seeds) >= count:
            break
    return seeds[:count]


@dataclass
class TransferResult:
    """Outcome of improve().

    Attributes:
        n (int): puzzle size.
        incumbent_side (float): side before.
        best_side (float): best side found.
        packing (Packing | None): the improved packing, or None.
        method (str): "self", "remove" (from n+1) or "insert" (from n-1), with "+squeeze"
            when the result was squeezed further.
        tried (int): squeezes run.
        seconds (float): wall time.
    """
    n: int
    incumbent_side: float
    best_side: float
    packing: Packing | None
    method: str = ''
    tried: int = 0
    seconds: float = 0.0


def improve(n: int, portfolio: dict[int, Packing], time_limit: float = 120.0,
            seeds_per_neighbor: int = 6, self_squeeze: bool = True,
            seed: int = 0) -> TransferResult:
    """Improve puzzle n within a time budget: squeeze it, then squeeze n+1 minus a square, then n-1 plus a square.

    Args:
        n (int): puzzle size.
        portfolio (dict[int, Packing]): packings for n-1, n and n+1 (others ignored).
        time_limit (float): seconds. Defaults to 120.0.
        seeds_per_neighbor (int): variants tried per neighbour. Defaults to 6.
        self_squeeze (bool): squeeze n itself first. Defaults to True.
        seed (int): random seed. Defaults to 0.

    Returns:
        TransferResult: the best result (packing None if nothing improved).
    """
    t0 = time.time()
    inc = portfolio.get(n)
    inc_side = enclosing_side(inc) if inc is not None else float(math.ceil(math.sqrt(n)))
    best = TransferResult(n, inc_side, inc_side, None)

    def remaining() -> float:
        """Seconds left in the time budget.

        Returns:
            float: time_limit minus elapsed time.
        """
        return time_limit - (time.time() - t0)

    def consider(res: SqueezeResult, method: str):
        """Keep a squeeze result if it has n squares and beats the best so far.

        Args:
            res (SqueezeResult): the squeeze result.
            method (str): label for the result.

        Returns:
            None.
        """
        best.tried += 1
        if res.packing is not None and res.packing.n == n and res.best_side < best.best_side - 1e-9:
            best.best_side, best.packing, best.method = res.best_side, res.packing, method

    if self_squeeze and inc is not None and remaining() > 0:
        consider(squeeze(inc, time_limit=min(remaining(), time_limit / 3), seed=seed), 'self')

    starts: list[tuple[str, Packing]] = []
    if n + 1 in portfolio:
        starts += [('remove', s) for s in removal_seeds(portfolio[n + 1], seeds_per_neighbor, seed)]
    if n - 1 in portfolio:
        starts += [('insert', s) for s in insertion_seeds(portfolio[n - 1], seeds_per_neighbor)]
    for method, s in starts:
        if remaining() <= 0:
            break
        # First reach the current best side directly, then keep squeezing.
        target = best.best_side - 1e-6
        if target < math.sqrt(n):
            break
        res = squeeze(s, target=target, time_limit=min(remaining(), max(5.0, time_limit / 6)),
                      retries=1, seed=seed)
        consider(res, method)
        if best.packing is not None and method != 'self' and remaining() > 0:
            res2 = squeeze(best.packing, time_limit=min(remaining(), 10.0), seed=seed + 1)
            consider(res2, method + '+squeeze')
    best.seconds = time.time() - t0
    if best.packing is not None and not validate(best.packing, tolerance=0.0).valid:
        best.packing, best.best_side = None, inc_side
    return best


# --------------------------------------------------------------------------- monotone fill

def monotone_fill(portfolio: dict[int, Packing], max_n: int = 1000) -> dict[int, Packing]:
    """Enforce side(n) <= side(n+1) by dropping one square from a better n+1 packing.

    Removing a square never creates an overlap and never enlarges the box, so every result
    is valid by construction (and is re-validated anyway). Runs top-down so improvements cascade.

    Args:
        portfolio (dict[int, Packing]): packings by n.
        max_n (int): largest n. Defaults to 1000.

    Returns:
        dict[int, Packing]: only the changed entries.
    """
    changed: dict[int, Packing] = {}
    sides = {n: enclosing_side(p) for n, p in portfolio.items()}
    for n in range(max_n - 1, 0, -1):
        parent = changed.get(n + 1, portfolio.get(n + 1))
        if parent is None:
            continue
        cur = sides.get(n, float(math.ceil(math.sqrt(n))))
        parent_side = sides[n + 1]
        if parent_side >= cur - 1e-12:
            continue
        best = None
        for cand in removal_seeds(parent, min(parent.n, 8)):
            s = enclosing_side(cand)
            if best is None or s < best[0]:
                best = (s, cand)
        s, cand = best
        cand = from_arrays(to_arrays(cand), f'monotone-from-{n + 1}|{parent.source}')
        if validate(cand, tolerance=0.0).valid and s < cur - 1e-12:
            changed[n] = cand
            sides[n] = enclosing_side(cand)
    return changed


def improve_worker(args) -> TransferResult:
    """Process-pool entry for improve(); receives only the n-1, n and n+1 packings.

    Args:
        args (tuple): (n, local portfolio dict, time_limit, seeds_per_neighbor, seed).

    Returns:
        TransferResult: the result of improve().
    """
    n, local, time_limit, seeds_per_neighbor, seed = args
    return improve(n, local, time_limit=time_limit,
                   seeds_per_neighbor=seeds_per_neighbor, seed=seed)
