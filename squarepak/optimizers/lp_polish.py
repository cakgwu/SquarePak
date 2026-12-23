"""V2.19 fixed-angle LP polish with angle classes (polish-angles, search-band --lp).

With every square's angle fixed and one separating axis chosen for each nearby
pair, "no overlap" becomes linear in the centers:

    s * (c_j - c_i) . a  >=  r_i(a) + r_j(a) + margin

where a is the chosen axis (an edge normal of i or j), s the side j is on and
r(a) a square's half-width along a. Walls are linear too, so minimizing the side
L is a linear program. Any solution of it is a valid packing, because each pair
is separated by its axis. Solving, re-choosing the axes at the new positions and
solving again converges to a translation optimum for those angles.

Angles are then improved by trial: squares are grouped into angle classes
(squares tilted alike move together), each class is turned by +/- delta, the LP
is re-solved, and the change is kept if L drops. Delta shrinks when a full pass
finds nothing. Finally the classes are released and tilted squares are turned
one at a time. This follows the "tie angles into classes, then release them"
suggestion in the chaydavs/squares-in-squares research notes; see README.
"""
from __future__ import annotations

import math
import os
import time

import numpy as np
from scipy.optimize import linprog
from scipy.sparse import coo_matrix
from scipy.spatial import cKDTree

MARGIN = 1e-9           # minimum pair gap; polish-angles --margin overrides (2e-10 tested worse in V2.19.4)
HALF = 0.5


def _half_width(theta, alpha):
    """Half-width of unit squares at angle theta measured along direction alpha.

    Args:
        theta (numpy.ndarray | float): square angles, radians.
        alpha (numpy.ndarray | float): direction angles, radians.

    Returns:
        numpy.ndarray | float: 0.5 x (|cos(theta - alpha)| + |sin(theta - alpha)|).
    """
    d = theta - alpha
    return HALF * (np.abs(np.cos(d)) + np.abs(np.sin(d)))


def _choose_axes(P, T, pairs):
    """For each pair, the edge normal (of i or j) with the largest separation gap.

    Args:
        P (numpy.ndarray): (n, 2) centers.
        T (numpy.ndarray): (n,) angles.
        pairs (numpy.ndarray): (m, 2) square index pairs.

    Returns:
        tuple[numpy.ndarray, numpy.ndarray, numpy.ndarray]: per pair the axis angle, the
            sign of j's side along it (+1/-1) and the current gap.
    """
    i, j = pairs[:, 0], pairs[:, 1]
    d = P[j] - P[i]
    best_gap = np.full(len(pairs), -np.inf)
    best_alpha = np.zeros(len(pairs))
    best_sign = np.ones(len(pairs))
    for alpha in (T[i], T[i] + math.pi / 2, T[j], T[j] + math.pi / 2):
        proj = d[:, 0] * np.cos(alpha) + d[:, 1] * np.sin(alpha)
        gap = np.abs(proj) - _half_width(T[i], alpha) - _half_width(T[j], alpha)
        better = gap > best_gap
        best_gap = np.where(better, gap, best_gap)
        best_alpha = np.where(better, alpha, best_alpha)
        best_sign = np.where(better, np.sign(proj + 1e-300), best_sign)
    return best_alpha, best_sign, best_gap


def lp_step(P, T, trust=0.25, radius_extra=0.15):
    """One LP: minimize the side L over the centers, angles fixed, each pair separated along its chosen axis by MARGIN.

    Args:
        P (numpy.ndarray): (n, 2) current centers.
        T (numpy.ndarray): (n,) fixed angles.
        trust (float): largest move per square in x and y. Defaults to 0.25.
        radius_extra (float): extra distance for the candidate pair search. Defaults to 0.15.

    Returns:
        tuple[numpy.ndarray, float] | None: (new centers (n, 2), side L) or None if the LP
            failed (for example infeasible from an overlapping start).
    """
    n = len(P)
    tree = cKDTree(P)
    pairs = np.array(sorted(tree.query_pairs(math.sqrt(2) + 2 * trust + radius_extra)), dtype=np.int64)
    if len(pairs) == 0:
        pairs = np.zeros((0, 2), np.int64)
    nv = 2 * n + 1                                # x_0..x_{n-1}, y_0..y_{n-1}, L
    rows, cols, vals, rhs = [], [], [], []
    r = 0
    if len(pairs):
        alpha, sign, _ = _choose_axes(P, T, pairs)
        ca, sa = np.cos(alpha), np.sin(alpha)
        need = _half_width(T[pairs[:, 0]], alpha) + _half_width(T[pairs[:, 1]], alpha) + MARGIN
        # -s*(xj - xi)*ca - s*(yj - yi)*sa <= -need
        k = np.arange(len(pairs))
        for var_off, coef in ((0, ca), (n, sa)):
            rows += [r + k, r + k]
            cols += [var_off + pairs[:, 1], var_off + pairs[:, 0]]
            vals += [-sign * coef, sign * coef]
        rhs.append(-need)
        r += len(pairs)
    e = HALF * (np.abs(np.cos(T)) + np.abs(np.sin(T)))
    idx = np.arange(n)
    for off in (0, n):                            # -x_i <= -e_i ;  x_i - L <= -e_i
        rows += [r + idx]; cols += [off + idx]; vals += [-np.ones(n)]; rhs.append(-e); r += n
        rows += [r + idx, r + idx]; cols += [off + idx, np.full(n, 2 * n)]
        vals += [np.ones(n), -np.ones(n)]; rhs.append(-e); r += n
    A = coo_matrix((np.concatenate(vals), (np.concatenate(rows), np.concatenate(cols))), shape=(r, nv)).tocsr()
    b = np.concatenate(rhs)
    c = np.zeros(nv)
    c[-1] = 1.0
    lo = np.concatenate([P[:, 0] - trust, P[:, 1] - trust, [0.0]])
    hi = np.concatenate([P[:, 0] + trust, P[:, 1] + trust, [None]])
    bounds = [(a, None if bb is None else float(bb)) for a, bb in zip(lo, hi)]
    res = linprog(c, A_ub=A, b_ub=b, bounds=bounds, method='highs',
                  options={'primal_feasibility_tolerance': 1e-10, 'dual_feasibility_tolerance': 1e-10,
                           'time_limit': 60.0})
    if res.status != 0:
        return None
    z = res.x
    return np.column_stack([z[:n], z[n:2 * n]]), float(z[-1])


def lp_solve(P, T, iters=8, trust=0.25, tol=1e-12):  # noqa: D401
    """Repeat LP steps, re-choosing the separating axes, until the side stops falling.

    Args:
        P (numpy.ndarray): (n, 2) centers.
        T (numpy.ndarray): (n,) fixed angles.
        iters (int): largest number of LP steps. Defaults to 8.
        trust (float): move limit per step. Defaults to 0.25.
        tol (float): smallest decrease that counts as progress. Defaults to 1e-12.

    Returns:
        tuple[numpy.ndarray, float] | None: (best centers, best side) or None if the first
            step failed.
    """
    best = None
    for _ in range(iters):
        out = lp_step(P, T, trust=trust)
        if out is None:
            break
        P, L = out
        if best is not None and L > best[1] - tol:
            if L < best[1]:
                best = (P, L)
            break
        best = (P, L)
    return best


def angle_classes(T, bin_deg=0.5):
    """Group squares by angle (folded into [-45, 45) degrees) in bins of bin_deg.

    Args:
        T (numpy.ndarray): (n,) angles, radians.
        bin_deg (float): bin width in degrees. Defaults to 0.5.

    Returns:
        list[numpy.ndarray]: index arrays, largest group first.
    """
    f = (np.degrees(T) + 45) % 90 - 45
    keys = np.round(f / bin_deg).astype(int)
    out = {}
    for k, i in zip(keys, range(len(T))):
        out.setdefault(int(k), []).append(i)
    return [np.array(v) for _, v in sorted(out.items(), key=lambda kv: -len(kv[1]))]


DELTAS = (2e-3, 5e-4, 1e-4, 2e-5)
BIN_DEG = 0.5
TRUST = 0.25


def polish(a, seconds=120.0, rng=None, log=None, deltas=DELTAS, bin_deg=BIN_DEG, trust=TRUST,
           single_upright=False):
    """Translation LP, then class-wise and single-square angle trials, within a time limit.

    For each turn size in deltas (largest first), every angle group, then every tilted
    square (plus, with single_upright, every upright square within 1.6 of a tilted one), is
    turned by +delta and -delta; a turn is kept if the LP side gets smaller.

    Args:
        a (numpy.ndarray): (n, 3) x, y, angle.
        seconds (float): time limit. Defaults to 120.0.
        rng (numpy.random.Generator | None): random order of single squares. Defaults to None (seed 0).
        log (Callable[[str], None] | None): progress output. Defaults to None.
        deltas (tuple[float, ...]): turn sizes in radians. Defaults to DELTAS
            (2e-3, 5e-4, 1e-4, 2e-5).
        bin_deg (float): angle group width, degrees. Defaults to BIN_DEG (0.5).
        trust (float): LP move limit. Defaults to TRUST (0.25).
        single_upright (bool): also turn uprights next to tilted squares. Defaults to False.

    Returns:
        tuple[numpy.ndarray, float]: (best (n, 3) array, its side); (a, inf) if the first LP failed.
    """
    rng = rng or np.random.default_rng(0)
    t_end = time.time() + seconds
    P, T = a[:, :2].copy(), a[:, 2].copy()
    first = lp_solve(P, T, trust=trust)
    if first is None:
        return a, math.inf
    P, L = first
    if log:
        log(f'    translation LP: side {L:.10f}')
    for stage in ('classes', 'single'):
        for delta in deltas:
            improved = True
            while improved and time.time() < t_end:
                improved = False
                if stage == 'classes':
                    groups = angle_classes(T, bin_deg)
                else:
                    tilted = np.abs((np.degrees(T) + 45) % 90 - 45) > 1e-4
                    pick = tilted.copy()
                    if single_upright and tilted.any():
                        # upright squares within 1.6 of a tilted one (the band's neighbors)
                        tree = cKDTree(P[tilted])
                        d, _ = tree.query(P, k=1)
                        pick |= d < 1.6
                    groups = [np.array([i]) for i in rng.permutation(np.where(pick)[0])]
                for g in groups:
                    if time.time() >= t_end:
                        break
                    for sgn in (1, -1):
                        T2 = T.copy()
                        T2[g] += sgn * delta
                        out = lp_solve(P, T2, iters=4, trust=trust)
                        if out is not None and out[1] < L - 1e-12:
                            P, L, T = out[0], out[1], T2
                            improved = True
                            break
            if log:
                log(f'    {stage} delta {delta:g}: side {L:.10f}')
            if time.time() >= t_end:
                break
    return np.column_stack([P, T]), L


def polish_worker(args):
    """Process-pool entry for polish-angles.

    Args:
        args (tuple): (n: int, a: array (n, 3), seconds: float, seed: int[, margin: float
            or None[, options: dict]]). options may hold deltas, bin_deg, trust and
            single_upright. A margin sets the module-wide pair gap MARGIN in this worker.

    Returns:
        tuple[int, numpy.ndarray, float, list[str]]: (n, best array, side, log lines).
    """
    global MARGIN
    n, a, seconds, seed = args[:4]
    if os.environ.get('SQUAREPAK_TEST_WORKER_SLEEP'):   # test hook: a long-running job (tests of Ctrl+C)
        time.sleep(float(os.environ['SQUAREPAK_TEST_WORKER_SLEEP']))
    if len(args) > 4 and args[4] is not None:
        MARGIN = float(args[4])
    opts = dict(args[5]) if len(args) > 5 and args[5] else {}
    if os.environ.get('SQUAREPAK_TEST_CRASH_N') == str(n):    # test hook: simulate a dying worker
        os._exit(1)
    if os.environ.get('SQUAREPAK_TEST_HANG_N') == str(n):     # test hook: simulate a hung LP
        time.sleep(10 ** 6)
    lines = []
    out, L = polish(np.asarray(a, float), seconds=seconds, rng=np.random.default_rng(seed),
                    log=lines.append, **opts)
    return n, out, L, lines
