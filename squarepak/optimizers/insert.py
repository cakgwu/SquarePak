"""V2.20 search-insert: grow a packing by one square at a fixed side.

Every other search in SquarePak starts from a packing of n and shrinks its side.
For the puzzles still at the plain grid (side m = ceil(sqrt(n))) there is nothing
to shrink. search-insert works the other way round, band by band:

  1. In the band of side m (n from (m-1)^2 + 1 to m^2 - 1), the frontier N is the
     largest n whose saved side is below m. Its packing is the parent.
  2. Target n = N + 1 at a fixed side L_t = (current side of n) - --gap, just under m.
     Skip n if the Karakus (2026) lower bound
         s(n) >= 1/2 + sqrt(n - floor(sqrt n) + 1/4)
     says side L_t is impossible.
  3. Make a batch of copies of the parent in an L_t box (either spread evenly or
     left in its corner) with one extra square dropped into one of the emptiest
     spots, some with the neighbors of that spot shaken loose.
  4. Relax the batch at side L_t (GPU Adam, or the CPU only with --backend cpu),
     then polish the lowest-energy copies in float64 on the CPU workers
     (squeeze.solve_at, inflated squares) and check them with the exact validator.
  5. If a copy fits: n is now below the grid. Squeeze its side down for a while,
     save it (--apply), make it the parent and try N + 2, and so on up the band.

--watch shows the parent on the left and, on the right, the copy currently
closest to fitting, with the new square in orange, while the relax runs.
"""
from __future__ import annotations

import csv
import math
import os
import time
from concurrent.futures import (
    CancelledError,
    TimeoutError as FuturesTimeout,
)
from concurrent.futures.process import BrokenProcessPool
from pathlib import Path

import numpy as np
from scipy.spatial import cKDTree

from squarepak.geometry.core import enclosing_side
from squarepak.importers import csv_import
from squarepak.interrupt import make_pool, wait_result
from squarepak.optimizers.basin_core import perturb, polish_worker
from squarepak.optimizers.lp_polish import lp_solve, polish
from squarepak.optimizers.polish_run import _kill
from squarepak.optimizers.squeeze import (
    PAIR_RADIUS,
    _bbox,
    _fit_into,
    _pairs,
    energy_grad,
    from_arrays,
    squeeze,
    to_arrays,
)
from squarepak.packing.grid import grid
from squarepak.portfolio.store import load_portfolio, save_best
from squarepak.skiplist import apply_skip
from squarepak.spinner import detail as spin_detail, status as spin_status
from squarepak.validation.checks import validate
from squarepak.visualization.live import LiveView

EPS = 2e-7
QUARTER = math.pi / 4


# --------------------------------------------------------------------------- bounds and targets

def karakus_bound(n: int) -> float:
    """Lower bound on the side s(n) for non-square n >= 8 (Karakus 2026): 1/2 + sqrt(n - floor(sqrt(n)) + 1/4).

    Args:
        n (int): puzzle size.

    Returns:
        float: the bound; sqrt(n) for perfect squares and n < 8.
    """
    r = math.isqrt(n)
    if r * r == n or n < 8:
        return math.sqrt(n)
    return 0.5 + math.sqrt(n - r + 0.25)


def side_of(port, n: int) -> float:
    """Saved side of puzzle n, or the grid side if the portfolio has none.

    Args:
        port (dict[int, Packing]): portfolio by n.
        n (int): puzzle size.

    Returns:
        float: the side.
    """
    return enclosing_side(port[n]) if n in port else float(math.ceil(math.sqrt(n)))


def frontier(port, m: int) -> int:
    """Largest n in the band of side m (n from (m-1)^2 to m^2 - 1) whose saved side is below m.

    Args:
        port (dict[int, Packing]): portfolio by n.
        m (int): band (whole-number side).

    Returns:
        int: that n, or (m-1)^2 if none in the band is below m.
    """
    lo, hi = (m - 1) ** 2, m * m - 1
    best = lo
    for n in range(lo + 1, hi + 1):
        if n in port and side_of(port, n) < m - 1e-9:
            best = n
    return best


def band_rows(port, bands, gap: float):
    """One row per band: frontier, parent side, next n, its target side and its room under the Karakus bound.

    Args:
        port (dict[int, Packing]): portfolio by n.
        bands (Iterable[int]): bands m.
        gap (float): the target side is the next n's current side minus this.

    Returns:
        list[dict]: keys m, frontier, parent_side, n, current, target, room (target minus the
            Karakus bound) and free (target^2 - n); bands with nothing left are skipped.
    """
    rows = []
    for m in bands:
        N = frontier(port, m)
        n = N + 1
        if n >= m * m or n > 1000:
            continue
        cur = side_of(port, n)
        Lt = cur - gap
        rows.append(dict(m=m, frontier=N, parent_side=side_of(port, N) if N > 1 else 1.0, n=n,
                         current=cur, target=Lt, room=Lt - karakus_bound(n),
                         free=Lt * Lt - n))
    return rows


def print_bands(rows) -> None:
    """Print the band table of search-insert --list.

    Args:
        rows (list[dict]): output of band_rows.

    Returns:
        None.
    """
    print(' band m | frontier N | parent side   | next n | target side   | room (Karakus) | free area')
    for r in rows:
        print(f'   {r["m"]:4d} | {r["frontier"]:10d} | {r["parent_side"]:13.9f} | {r["n"]:6d} | '
              f'{r["target"]:13.9f} | {r["room"]:14.4f} | {r["free"]:9.2f}')


def parse_bands(text: str) -> list[int]:
    """Parse a list of numbers with ranges: "24", "24,27" or "25-31" (and mixtures).

    Args:
        text (str): the list text.

    Returns:
        list[int]: the numbers in order given (ranges expanded).
    """
    out = []
    for part in str(text).split(','):
        part = part.strip()
        if not part:
            continue
        if '-' in part:
            a, b = part.split('-', 1)
            out.extend(range(int(a), int(b) + 1))
        else:
            out.append(int(part))
    return out


# --------------------------------------------------------------------------- building trial copies

def empty_spots(a: np.ndarray, L: float, count: int, res: float = 0.1) -> list[tuple[np.ndarray, float]]:
    """The emptiest points of the [0, L]^2 box (far from every center), at least 1 apart.

    Args:
        a (numpy.ndarray): (n, 3) packing.
        L (float): box side.
        count (int): how many points.
        res (float): grid resolution. Defaults to 0.1.

    Returns:
        list[tuple[numpy.ndarray, float]]: (point, distance to the nearest center), emptiest first.
    """
    g = np.arange(0.5, L - 0.5 + 1e-9, res)
    if len(g) == 0:
        g = np.array([L / 2])
    gx, gy = np.meshgrid(g, g)
    pts = np.column_stack([gx.ravel(), gy.ravel()])
    dist, _ = cKDTree(a[:, :2]).query(pts)
    out: list[tuple[np.ndarray, float]] = []
    for k in np.argsort(-dist):
        q = pts[k]
        if all(np.hypot(*(q - o)) >= 1.0 for o, _ in out):
            out.append((q, float(dist[k])))
        if len(out) >= count:
            break
    return out


def _placed(parent: np.ndarray, L: float, mode: str) -> np.ndarray:
    """The parent inside an L box: spread evenly (scaled about the center) or left in its corner.

    Args:
        parent (numpy.ndarray): (n, 3) packing.
        L (float): box side.
        mode (str): "spread" or anything else (corner).

    Returns:
        numpy.ndarray: the placed copy.
    """
    if mode == 'spread':
        return _fit_into(parent, L)
    b = parent.copy()
    xmin, ymin, _, _ = _bbox(b)
    b[:, 0] -= xmin
    b[:, 1] -= ymin
    return b


def make_insert_batch(parent: np.ndarray, L: float, B: int, rng, shake_radius=(1.5, 3.5),
                      shake_strength: float = 0.08, shake_share: float = 0.5,
                      spread_share: float = 0.6) -> tuple[np.ndarray, list[str]]:
    """B copies of parent + 1 square at side L. The new square is always the last row.

    Args:
        parent (numpy.ndarray): (n - 1, 3) parent packing.
        L (float): box side.
        B (int): number of copies.
        rng (numpy.random.Generator): random source.
        shake_radius (tuple[float, float]): (min, max) radius of the local shake around the
            new square. Defaults to (1.5, 3.5).
        shake_strength (float): standard deviation of the shake (positions and angles).
            Defaults to 0.08.
        shake_share (float): share of copies that get the shake. Defaults to 0.5.
        spread_share (float): share of copies with the parent spread over the box (the rest
            stay in a corner). Defaults to 0.6.

    Returns:
        tuple[numpy.ndarray, list[str]]: ((B, n, 3) copies, a description per copy).
    """
    n1 = len(parent) + 1
    bases = {m: _placed(parent, L, m) for m in ('spread', 'corner')}
    spots = {m: empty_spots(bases[m], L, max(8, B // 2)) for m in bases}
    Zs = np.empty((B, n1, 3))
    names = []
    for k in range(B):
        mode = 'spread' if rng.random() < spread_share else 'corner'
        base, sp = bases[mode], spots[mode]
        # Prefer the emptiest spots, but keep some variety.
        w = np.array([d for _, d in sp]) ** 4
        q, _ = sp[int(rng.choice(len(sp), p=w / w.sum()))]
        q = q + rng.normal(0, 0.05, 2)
        near = cKDTree(base[:, :2]).query(q)[1]
        r = rng.random()
        ang = 0.0 if r < 0.35 else (QUARTER if r < 0.5 else
                                   (base[near, 2] if r < 0.75 else rng.uniform(-QUARTER, QUARTER)))
        a = np.vstack([base, [q[0], q[1], ang]])
        tag = [mode]
        if rng.random() < shake_share:
            # Shake the neighbors of the spot loose so the relax can reorganize them.
            d = np.hypot(a[:-1, 0] - q[0], a[:-1, 1] - q[1])
            idx = np.nonzero(d < rng.uniform(shake_radius[0], shake_radius[1]))[0]
            a[idx, :2] += rng.normal(0, shake_strength, (len(idx), 2))
            a[idx, 2] += rng.normal(0, shake_strength, len(idx))
            tag.append('shake')
        if rng.random() < 0.2:
            body, mv = perturb(a[:-1], rng, moves=('jitter', 'region', 'rotate_block'))
            a[:-1] = body
            tag.append(mv)
        a[:, 0] = np.clip(a[:, 0], 0.5, L - 0.5)
        a[:, 1] = np.clip(a[:, 1], 0.5, L - 0.5)
        Zs[k] = a
        names.append('+'.join(tag))
    return Zs, names


# --------------------------------------------------------------------------- CPU relax (worker processes)

def cpu_relax_worker(args):
    """The GPU relax (Adam, cosine learning rate, penalty energy) on one copy, in float64 on a CPU worker.

    Args:
        args (tuple): (array (n, 3), L: float box side, h0: float half side, steps: int[,
            lr0: float = 0.02[, lr_min: float = 2e-5[, refresh: int = 250]]]).

    Returns:
        tuple[numpy.ndarray, float]: (relaxed (n, 3) array, final energy).
    """
    a, L, h0, steps = args[:4]
    lr0, lr_min, refresh = (tuple(args[4:7]) + (0.02, 2e-5, 250)[len(args[4:7]):])
    a = np.asarray(a, float)
    n = len(a)
    z = a.T.ravel().copy()
    m = np.zeros_like(z)
    v = np.zeros_like(z)
    b1, b2 = 0.9, 0.999
    pairs = _pairs(a, PAIR_RADIUS)
    e = math.inf
    for k in range(steps):
        if k and k % refresh == 0:
            pairs = _pairs(z.reshape(3, n).T, PAIR_RADIUS)
        e, g = energy_grad(z, n, L, pairs, h0)
        if e < 1e-20:
            break
        lr = lr_min + 0.5 * (lr0 - lr_min) * (1 + math.cos(math.pi * k / steps))
        m = b1 * m + (1 - b1) * g
        v = b2 * v + (1 - b2) * g * g
        mh = m / (1 - b1 ** (k + 1))
        vh = v / (1 - b2 ** (k + 1))
        z = z - lr * mh / (np.sqrt(vh) + 1e-12)
    a = z.reshape(3, n).T.copy()
    e, _ = energy_grad(z, n, L, _pairs(a, PAIR_RADIUS), h0)
    return a, e



def staged_relax(relaxer, Zs, L_t, h0, steps, lr0, lr_min, loosen=0.0, **kw):
    """Relax with optional loosen-then-squeeze (V2.25, after Chris Deotte's L-cut notebook).

    With loosen > 0, relax first in a box loosen larger (overlaps from a cut or a removed
    square slide past each other instead of jamming), then at L_t + loosen / 5, then at the
    target L_t; the steps are split 1/4, 1/4, 1/2.

    Args:
        relaxer (Relaxer | CpuRelaxer): the relaxer.
        Zs (numpy.ndarray): (B, n, 3) copies.
        L_t (float | numpy.ndarray): target side (one, or one per copy).
        h0 (float): half side of the squares.
        steps (int): total Adam steps.
        lr0 (float): starting learning rate.
        lr_min (float): final learning rate.
        loosen (float): extra box size of the first stage; 0 = a plain relax. Defaults to 0.0.
        **kw: passed to the final relaxer.relax call (callback, every).

    Returns:
        tuple[numpy.ndarray, numpy.ndarray]: as relaxer.relax: (copies, energy per copy).
    """
    if not loosen or loosen <= 0:
        return relaxer.relax(Zs, L_t, h0, steps=steps, lr0=lr0, lr_min=lr_min, **kw)
    s1 = max(1, steps // 4)
    Z, _ = relaxer.relax(Zs, np.asarray(L_t) + loosen, h0, steps=s1, lr0=lr0, lr_min=lr0 * 0.1)
    Z, _ = relaxer.relax(Z, np.asarray(L_t) + loosen / 5, h0, steps=s1, lr0=lr0 * 0.5, lr_min=lr0 * 0.01)
    return relaxer.relax(Z, L_t, h0, steps=max(1, steps - 2 * s1), lr0=lr0 * 0.25, lr_min=lr_min, **kw)

# --------------------------------------------------------------------------- worker pool with time limits (V2.20.8)

class Workers:
    """The CPU worker pool, replaceable: a job that runs past its time limit (a hung HiGHS LP does not stop by itself) is stopped by killing the workers and starting fresh ones.

    Use as a context manager: ``with Workers(15) as pool: ...``.

    Attributes:
        k (int): number of worker processes.
        pool (ProcessPoolExecutor): the current pool.
        resets (int): how many times the pool was restarted.
    """

    def __init__(self, k: int):
        """Start the pool.

        Args:
            k (int): number of worker processes (at least 1).
        """
        self.k = max(1, int(k))
        self.pool = make_pool(self.k)
        self.resets = 0

    def submit(self, fn, arg):
        """Submit one job.

        Args:
            fn (Callable): a picklable function.
            arg: its single argument.

        Returns:
            concurrent.futures.Future: the job's future.
        """
        return self.pool.submit(fn, arg)

    def reset(self):
        """Kill all workers and start a fresh pool.

        Returns:
            None.
        """
        _kill(self.pool)
        self.pool = make_pool(self.k)
        self.resets += 1

    def close(self):
        """Kill all workers.

        Returns:
            None.
        """
        _kill(self.pool)

    def __enter__(self):
        """Enter the context.

        Returns:
            Workers: self.
        """
        return self

    def __exit__(self, *exc):
        """Close the pool on leaving the context.

        Args:
            *exc: exception details (ignored).

        Returns:
            bool: False (exceptions are not suppressed).
        """
        self.close()
        return False


def gather(workers: Workers, futs, limit: float | None, log, label: str):
    """Collect job results in order, with a time limit per job.

    A job that failed, was stopped, or ran past limit seconds (counted from when its result
    is awaited) gives None. If any job ran over, the workers are restarted once and the rest
    of that batch is dropped.

    Args:
        workers (Workers): the pool.
        futs (list[Future]): the submitted jobs.
        limit (float | None): seconds per job, or None for no limit.
        log (Callable[[str], None]): output function for the restart message.
        label (str): what the jobs are, for the message.

    Returns:
        tuple[list, bool]: (results, True if the workers were restarted).
    """
    out, stopped = [], False
    spin_detail(f'{label}: {len(futs)} CPU job(s)')
    for f in futs:
        if stopped:
            out.append(None)
            continue
        try:
            out.append(wait_result(f, limit))
        except FuturesTimeout:
            out.append(None)
            stopped = True
        except (BrokenProcessPool, CancelledError):
            out.append(None)
            stopped = True
        except Exception:
            out.append(None)
    if stopped:
        log(f'  {label}: a worker job ran past {limit:.0f} s (or its worker died); stopped the workers, '
            f'dropped the rest of this batch and carried on with fresh workers')
        workers.reset()
    return out, stopped


# --------------------------------------------------------------------------- LP finish (V2.20.2)

def lp_finish_worker(args):
    """Fixed-angle LP finish (as in polish-angles) on a nearly fitting copy.

    With every angle fixed and one separating axis per nearby pair, the smallest side over
    all center positions is a linear program, so a leftover overlap of 1e-5 is removed
    exactly instead of by a slowly converging penalty.

    Args:
        args (tuple): (array (n, 3), cap: float, accept only sides below this).

    Returns:
        tuple[numpy.ndarray | None, float, numpy.ndarray | None]: (the LP arrangement if its
            side is below cap, else None; the LP side, inf if the LP failed; the LP
            arrangement either way, or None), so the log can show how close it came and the
            near-miss can be kept (V2.20.5).
    """
    a, cap = args
    if os.environ.get('SQUAREPAK_TEST_INSERT_HANG') == '1':     # test hook: simulate a hung LP
        time.sleep(10 ** 6)
    a = np.asarray(a, float)
    try:
        out = lp_solve(a[:, :2].copy(), a[:, 2].copy(), iters=12)
    except Exception:
        return None, math.inf, None
    if out is None:
        return None, math.inf, None
    P, L = out
    b = _origin(np.column_stack([P, a[:, 2]]))
    return (b if L < cap else None), float(L), b


def lp_turn_worker(args):
    """LP finish with angle turns (V2.20.4): polish-angles' polish() on one near-fit copy.

    The translation LP, then turning whole angle classes and then single tilted squares by
    2e-3 ... 2e-5 rad, keeping any turn that lowers the LP side.

    Args:
        args (tuple): (array (n, 3), cap: float, seconds: float, seed: int).

    Returns:
        tuple[numpy.ndarray | None, float, numpy.ndarray | None]: (the LP arrangement if its
            side is below cap, else None; the LP side, inf if the LP failed; the LP
            arrangement either way, or None), so the log can show how close it came and the
            near-miss can be kept (V2.20.5).
    """
    a, cap, seconds, seed = args
    a = np.asarray(a, float)
    try:
        b, L = polish(a, seconds=seconds, rng=np.random.default_rng(seed))
    except Exception:
        return None, math.inf, None
    if not math.isfinite(L):
        return None, math.inf, None
    b = _origin(np.asarray(b, float).copy())
    return (b if L < cap else None), float(L), b


def _origin(b: np.ndarray) -> np.ndarray:
    """Shift an array packing in place so its bounding box starts at (0, 0).

    Args:
        b (numpy.ndarray): (n, 3) packing (modified).

    Returns:
        numpy.ndarray: b.
    """
    xmin, ymin, _, _ = _bbox(b)
    b[:, 0] -= xmin
    b[:, 1] -= ymin
    return b


# --------------------------------------------------------------------------- near-misses (V2.20.5)

def near_path(folder: str, n: int) -> Path:
    """File of the saved near-miss for n.

    Args:
        folder (str): near-miss folder.
        n (int): puzzle size.

    Returns:
        Path: <folder>/n<n>.npz.
    """
    return Path(folder) / f'n{n}.npz'


def load_near(folder: str | None, n: int):
    """The saved near-miss for n.

    Args:
        folder (str | None): near-miss folder (None: no near-misses).
        n (int): puzzle size.

    Returns:
        tuple[numpy.ndarray, float] | None: ((n, 3) arrangement, its LP side), or None if
            missing, unreadable or of the wrong size.
    """
    if not folder:
        return None
    f = near_path(folder, n)
    if not f.exists():
        return None
    try:
        z = np.load(f, allow_pickle=False)
        a = np.asarray(z['a'], float)
        if a.shape != (n, 3):
            return None
        return a, float(z['side'])
    except Exception:
        return None


def save_near(folder: str, n: int, a: np.ndarray, side: float, current: float, note: str = '',
              log=print) -> None:
    """Keep the closest arrangement found so far for n, then rebuild near_miss.csv.

    Saves n<n>.npz (all n squares, LP side just above the current side). The .npz files hold
    everything the table shows, so if the table is locked (open in Excel) the rebuild is
    skipped with a warning and nothing is lost: the next successful write, or
    `search-insert --near-table`, rebuilds it in full (V2.20.6).

    Args:
        folder (str): near-miss folder (created if missing).
        n (int): puzzle size.
        a (numpy.ndarray): (n, 3) arrangement.
        side (float): its LP side.
        current (float): your side when it was found.
        note (str): how it was found. Defaults to "".
        log (Callable[[str], None]): output function. Defaults to print.

    Returns:
        None.
    """
    d = Path(folder)
    d.mkdir(parents=True, exist_ok=True)
    lines = line_block(a)
    np.savez(near_path(folder, n), a=np.asarray(a, float), side=float(side), current=float(current),
             note=str(note), updated=time.strftime('%Y-%m-%d %H:%M:%S'),
             line=f'{lines[1]} upright squares on one {lines[0]} line' if lines[1] else '')
    write_near_table(folder, log=log)


NEAR_FIELDS = ['n', 'near_side', 'current_side', 'above_current', 'side_when_found', 'upright_line',
               'updated', 'note']


def near_rows(folder: str, current: dict | None = None) -> list[dict]:
    """One row per saved near-miss.

    Args:
        folder (str): near-miss folder.
        current (dict[int, float] | None): {n: side} to compare against now (V2.20.10: the
            portfolio or a submission file); otherwise the side saved when the near-miss was
            found. Defaults to None.

    Returns:
        list[dict]: keys n, near_side, current_side, above_current, side_when_found,
            upright_line, updated and note (unreadable files skipped).
    """
    rows = []
    for f in sorted(Path(folder).glob('n*.npz'), key=lambda f: int(f.stem[1:]) if f.stem[1:].isdigit() else 0):
        if not f.stem[1:].isdigit():
            continue
        try:
            z = np.load(f, allow_pickle=False)
            side, found_at = float(z['side']), float(z['current'])
            nn = int(f.stem[1:])
            cur = float(current[nn]) if current and nn in current else found_at
            line = str(z['line']) if 'line' in z.files else ''
            if not line:
                k = line_block(np.asarray(z['a'], float))
                line = f'{k[1]} upright squares on one {k[0]} line' if k[1] else ''
            rows.append(dict(n=int(f.stem[1:]), near_side=f'{side:.12f}', current_side=f'{cur:.12f}',
                             above_current=f'{side - cur:.3e}', side_when_found=f'{found_at:.12f}',
                             upright_line=line,
                             updated=str(z['updated']) if 'updated' in z.files else '',
                             note=str(z['note']) if 'note' in z.files else ''))
        except Exception:
            continue
    return rows


_warned_locked = set()


def write_near_table(folder: str, log=print, current: dict | None = None) -> bool:
    """Write near_miss.csv from the .npz files (via a temporary file).

    Args:
        folder (str): near-miss folder (nothing is written if it does not exist).
        log (Callable[[str], None]): output function. Defaults to print.
        current (dict[int, float] | None): sides to compare against (see near_rows). Defaults to None.

    Returns:
        bool: True if written; False (with one warning per folder) if the file is locked.
    """
    table = Path(folder) / 'near_miss.csv'
    if not Path(folder).is_dir():
        return True                                  # nothing saved yet: no table to write
    rows = near_rows(folder, current)
    tmp = table.with_suffix('.csv.tmp')
    try:
        with tmp.open('w', newline='', encoding='utf-8') as fh:
            w = csv.DictWriter(fh, fieldnames=NEAR_FIELDS)
            w.writeheader()
            w.writerows(rows)
        for attempt in range(5):
            try:
                tmp.replace(table)
                return True
            except PermissionError:
                time.sleep(0.2)
        raise PermissionError(str(table))
    except (PermissionError, OSError) as e:
        try:
            tmp.unlink()
        except OSError:
            pass
        if str(table) not in _warned_locked:
            _warned_locked.add(str(table))
            log(f'  WARNING: could not write {table} ({e.__class__.__name__}); is it open in Excel? '
                f'The near-misses are still saved as .npz files; the table is rebuilt at the next write '
                f'once the file is closed, or with search-insert --near-table.')
        return False


def line_block(a: np.ndarray, tol_deg: float = 1e-3):
    """Largest number of upright squares crossed by one horizontal or vertical line.

    Upright squares crossed by the same horizontal line cannot overlap, so their widths add
    up: k of them force a side of at least k whatever the other squares do.

    Args:
        a (numpy.ndarray): (n, 3) packing.
        tol_deg (float): squares within this many degrees of upright count as upright.
            Defaults to 1e-3.

    Returns:
        tuple[str, int, float]: (direction "horizontal" or "vertical", k, line position).
    """
    a = np.asarray(a, float)
    up = np.abs((np.degrees(a[:, 2]) + 45) % 90 - 45) < tol_deg
    best = ('', 0, 0.0)
    for name, col in (('horizontal', 1), ('vertical', 0)):
        c = np.sort(a[up, col])
        if len(c) == 0:
            continue
        # a line at y crosses every upright square with |y_i - y| < 0.5, so the centers in a window of
        # width just under 1 that starts at a center are all crossed by one line
        cnt = np.searchsorted(c, c + 1.0 - 2e-9, side='left') - np.arange(len(c))
        k = int(cnt.max())
        if k > best[1]:
            i = int(cnt.argmax())
            best = (name, k, float(c[i] + 0.5))
    return best


def near_batch(near: np.ndarray, L: float, B: int, rng, jitter: float) -> tuple[np.ndarray, list[str]]:
    """B copies of the saved near-miss, scaled into the L box (tiny overlaps) and jittered; half also get a local shake around a random point.

    Args:
        near (numpy.ndarray): (n, 3) near-miss.
        L (float): box side.
        B (int): number of copies.
        rng (numpy.random.Generator): random source.
        jitter (float): standard deviation of the jitter.

    Returns:
        tuple[numpy.ndarray, list[str]]: ((B, n, 3) copies, a description per copy).
    """
    base = _fit_into(near, L)
    Zs = np.repeat(base[None], B, axis=0)
    names = []
    for k in range(B):
        a = Zs[k]
        a[:, :2] += rng.normal(0, jitter, (len(a), 2))
        a[:, 2] += rng.normal(0, jitter / 5, len(a))
        tag = 'near'
        if rng.random() < 0.5:
            q = a[rng.integers(len(a)), :2]
            d = np.hypot(a[:, 0] - q[0], a[:, 1] - q[1])
            idx = np.nonzero(d < rng.uniform(1.5, 4.0))[0]
            a[idx, :2] += rng.normal(0, 10 * jitter, (len(idx), 2))
            a[idx, 2] += rng.normal(0, 2 * jitter, len(idx))
            tag = 'near+shake'
        a[:, 0] = np.clip(a[:, 0], 0.5, L - 0.5)
        a[:, 1] = np.clip(a[:, 1], 0.5, L - 0.5)
        names.append(tag)
    return Zs, names


# --------------------------------------------------------------------------- tunable settings (V2.20.1)

def batch_opts(args) -> dict:
    """make_insert_batch options from the command line, with defaults.

    Args:
        args (argparse.Namespace): may hold shake_radius ("min,max"), shake_strength,
            shake_share and spread_share.

    Returns:
        dict: keyword arguments for make_insert_batch.
    """
    r = str(getattr(args, 'shake_radius', None) or '1.5,3.5').split(',')
    lo, hi = float(r[0]), float(r[-1])
    return dict(shake_radius=(min(lo, hi), max(lo, hi)),
                shake_strength=float(0.08 if getattr(args, 'shake_strength', None) is None else args.shake_strength),
                shake_share=float(0.5 if getattr(args, 'shake_share', None) is None else args.shake_share),
                spread_share=float(0.6 if getattr(args, 'spread_share', None) is None else args.spread_share))


def lr_start(args) -> float:
    """Starting learning rate from --lr-start (default 0.02).

    Args:
        args (argparse.Namespace): the options.

    Returns:
        float: the rate.
    """
    return float(getattr(args, 'lr_start', None) or 0.02)


def lr_end(args) -> float:
    """Final learning rate from --lr-end (default 2e-5).

    Args:
        args (argparse.Namespace): the options.

    Returns:
        float: the rate.
    """
    return float(getattr(args, 'lr_end', None) or 2e-5)


# --------------------------------------------------------------------------- one target

def _valid(sol: np.ndarray, source: str):
    """Validate an (n, 3) array strictly.

    Args:
        sol (numpy.ndarray): the arrangement.
        source (str): provenance label.

    Returns:
        tuple[Packing | None, float]: (packing, side) if valid, else (None, inf).
    """
    p = from_arrays(sol, source)
    v = validate(p, tolerance=0.0)
    return (p, v.side) if v.valid else (None, math.inf)


def try_insert(n: int, parent: np.ndarray, L_t: float, args, pool, relaxer, rng, log=print,
               viewer=None, header: str = '', accept_below: float | None = None):
    """Search for a packing of n = len(parent) + 1 squares at side L_t within --minutes.

    Each round builds copies (the parent plus one square, or the saved near-miss), relaxes
    them, polishes the best and finishes them with the exact LP (optionally with angle
    turns). A copy counts as a fit if its exact side is below accept_below.

    Args:
        n (int): puzzle size.
        parent (numpy.ndarray): (n - 1, 3) parent packing.
        L_t (float): target side.
        args (argparse.Namespace): minutes, batch, steps, polish, lp_finish, lp_turn,
            lp_turn_seconds, lp_turn_within, near_dir, no_near, near_share, near_jitter,
            job_limit, loosen, watch, watch_steps, frames_steps and log_every.
        pool (Workers): CPU workers.
        relaxer (Relaxer | None): GPU relaxer, or None for the CPU backend.
        rng (numpy.random.Generator): random source.
        log (Callable[[str], None]): output function. Defaults to print.
        viewer (LiveView | None): live picture, or None. Defaults to None.
        header (str): text put in front of the picture headings. Defaults to "".
        accept_below (float | None): side to beat (the current side of n); L_t + 1e-12 if
            not given. Defaults to None.

    Returns:
        tuple: (packing, side, move description, rounds, best LP side seen) for a fit, or
            (None, inf, "", rounds, best LP side seen).
    """
    cap = (L_t + 1e-12) if accept_below is None else accept_below - 1e-9
    lp_k = int(getattr(args, 'lp_finish', 0) or 0)
    best_lp = math.inf
    turn_k = int(getattr(args, 'lp_turn', 0) or 0)
    turn_s = float(getattr(args, 'lp_turn_seconds', 60.0) or 60.0)
    turn_within = float(getattr(args, 'lp_turn_within', 1e-4) or 1e-4)
    best_turn = math.inf
    job_limit = float(getattr(args, 'job_limit', 180.0) or 180.0)
    near_dir = getattr(args, 'near_dir', None)
    use_near = bool(near_dir) and not getattr(args, 'no_near', False)
    near_share = float(getattr(args, 'near_share', 0.5) if getattr(args, 'near_share', None) is not None else 0.5)
    near_jitter = float(getattr(args, 'near_jitter', 1e-3) or 1e-3)
    cur_side = (cap + 1e-9) if accept_below is not None else L_t
    stored = load_near(near_dir, n)
    near = stored if use_near else None
    if near is not None:
        log(f'  n={n}: starting from the saved near-miss, side {near[1]:.9f} '
            f'({near[1] - cur_side:+.2e} from the current side); {near_share:.0%} of each batch built from it')

    def keep_near(arr, side, how):
        """Save an arrangement as the near-miss for n if it is the closest so far (fits are saved as packings instead).

        Args:
            arr (numpy.ndarray | None): the LP arrangement.
            side (float): its LP side.
            how (str): how it was made.

        Returns:
            None.
        """
        nonlocal near, stored
        if not near_dir or arr is None or not math.isfinite(side) or side < cap:
            return          # fits are saved as packings, not near-misses
        if stored is None or side < stored[1] - 1e-13:
            stored = (np.asarray(arr, float), float(side))
            save_near(near_dir, n, arr, side, cur_side, how, log=log)
            if use_near:
                near = stored
    t_end = time.time() + args.minutes * 60
    rounds = tried = 0
    best_E = math.inf
    parent_side = max(_bbox(parent)[2] - _bbox(parent)[0], _bbox(parent)[3] - _bbox(parent)[1])
    left_title = f'parent: n={n - 1}, side {parent_side:.9f}'
    while time.time() < t_end:
        rounds += 1
        if relaxer is not None:
            Zs, names = make_insert_batch(parent, L_t, args.batch, rng, **batch_opts(args))
            if near is not None and near_share > 0:
                k = int(round(args.batch * min(1.0, near_share)))
                if k:
                    Zs[:k], names[:k] = near_batch(near[0], L_t, k, rng, near_jitter)
            cb = None
            if viewer is not None:
                def cb(step, Z, E, _r=rounds):
                    """Relax callback for --watch: draw the lowest-energy copy.

                    Args:
                        step (int): Adam step.
                        Z (numpy.ndarray): (B, n, 3) current copies.
                        E (numpy.ndarray): (B,) energies.
                        _r (int): round number (bound when the callback is made).

                    Returns:
                        None.
                    """
                    k = int(np.argmin(E))
                    viewer.update(n, _r, parent, parent_side, Z[k], L_t, names[k], 0.0, force=True,
                                  highlight=[n - 1], left_title=left_title,
                                  heading=f'{header}adding square {n} at side {L_t:.6f}  '
                                          f'(round {_r}, Adam step {step}, best copy energy {E[k]:.2e})',
                                  note=f'closest copy, moves: {names[k]}\n'
                                       f'orange: the new square; red: still overlapping')
            Z, E = staged_relax(relaxer, Zs, L_t, 0.5 * (1 + EPS), args.steps, lr_start(args), lr_end(args),
                                loosen=float(getattr(args, 'loosen', 0) or 0), callback=cb,
                                 every=(args.watch_steps if getattr(args, 'watch', False)
                                        else int(getattr(args, 'frames_steps', 1000) or 1000)))
            order = [k for k in np.argsort(E)[:args.polish] if np.isfinite(E[k])]
            cands = [(Z[k], names[k]) for k in order]
            best_E = min(best_E, float(E[order[0]])) if order else best_E
        else:
            Zs, names = make_insert_batch(parent, L_t, args.batch, rng, **batch_opts(args))
            if near is not None and near_share > 0:
                k = int(round(args.batch * min(1.0, near_share)))
                if k:
                    Zs[:k], names[:k] = near_batch(near[0], L_t, k, rng, near_jitter)
            fut = [pool.submit(cpu_relax_worker, (z, L_t, 0.5 * (1 + EPS), args.steps,
                                                  lr_start(args), lr_end(args))) for z in Zs]
            res, _ = gather(pool, fut, None, log, f'n={n}: round {rounds}: CPU relax')
            res = [r if r is not None else (z, math.inf) for r, z in zip(res, Zs)]
            E = np.array([e for _, e in res])
            order = [k for k in np.argsort(E)[:args.polish] if np.isfinite(E[k])]
            cands = [(res[k][0], names[k]) for k in order]
            best_E = min(best_E, float(E[order[0]])) if order else best_E
        if viewer is not None and cands:
            viewer.update(n, rounds, parent, parent_side, cands[0][0], L_t, cands[0][1], 0.0, force=True,
                          highlight=[n - 1], left_title=left_title,
                          heading=f'{header}adding square {n}: round {rounds}, float64 polish of '
                                  f'{len(cands)} copies',
                          note=f'lowest-energy copy after the relax, moves: {cands[0][1]}\norange: the new square; red: still overlapping')
        tried += len(cands)
        jobs = [pool.submit(polish_worker, (c, L_t, EPS)) for c, _ in cands]
        lp_jobs = [pool.submit(lp_finish_worker, (c, cap)) for c, _ in cands[:lp_k]]
        found = []
        sols, stopped = gather(pool, jobs, job_limit, log, f'n={n}: round {rounds}: float64 polish')
        for sol, (_, nm) in zip(sols, cands):
            if sol is not None:
                found.append((sol, nm))
        if stopped:
            lp_res = [None] * len(lp_jobs)               # those jobs died with the old workers
        else:
            lp_res, _ = gather(pool, lp_jobs, job_limit, log, f'n={n}: round {rounds}: LP finish')
        round_lp = math.inf
        near_c = []
        for r, (c, nm) in zip(lp_res, cands):
            arr, lside, full = r if r is not None else (None, math.inf, None)
            keep_near(full, lside, nm + '+LP')
            round_lp = min(round_lp, lside)
            if arr is not None:
                found.append((arr, nm + '+LP'))
            elif lside < cap + 1e-9 + turn_within:
                near_c.append((lside, c, nm))
        best_lp = min(best_lp, round_lp)
        if turn_k and (near_c or near is not None) and not found:
            # The closest copies get the angle turns of polish-angles; so does the saved near-miss itself.
            near_c.sort(key=lambda x: x[0])
            tj = [(pool.submit(lp_turn_worker, (c, cap, turn_s, int(rng.integers(1 << 30)))), nm)
                  for _, c, nm in near_c[:turn_k]]
            if near is not None:
                tj.append((pool.submit(lp_turn_worker, (near[0], cap, turn_s, int(rng.integers(1 << 30)))),
                           'saved near-miss'))
            t_res, _ = gather(pool, [f for f, _ in tj], turn_s + job_limit, log,
                              f'n={n}: round {rounds}: angle turns')
            for r, (_, nm) in zip(t_res, tj):
                arr, tside, full = r if r is not None else (None, math.inf, None)
                keep_near(full, tside, nm + '+LP+turns')
                best_turn = min(best_turn, tside)
                if arr is not None:
                    found.append((arr, nm + '+LP+turns'))
            log(f'  n={n}: round {rounds}: angle turns on {len(tj)} copies within {turn_within:g}: '
                f'best side {best_turn:.9f} ({best_turn - (cap + 1e-9):+.2e} from the current side)')
        for sol, nm in found:
            p, side = _valid(sol, f'insert-{n}|{nm}')
            if p is not None and side < cap:
                if viewer is not None:
                    viewer.update(n, rounds, parent, parent_side, to_arrays(p), side, nm, 0.0,
                                  improved=True, highlight=[n - 1], left_title=left_title,
                                  heading=f'{header}square {n} fits! side {side:.9f}',
                                  note=f'valid packing of {n} squares, side {side:.9f}')
                return p, side, nm, rounds, best_lp
        if rounds % args.log_every == 0:
            left = max(0.0, t_end - time.time())
            lp_txt = (f'; best LP side {best_lp:.9f} ({best_lp - (cap + 1e-9):+.2e} from the current side), '
                      f'this round {round_lp:.9f}' if lp_k and math.isfinite(best_lp) else
                      ('; LP found no side' if lp_k else ''))
            log(f'  n={n}: round {rounds}: no fit yet; {tried} copies polished; '
                f'lowest relaxed energy {best_E:.2e}{lp_txt}; {left / 60:.1f} min left')
    if stored is not None:
        d, k, pos = line_block(stored[0])
        msg = (f'  n={n}: saved near-miss side {stored[1]:.9f} ({stored[1] - cur_side:+.2e} from the current side)')
        if k >= math.ceil(cur_side - 1e-9):
            msg += (f'; it has {k} upright squares on one {d} line (at {pos:.4f}), which alone forces a side '
                    f'of at least {k}: it cannot fit below {k} unless that line is broken up')
        elif k:
            msg += f'; longest line of upright squares: {k} ({d})'
        log(msg)
    return None, math.inf, '', rounds, best_lp


# --------------------------------------------------------------------------- driver

def run(args) -> None:
    """Run search-insert: add one square at a time to grow each band, or work on given puzzles; dry run unless --apply.

    With --near-table only rebuilds near_miss.csv; with --list only prints the band table.

    Args:
        args (argparse.Namespace): portfolio, bands, n, list, near_table, near_against,
            near_dir, gap, max_adds, backend, precision, batch, steps, polish, minutes,
            workers, seed, shake and spread options, lp options, watch, watch_steps,
            watch_frames, frames, frames_steps, squeeze_seconds, loosen, log_every, output
            and apply.

    Returns:
        None.

    Raises:
        SystemExit: after --near-table or --list, or if nothing was chosen.
    """
    if getattr(args, 'near_table', False):
        folder = getattr(args, 'near_dir', None) or 'outputs/insert_near'
        against = getattr(args, 'near_against', None)
        if against:
            current = {n: enclosing_side(p) for n, p in csv_import.parse_csv(against).items()}
            src = against
        else:
            port0 = load_portfolio(args.portfolio)
            current = {n: side_of(port0, n) for n in range(1, 1001)}
            src = f'the portfolio {args.portfolio}'
        rows = near_rows(folder, current)
        ok = write_near_table(folder, current=current)
        moved = [r for r in rows if abs(float(r['current_side']) - float(r['side_when_found'])) > 1e-12]
        now_fit = [r for r in rows if float(r['near_side']) < float(r['current_side']) - 1e-12]
        print(f'{"wrote" if ok else "could not write"} {Path(folder) / "near_miss.csv"}: {len(rows)} near-misses '
              f'compared with {src}; {len(moved)} puzzle(s) have a different side than when their near-miss '
              f'was found' + (f'; {len(now_fit)} near-miss(es) are below the current side '
                              f'(the saved record got worse?)' if now_fit else ''))
        for r in moved[:20]:
            print(f'  n={r["n"]}: side when found {float(r["side_when_found"]):.9f}, now '
                  f'{float(r["current_side"]):.9f}; near-miss {float(r["near_side"]):.9f} '
                  f'({float(r["above_current"]):+.2e} from it)')
        raise SystemExit(0 if ok else 1)
    port = load_portfolio(args.portfolio)
    if args.n:
        targets = [('n', int(x)) for x in parse_bands(args.n)]
    else:
        bands = parse_bands(args.bands) if args.bands else list(range(32, 12, -1))
        rows = band_rows(port, bands, args.gap)
        if args.list:
            print_bands(rows)
            raise SystemExit(0)
        targets = [('band', r['m']) for r in rows]
    targets = apply_skip(targets, args, key=lambda t: t[1] if t[0] == 'n' else None)   # bands are not filtered
    if not targets:
        raise SystemExit('Nothing to search: give --bands (e.g. 25-31) or --n')

    relaxer = None
    if args.backend == 'gpu':
        # Lazy import: basin_tf loads TensorFlow (optional, slow); only GPU runs need it.
        from squarepak.optimizers.basin_tf import relaxer_for, setup_gpu
        if not setup_gpu():
            print('WARNING: TensorFlow sees no GPU; the gpu backend will run on the CPU (slow). '
                  'Use --backend cpu, or check search-basin --self-test.', flush=True)
        relaxer = relaxer_for(int(getattr(args, 'precision', 32) or 32))
    bits = int(getattr(args, 'precision', 32) or 32) if args.backend == 'gpu' else 64
    print(f'search-insert: {len(targets)} target(s); gap {args.gap:g}; {args.minutes:g} min per square; '
          f'backend {args.backend} ({bits}-bit); batch {args.batch}; {args.workers} CPU workers; '
          f'{"apply" if args.apply else "DRY RUN, add --apply to save"}', flush=True)
    o = batch_opts(args)
    print(f'  settings: steps {args.steps}; learning rate {lr_start(args):g} -> {lr_end(args):g}; '
          f'shake radius {o["shake_radius"][0]:g}-{o["shake_radius"][1]:g}, strength {o["shake_strength"]:g}, '
          f'share {o["shake_share"]:g}; spread share {o["spread_share"]:g}; '
          f'LP finish on the best {int(getattr(args, "lp_finish", 0) or 0)} copies per round; '
          f'angle turns on up to {int(getattr(args, "lp_turn", 0) or 0)} copies within '
          f'{float(getattr(args, "lp_turn_within", 1e-4) or 1e-4):g} '
          f'({float(getattr(args, "lp_turn_seconds", 60.0) or 60.0):g} s each); '
          f'job limit {float(getattr(args, "job_limit", 180.0) or 180.0):g} s', flush=True)

    viewer = None
    frames_root = None
    if getattr(args, 'frames', None):
        frames_root = Path(args.frames) / Path(args.output).stem      # one folder per run (per --output)
        print(f'  saving the trial images under {frames_root}\\n<N>\\ (one folder per puzzle), every '
              f'{args.watch_steps if args.watch else int(getattr(args, "frames_steps", 1000) or 1000)} '
              f'Adam steps, plus each fit', flush=True)
    if args.watch or frames_root is not None:
        viewer = LiveView(every=1, save_dir=args.watch_frames, title='SquarePak search-insert',
                          show=bool(args.watch))
    rng = np.random.default_rng(args.seed)
    out = Path(args.output)
    out.parent.mkdir(parents=True, exist_ok=True)
    total = 0.0
    added = 0
    with out.open('w', newline='', encoding='utf-8') as fh, Workers(args.workers) as pool:
        w = csv.writer(fh)
        w.writerow(['n', 'band', 'parent_n', 'parent_side', 'old_side', 'new_side', 'score_gain',
                    'move', 'rounds', 'seconds'])
        for kind, val in targets:
            if kind == 'band':
                m = val
                n = frontier(port, m) + 1
                last = min(m * m - 1, 1000)
            else:
                n = val
                m = math.isqrt(n - 1) + 1
                last = n
            adds = 0
            while n <= last and adds < args.max_adds:
                spin_status(f'search-insert n={n}')
                if math.isqrt(n) ** 2 == n:
                    break
                cur = side_of(port, n)
                L_t = cur - args.gap
                bound = karakus_bound(n)
                if L_t <= bound:
                    print(f'n={n}: side {L_t:.6f} is below the Karakus bound {bound:.6f}; '
                          f'stopping band {m}', flush=True)
                    break
                pn = n - 1
                parent_p = port.get(pn, grid(pn))
                parent_side = enclosing_side(parent_p)
                if parent_side >= L_t - 1e-9:
                    print(f'n={n}: parent n={pn} has side {parent_side:.9f}, not below the target '
                          f'{L_t:.9f}; nothing to add into', flush=True)
                    break
                header = f'band {m}: ' if kind == 'band' else ''
                if frames_root is not None:
                    viewer.set_save_dir(frames_root / f'n{n}')
                print(f'n={n} (band {m}): adding one square to n={pn} (side {parent_side:.9f}) '
                      f'at side {L_t:.9f}; current side {cur:.9f}', flush=True)
                t0 = time.time()
                p, side, nm, rounds, best_lp = try_insert(n, to_arrays(parent_p), L_t, args, pool, relaxer, rng,
                                                 log=lambda s: print(s, flush=True), viewer=viewer,
                                                 header=header, accept_below=cur)
                if p is None:
                    lp_note = (f'; best LP side {best_lp:.9f}, {best_lp - cur:+.2e} from the current side'
                               if math.isfinite(best_lp) else '')
                    print(f'n={n}: no fit in {args.minutes:g} min ({rounds} rounds){lp_note}; '
                          + ('next band' if kind == 'band' else 'done'), flush=True)
                    break
                if args.squeeze_seconds > 0:
                    r = squeeze(p, time_limit=args.squeeze_seconds, seed=int(rng.integers(1 << 30)))
                    if r.packing is not None and r.best_side < side - 1e-12 and validate(r.packing, 0.0).valid:
                        p, side = r.packing, r.best_side
                gain = (cur - side) / math.sqrt(n)
                saved = bool(save_best(p, args.portfolio)) if args.apply else False
                port[n] = p
                total += gain
                added += 1
                adds += 1
                print(f'  n={n}: {cur:.9f} -> {side:.9f} (+{gain:.6f}) after {rounds} round(s), '
                      f'{time.time() - t0:.0f}s, via {nm}{"; saved" if saved else ""}', flush=True)
                w.writerow([n, m, pn, f'{parent_side:.12f}', f'{cur:.12f}', f'{side:.12f}',
                            f'{gain:.12f}', nm, rounds, f'{time.time() - t0:.0f}'])
                fh.flush()
                n += 1
    if getattr(args, 'near_dir', None) and Path(args.near_dir).is_dir():
        write_near_table(args.near_dir, current={k: side_of(port, k) for k in range(1, 1001)})
    print(f'search-insert done: {added} square(s) added; total gain {total:.6f}; report {out}'
          + ('' if args.apply else ' (dry run: nothing saved)'), flush=True)
    if added and args.apply:
        print('Next: python -m squarepak polish-angles --n <the new n> --apply, then search-extend --apply, '
              'export and certify --fix.', flush=True)
    if viewer is not None:
        print('Close the plot window to exit.', flush=True)
        viewer.hold()
