"""V2.21 search-splice: combine two different good packings of the same n.

A public discussion of jammed large-n records ("Large n (500-1000): what kind of search
actually escapes a jammed record?", Kaggle) measured that a better packing usually differs
from a jammed one in a handful of scattered squares that have to move together, so
local search keeps returning to the same packing, while copying the differing squares
across from the better packing and squeezing once recovers part of the gain.

search-splice does that crossover between your saved packing (A) of each n and other
packings of the same n (donors B: older submissions, the Living Atlas, other public
files, your own near-misses):

  1. Align B to A: try the 8 symmetries of the square (mirrors, quarter turns) and keep
     the one under which most squares of B sit on a square of A (centers within 0.05,
     angles within 0.01 rad modulo 90 degrees).
  2. Find where they differ: the squares of A and of B with no partner, grouped into
     clusters (squares within 2.0 of each other).
  3. Build splices:
       window  - A outside a rectangle around one or more clusters, B inside it
                 (only when the counts add up to n);
       cut     - A on one side of a vertical or horizontal line, B on the other
                 (only at lines where both have the same number of squares on each side).
  4. Relax the splices at a side just below A's (GPU or CPU Adam, as in search-insert),
     then polish the lowest-energy ones in float64 and run the exact fixed-angle LP;
     a splice counts if its exact side is below A's.
"""
from __future__ import annotations

import csv
import itertools
import math
import time
from pathlib import Path

import numpy as np
from scipy.spatial import cKDTree

from squarepak.importers.csv_import import read_rows
from squarepak.importers.txt_import import parse_npz
from squarepak.optimizers.basin_core import polish_worker
from squarepak.optimizers.insert import (
    EPS,
    Workers,
    _valid,
    cpu_relax_worker,
    gather,
    lp_finish_worker,
    lr_end,
    lr_start,
    parse_bands,
    side_of,
    staged_relax,
)
from squarepak.optimizers.squeeze import _bbox, squeeze, to_arrays
from squarepak.portfolio.store import load_portfolio, save_best
from squarepak.skiplist import apply_skip
from squarepak.spinner import status as spin_status
from squarepak.validation.checks import validate

QUARTER = math.pi / 2
MATCH_POS = 0.05
MATCH_ANG = 0.01


# --------------------------------------------------------------------------- donors

def load_donors(paths, log=print) -> list[tuple[str, dict[int, np.ndarray]]]:
    """Load donor packings for splicing.

    Args:
        paths (Iterable[str | Path] | None): a submission CSV, a folder of CSVs, a folder of
            nNNN.npz (Living Atlas), or a folder of search-insert near-misses (nNNN.npz with
            array a). Missing or unreadable sources are reported and skipped.
        log (Callable[[str], None]): output function. Defaults to print.

    Returns:
        list[tuple[str, dict[int, numpy.ndarray]]]: (source name, {n: (n, 3) array}) per source.
    """
    out = []
    for p in paths or []:
        p = Path(p)
        if p.is_file() and p.suffix.lower() == '.csv':
            out.append((p.name, _from_csv(p)))
        elif p.is_dir():
            for f in sorted(p.glob('*.csv')):
                out.append((f'{p.name}/{f.name}', _from_csv(f)))
            got = _from_npz_dir(p)
            if got:
                out.append((f'{p.name}/*.npz', got))
        else:
            log(f'donor {p}: not a .csv file or a folder; skipped')
    for name, d in out:
        log(f'donor {name}: {len(d)} puzzle(s)')
    return out


def _from_csv(path: Path) -> dict[int, np.ndarray]:
    """Rows of a submission CSV per n, without checking them.

    A donor that overlaps slightly is still a useful source of arrangements (every splice
    is checked exactly before it can be saved).

    Args:
        path (Path): the CSV.

    Returns:
        dict[int, numpy.ndarray]: n -> (n, 3) array (complete puzzles only).
    """
    return {n: np.asarray(rows, float) for n, rows in read_rows(path).items() if rows}


def _from_npz_dir(folder: Path) -> dict[int, np.ndarray]:
    """Packings from a folder of .npz files (Living Atlas nNNN.npz or search-insert near-misses).

    Args:
        folder (Path): the folder; unreadable files are skipped.

    Returns:
        dict[int, numpy.ndarray]: n -> (n, 3) array.
    """
    got = {}
    for f in sorted(folder.glob('n*.npz')):
        try:
            with np.load(f, allow_pickle=False) as z:
                if 'a' in z.files:                                     # search-insert near-miss
                    a = np.asarray(z['a'], float)
                    if a.ndim == 2 and a.shape[1] == 3:
                        got[len(a)] = a
                    continue
            n, _, rows = parse_npz(f)                                  # Living Atlas
            got[n] = np.asarray(rows, float)
        except Exception:
            continue
    return got


# --------------------------------------------------------------------------- alignment

def origin(a: np.ndarray) -> np.ndarray:
    """Shift an array packing so its bounding box starts at (0, 0).

    Args:
        a (numpy.ndarray): (n, 3) x, y, angle.

    Returns:
        numpy.ndarray: the shifted copy.
    """
    b = np.asarray(a, float).copy()
    xmin, ymin, _, _ = _bbox(b)
    b[:, 0] -= xmin
    b[:, 1] -= ymin
    return b


def side_arr(a: np.ndarray) -> float:
    """Enclosing side of an array packing.

    Args:
        a (numpy.ndarray): (n, 3) x, y, angle.

    Returns:
        float: max(width, height) of the bounding box.
    """
    xmin, ymin, xmax, ymax = _bbox(a)
    return max(xmax - xmin, ymax - ymin)


def symmetries(b: np.ndarray):
    """The 8 images of a packing under the symmetries of its box, each shifted to the origin.

    Args:
        b (numpy.ndarray): (n, 3) packing.

    Yields:
        tuple[str, numpy.ndarray]: (name, e.g. "id", "mx", "my", "r180", or with "+T" for
            the transposed version, image array).
    """
    b = origin(b)
    L = side_arr(b)
    x, y, t = b[:, 0], b[:, 1], b[:, 2]
    base = {'id': (x, y, t), 'mx': (L - x, y, -t), 'my': (x, L - y, -t), 'r180': (L - x, L - y, t)}
    for name, (xx, yy, tt) in list(base.items()):
        yield name, origin(np.column_stack([xx, yy, tt]))
        yield name + '+T', origin(np.column_stack([yy, xx, -tt]))


def _ang_diff(t1, t2):
    """Difference between angles modulo 90 degrees (0 ... 45 degrees, in radians).

    Args:
        t1 (array-like): angles.
        t2 (array-like): angles.

    Returns:
        numpy.ndarray: |t1 - t2| folded into [0, pi/4].
    """
    d = (np.asarray(t1) - np.asarray(t2)) % QUARTER
    return np.minimum(d, QUARTER - d)


def match(a: np.ndarray, b: np.ndarray):
    """Which squares of a and of b have a partner in the other (centers within MATCH_POS, angles within MATCH_ANG).

    Args:
        a (numpy.ndarray): (n, 3) packing.
        b (numpy.ndarray): (m, 3) packing in the same frame.

    Returns:
        tuple[numpy.ndarray, numpy.ndarray]: boolean masks (n,) for a and (m,) for b.
    """
    ta = cKDTree(a[:, :2])
    d, j = ta.query(b[:, :2])
    ok_b = (d < MATCH_POS) & (_ang_diff(b[:, 2], a[j, 2]) < MATCH_ANG)
    ok_a = np.zeros(len(a), bool)
    ok_a[j[ok_b]] = True
    return ok_a, ok_b


def align(a: np.ndarray, b: np.ndarray):
    """The symmetry of b that matches the most squares of a.

    Args:
        a (numpy.ndarray): (n, 3) your packing.
        b (numpy.ndarray): (n, 3) donor packing.

    Returns:
        tuple[str, numpy.ndarray, float]: (symmetry name, aligned b, fraction of b's squares matched).
    """
    best = None
    for name, bb in symmetries(b):
        ok_a, ok_b = match(a, bb)
        f = ok_b.mean()
        if best is None or f > best[2]:
            best = (name, bb, float(f))
    return best


def clusters(points: np.ndarray, radius: float = 2.0) -> list[np.ndarray]:
    """Groups of points within radius of each other (single linkage, union-find).

    Args:
        points (numpy.ndarray): (m, 2) points.
        radius (float): linking distance. Defaults to 2.0.

    Returns:
        list[numpy.ndarray]: the points of each group.
    """
    if len(points) == 0:
        return []
    parent = list(range(len(points)))

    def find(i):
        """Union-find root of point i (with path halving).

        Args:
            i (int): point index.

        Returns:
            int: index of the group's root.
        """
        while parent[i] != i:
            parent[i] = parent[parent[i]]
            i = parent[i]
        return i
    for i, j in cKDTree(points).query_pairs(radius):
        parent[find(i)] = find(j)
    groups = {}
    for i in range(len(points)):
        groups.setdefault(find(i), []).append(i)
    return [points[g] for g in groups.values()]


# --------------------------------------------------------------------------- splices

def window_splice(a, b, lo, hi):
    """A outside the rectangle lo..hi plus B inside it, if both have the same number of centers inside.

    Args:
        a (numpy.ndarray): (n, 3) your packing.
        b (numpy.ndarray): (n, 3) aligned donor.
        lo (numpy.ndarray): (2,) lower-left corner of the window.
        hi (numpy.ndarray): (2,) upper-right corner.

    Returns:
        numpy.ndarray | None: the (n, 3) splice, or None if the counts differ or the window is empty.
    """
    ina = np.all((a[:, :2] >= lo) & (a[:, :2] <= hi), axis=1)
    inb = np.all((b[:, :2] >= lo) & (b[:, :2] <= hi), axis=1)
    if ina.sum() != inb.sum() or inb.sum() == 0:
        return None
    return np.vstack([a[~ina], b[inb]])


def cut_splices(a, b, max_cuts: int = 6):
    """A on one side of a vertical or horizontal line and B on the other, at lines where both have the same count on each side.

    Only lines between 15 % and 85 % of the squares are used.

    Args:
        a (numpy.ndarray): (n, 3) your packing.
        b (numpy.ndarray): (n, 3) aligned donor.
        max_cuts (int): lines tried per axis. Defaults to 6.

    Returns:
        list[tuple[str, numpy.ndarray]]: (name such as "cutx=12.34 A|B", splice array).
    """
    out = []
    for axis in (0, 1):
        ca, cb = np.sort(a[:, axis]), np.sort(b[:, axis])
        # candidate lines: midpoints between consecutive centers of A
        lines = (ca[:-1] + ca[1:]) / 2
        lines = lines[(ca[1:] - ca[:-1]) > 1e-6]
        good = [c for c in lines if np.searchsorted(ca, c) == np.searchsorted(cb, c)
                and 0.15 * len(a) < np.searchsorted(ca, c) < 0.85 * len(a)]
        if not good:
            continue
        pick = [good[int(i)] for i in np.linspace(0, len(good) - 1, min(max_cuts, len(good)))]
        for c in pick:
            la, lb = a[:, axis] < c, b[:, axis] < c
            out.append((f'cut{"xy"[axis]}={c:.2f} A|B', np.vstack([a[la], b[~lb]])))
            out.append((f'cut{"xy"[axis]}={c:.2f} B|A', np.vstack([b[lb], a[~la]])))
    return out


def make_splices(a: np.ndarray, b: np.ndarray, rng, max_windows: int = 64, max_cuts: int = 6):
    """All splices of A with an aligned donor B: windows around differing regions, plus straight cuts.

    Args:
        a (numpy.ndarray): (n, 3) your packing.
        b (numpy.ndarray): (n, 3) aligned donor.
        rng (numpy.random.Generator): random source (for unions of clusters).
        max_windows (int): largest number of window splices. Defaults to 64.
        max_cuts (int): lines tried per axis. Defaults to 6.

    Returns:
        tuple[list[tuple[str, numpy.ndarray]], int, float]: (splices, number of differing
            regions, fraction of B matched).
    """
    ok_a, ok_b = match(a, b)
    diff = np.vstack([a[~ok_a, :2], b[~ok_b, :2]])
    groups = clusters(diff)
    out = []
    # windows around single clusters and around random unions of clusters
    sets = [[g] for g in groups]
    if 1 < len(groups) <= 8:
        sets += [list(c) for k in range(2, len(groups)) for c in itertools.combinations(groups, k)]
    elif len(groups) > 8:
        for _ in range(max_windows):
            k = int(rng.integers(2, min(6, len(groups)) + 1))
            sets.append([groups[i] for i in rng.choice(len(groups), k, replace=False)])
    seen = set()
    for gs in sets:
        pts = np.vstack(gs)
        for margin in (0.6, 1.1, 1.6, 2.2):
            lo, hi = pts.min(axis=0) - margin, pts.max(axis=0) + margin
            s = window_splice(a, b, lo, hi)
            if s is None:
                continue
            key = tuple(np.round(np.concatenate([lo, hi]), 2))
            if key in seen:
                break
            seen.add(key)
            out.append((f'window{len(gs)}x{margin:g}', s))
            break
        if len(out) >= max_windows:
            break
    out += cut_splices(a, b, max_cuts)
    return out, len(groups), float(ok_b.mean())


# --------------------------------------------------------------------------- search

def splice_one(n: int, a: np.ndarray, cur: float, donors, args, pool: Workers, relaxer, rng, log=print):
    """Search splices of A (side cur) with every donor packing of n.

    Each splice gets a direct LP; the batch is relaxed (GPU, optional loosen-then-squeeze)
    at cur - gap and the best are polished and LP-finished; the best valid result below cur
    of each round is kept.

    Args:
        n (int): puzzle size.
        a (numpy.ndarray): (n, 3) your packing.
        cur (float): your side.
        donors (list): output of load_donors.
        args (argparse.Namespace): gap, batch, steps, jitter, polish, lp_finish,
            max_windows, max_cuts, keep_going, minutes, job_limit, squeeze_seconds,
            log_every and loosen.
        pool (Workers): CPU workers.
        relaxer (Relaxer | CpuRelaxer | None): relaxer for the batch.
        rng (numpy.random.Generator): random source.
        log (Callable[[str], None]): output function. Defaults to print.

    Returns:
        tuple[tuple[Packing, float, str] | None, int]: ((packing, side, how) of the best
            improvement or None, rounds run).
    """
    L_t = cur - args.gap
    cap = cur - 1e-9
    cands = []
    for name, d in donors:
        if n not in d or len(d[n]) != n:
            continue
        sym, b, frac = align(a, d[n])
        if frac > 0.999:
            log(f'  n={n}: donor {name} is the same packing (matched {frac:.1%}); skipped')
            continue
        sp, k, _ = make_splices(a, b, rng, args.max_windows, args.max_cuts)
        log(f'  n={n}: donor {name} (side {side_arr(d[n]):.9f}, {sym}): matched {frac:.1%}, '
            f'{k} differing region(s), {len(sp)} splice(s)')
        cands += [(f'{name}:{sym}:{nm}', s) for nm, s in sp]
    if not cands:
        return None, 0
    t_end = time.time() + args.minutes * 60
    rounds = 0
    best_lp = math.inf
    best = None
    # First, the exact LP straight on every splice as built: where the seam leaves no overlap (or a
    # small one) the LP removes it and minimizes the side with the angles unchanged.
    direct, _ = gather(pool, [pool.submit(lp_finish_worker, (s, cap)) for _, s in cands], args.job_limit, log,
                       f'n={n}: direct LP')
    for r, (how, _) in zip(direct, cands):
        if r is None:
            continue
        arr, side, _ = r
        best_lp = min(best_lp, side)
        if arr is None:
            continue
        p, vside = _valid(arr, f'splice-{n}|{how}+LP')
        if p is not None and vside < cap and (best is None or vside < best[1] - 1e-12):
            best = (p, vside, how + '+LP')
    if best is not None:
        log(f'  n={n}: direct LP on {len(cands)} splices: side {best[1]:.9f} ({best[1] - cur:+.2e}) via {best[2]}')
        if not args.keep_going:
            return best, 1
    while time.time() < t_end and cands:
        rounds += 1
        take = [cands[i] for i in rng.permutation(len(cands))[:args.batch]]
        Zs = np.stack([s for _, s in take])
        # jitter after the first pass so repeated rounds differ
        if rounds > 1:
            Zs = Zs + np.concatenate([rng.normal(0, args.jitter, Zs[..., :2].shape),
                                      rng.normal(0, args.jitter / 5, Zs[..., 2:].shape)], axis=-1)
        Zs[..., 0] = np.clip(Zs[..., 0], 0.5, L_t - 0.5)
        Zs[..., 1] = np.clip(Zs[..., 1], 0.5, L_t - 0.5)
        if relaxer is not None:
            Z, E = staged_relax(relaxer, Zs, L_t, 0.5 * (1 + EPS), args.steps, lr_start(args), lr_end(args),
                                loosen=float(getattr(args, 'loosen', 0) or 0))
        else:
            res, _ = gather(pool, [pool.submit(cpu_relax_worker, (z, L_t, 0.5 * (1 + EPS), args.steps,
                                                                  lr_start(args), lr_end(args))) for z in Zs],
                            None, log, f'n={n}: CPU relax')
            Z = np.stack([r[0] if r is not None else z for r, z in zip(res, Zs)])
            E = np.array([r[1] if r is not None else math.inf for r in res])
        order = [k for k in np.argsort(E)[:args.polish] if np.isfinite(E[k])]
        pj = [pool.submit(polish_worker, (Z[k], L_t, EPS)) for k in order]
        lj = [pool.submit(lp_finish_worker, (Z[k], cap)) for k in order[:args.lp_finish]]
        sols, stopped = gather(pool, pj, args.job_limit, log, f'n={n}: round {rounds}: float64 polish')
        lps = [None] * len(lj) if stopped else gather(pool, lj, args.job_limit, log, f'n={n}: round {rounds}: LP')[0]
        found = [(s, take[k][0]) for s, k in zip(sols, order) if s is not None]
        for r, k in zip(lps, order):
            if r is None:
                continue
            arr, side, _ = r
            best_lp = min(best_lp, side)
            if arr is not None:
                found.append((arr, take[k][0] + '+LP'))
        for sol, how in found:
            p, side = _valid(sol, f'splice-{n}|{how}')
            if p is not None and side < cap and (best is None or side < best[1] - 1e-12):
                best = (p, side, how)
                log(f'  n={n}: round {rounds}: splice at side {side:.9f} ({side - cur:+.2e}) via {how}')
        if best is not None and not args.keep_going:
            return best, rounds
        if rounds % args.log_every == 0:
            log(f'  n={n}: round {rounds}: no improvement yet; lowest relaxed energy {E.min():.2e}; '
                f'best LP side {best_lp:.9f} ({best_lp - cur:+.2e} from the current side); '
                f'{max(0.0, t_end - time.time()) / 60:.1f} min left')
    return best, rounds


def run(args) -> None:
    """Run search-splice on the chosen puzzles; dry run unless --apply.

    Args:
        args (argparse.Namespace): portfolio, n (puzzle list or ranges; default 400-1000),
            donors, backend, precision, gap, batch, steps, jitter, polish, lp_finish,
            max_windows, max_cuts, keep_going, minutes, job_limit, squeeze_seconds, workers,
            seed, log_every, loosen, output and apply.

    Returns:
        None. Prints each improvement, writes a CSV report and, with --apply, saves.

    Raises:
        SystemExit: if no donors could be loaded.
    """
    port = load_portfolio(args.portfolio)
    targets = [int(x) for x in parse_bands(args.n or '400-1000')]
    targets = [n for n in targets if 2 <= n <= 1000 and math.isqrt(n) ** 2 != n and n in port]
    targets = apply_skip(targets, args)
    donors = load_donors(args.donors)
    if not donors:
        raise SystemExit('No donors: give --donors with one or more submission CSVs or folders of .npz files')
    relaxer = None
    if args.backend == 'gpu':
        # Lazy import: basin_tf loads TensorFlow (optional, slow); only GPU runs need it.
        from squarepak.optimizers.basin_tf import relaxer_for, setup_gpu
        if not setup_gpu():
            print('WARNING: TensorFlow sees no GPU; relaxing on the CPU through TensorFlow (slow). '
                  'Use --backend cpu.', flush=True)
        relaxer = relaxer_for(int(getattr(args, 'precision', 32) or 32))
    bits = int(getattr(args, 'precision', 32) or 32) if args.backend == 'gpu' else 64
    print(f'search-splice: {len(targets)} puzzle(s); {len(donors)} donor source(s); {args.minutes:g} min each; '
          f'backend {args.backend} ({bits}-bit); batch {args.batch}; {args.workers} CPU workers; '
          f'{"apply" if args.apply else "DRY RUN, add --apply to save"}', flush=True)
    rng = np.random.default_rng(args.seed)
    out = Path(args.output)
    out.parent.mkdir(parents=True, exist_ok=True)
    total, improved, tried = 0.0, 0, 0
    with out.open('w', newline='', encoding='utf-8') as fh, Workers(args.workers) as pool:
        w = csv.writer(fh)
        w.writerow(['n', 'old_side', 'new_side', 'score_gain', 'how', 'rounds', 'seconds'])
        for k_target, n in enumerate(targets, 1):
            spin_status(f'search-splice n={n} (puzzle {k_target}/{len(targets)})')
            a = origin(to_arrays(port[n]))
            cur = side_of(port, n)
            t0 = time.time()
            res, rounds = splice_one(n, a, cur, donors, args, pool, relaxer, rng,
                                     log=lambda s: print(s, flush=True))
            if rounds == 0:
                continue
            tried += 1
            if res is None:
                print(f'n={n}: no improvement in {rounds} round(s)', flush=True)
                continue
            p, side, how = res
            if args.squeeze_seconds > 0:
                r = squeeze(p, time_limit=args.squeeze_seconds, seed=int(rng.integers(1 << 30)))
                if r.packing is not None and r.best_side < side - 1e-12 and validate(r.packing, 0.0).valid:
                    p, side = r.packing, r.best_side
            gain = (cur - side) / math.sqrt(n)
            saved = bool(save_best(p, args.portfolio)) if args.apply else False
            port[n] = p
            total += gain
            improved += 1
            print(f'n={n}: {cur:.9f} -> {side:.9f} (+{gain:.3e}) via {how}{"; saved" if saved else ""}',
                  flush=True)
            w.writerow([n, f'{cur:.12f}', f'{side:.12f}', f'{gain:.6e}', how, rounds, f'{time.time() - t0:.0f}'])
            fh.flush()
    print(f'search-splice done: {improved} of {tried} puzzle(s) improved; total gain {total:.6e}; report {out}'
          + ('' if args.apply else ' (dry run: nothing saved)'), flush=True)
