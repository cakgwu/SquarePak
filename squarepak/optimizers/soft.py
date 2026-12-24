"""V2.27 search-soft: soft-to-rigid continuation, from disks to squares.

The idea is Santiago Zazo's (Kaggle "Squares in Squares" discussion 765353, "Soft-to-Rigid
continuation"): pack soft round shapes first, then turn them into squares in a few stages, relaxing
at each stage. Disks have no corners to catch on and no angle to get wrong, so the first stage finds
an overall arrangement freely; as the corners grow, each shape turns to wherever it has room. This
module is written for SquarePak from that description.

Shapes. Every shape is 1 wide across its flat sides: a square with rounded corners of radius
r = (1 - b) / 2, where b is the stage (basin_core.soft_energy). b = 0 is a disk of diameter 1,
b = 1 the unit square, so the last stage is the ordinary square relax.

For one puzzle n at a time, until --minutes run out, each round:

  * makes --batch starts in a box --start-below (2e-4) under your side: disks at random places, or
    (share --hex) rows of a jittered hexagonal grid, the densest arrangement of disks, with random
    extra points removed; all with random angles;
  * relaxes them through the stages (--stages, default 0,0.35,0.75,1) on the GPU, --steps Adam steps
    each, all copies at once;
  * gives the --finish lowest-energy results to the exact fixed-angle LP, which finds the smallest box
    for their angles; a result below your side is checked exactly and kept.

The best find gets polish-angles' angle turns (--lp-turn-seconds) and is saved with --apply.
"""
from __future__ import annotations

import csv
import math
import time
from pathlib import Path

import numpy as np

from squarepak.optimizers.basin_core import NumpyOps, padded_pairs, soft_energy
from squarepak.optimizers.insert import (
    Workers,
    _valid,
    gather,
    lp_finish_worker,
    lp_turn_worker,
    parse_bands,
    side_of,
)
from squarepak.optimizers.squeeze import to_arrays
from squarepak.portfolio.store import load_portfolio, save_best
from squarepak.skiplist import apply_skip
from squarepak.spinner import detail as spin_detail, status as spin_status
from squarepak.visualization.live import LiveView

H0 = 0.5


def parse_stages(text: str | None) -> list[float]:
    """Read the stage list: shape parameters b from 0 (disks) to 1 (squares).

    Args:
        text (str | None): comma-separated numbers, e.g. "0,0.35,0.75,1". None gives the default.

    Returns:
        list[float]: the stages in increasing order, ending with 1.0 (added if missing).

    Raises:
        ValueError: if a stage is outside 0 ... 1 or the list is not increasing.
    """
    vals = [float(x) for x in (text or '0,0.35,0.75,1').split(',') if x.strip()]
    if not vals or any(not 0.0 <= v <= 1.0 for v in vals):
        raise ValueError(f'stages must lie between 0 and 1: {text}')
    if any(b <= a for a, b in zip(vals, vals[1:])):
        raise ValueError(f'stages must increase: {text}')
    if vals[-1] < 1.0:
        vals.append(1.0)
    return vals


def radius_at(b: float) -> float:
    """Corner radius of the shapes at stage b (they stay 1 wide).

    Args:
        b (float): stage, 0 (disk) ... 1 (square).

    Returns:
        float: (1 - b) / 2.
    """
    return 0.5 * (1.0 - b)


def random_start(n: int, L: float, rng) -> np.ndarray:
    """n shapes at random places inside a box of side L, with random angles.

    Args:
        n (int): number of shapes.
        L (float): box side.
        rng (numpy.random.Generator): random source.

    Returns:
        numpy.ndarray: (n, 3) array of (x, y, angle).
    """
    return np.column_stack([rng.uniform(0.5, L - 0.5, n), rng.uniform(0.5, L - 0.5, n),
                            rng.uniform(-math.pi / 4, math.pi / 4, n)])


def hex_start(n: int, L: float, rng, jitter: float = 0.05) -> np.ndarray:
    """n points of a hexagonal grid inside a box of side L, the densest packing of disks.

    The grid spacing is the largest (at most 1) that still gives n points inside [0.5, L - 0.5];
    random extra points are removed, the grid is shifted at random and, half of the time, turned
    90 degrees (columns instead of rows).

    Args:
        n (int): number of shapes.
        L (float): box side.
        rng (numpy.random.Generator): random source.
        jitter (float): standard deviation of the noise on each point. Defaults to 0.05.

    Returns:
        numpy.ndarray: (n, 3) array of (x, y, angle), or a random start if no spacing fits.
    """
    span = L - 1.0
    for s in np.linspace(1.0, 0.5, 51):
        h = s * math.sqrt(3) / 2
        dx, dy = rng.uniform(0, s / 2), rng.uniform(0, h / 2)
        pts = []
        for k in range(int(span / h) + 2):
            y = dy + k * h
            if y > span + 1e-12:
                break
            x = dx + (s / 2 if k % 2 else 0.0)
            while x <= span + 1e-12:
                pts.append((x, y))
                x += s
        if len(pts) >= n:
            pts = np.asarray(pts)[rng.choice(len(pts), n, replace=False)] + 0.5
            if rng.random() < 0.5:
                pts = pts[:, ::-1]
            pts = pts + rng.normal(0, jitter, pts.shape)
            return np.column_stack([np.clip(pts, 0.5, L - 0.5), rng.uniform(-math.pi / 4, math.pi / 4, n)])
    return random_start(n, L, rng)


def make_starts(n: int, L: float, B: int, hex_share: float, rng) -> tuple[np.ndarray, list[str]]:
    """B starts for one round: hexagonal grids (share hex_share) and random places.

    Args:
        n (int): number of shapes.
        L (float): box side.
        B (int): number of starts.
        hex_share (float): share of hexagonal starts, 0 ... 1.
        rng (numpy.random.Generator): random source.

    Returns:
        tuple[numpy.ndarray, list[str]]: ((B, n, 3) starts, "hex" or "random" for each).
    """
    Zs, kinds = np.empty((B, n, 3)), []
    for k in range(B):
        if rng.random() < hex_share:
            Zs[k], kind = hex_start(n, L, rng), 'hex'
        else:
            Zs[k], kind = random_start(n, L, rng), 'random'
        kinds.append(kind)
    return Zs, kinds


def harden(relaxer, Zs: np.ndarray, L: float, stages: list[float], steps: int, lr0: float, lr_min: float):
    """Relax a batch through the stages, from round shapes to squares.

    Args:
        relaxer (Relaxer): the GPU relaxer (its relax() takes round_r).
        Zs (numpy.ndarray): (B, n, 3) starts.
        L (float): box side.
        stages (list[float]): shape parameters b, ending with 1.
        steps (int): Adam steps per stage.
        lr0 (float): learning rate at the start of each stage.
        lr_min (float): learning rate at the end of each stage.

    Returns:
        tuple[numpy.ndarray, numpy.ndarray]: (the packings after the last stage, their square
            overlap energies).
    """
    Z, E = Zs, None
    for b in stages:
        spin_detail(f'hardening stage b={b:g}')
        Z, E = relaxer.relax(Z, L, H0, steps=steps, lr0=lr0, lr_min=lr_min, round_r=radius_at(b))
    return Z, E


def soft_one(n: int, cur: float, args, pool: Workers, relaxer, rng, log=print, viewer=None):
    """Run soft-to-rigid rounds on one puzzle for --minutes.

    Args:
        n (int): puzzle size.
        cur (float): your side.
        args (argparse.Namespace): minutes, batch, stages, steps, lr_start, lr_end, hex,
            start_below, finish, job_limit, log_every and frames_every.
        pool (Workers): CPU workers (LP finishes).
        relaxer (Relaxer): GPU relaxer.
        rng (numpy.random.Generator): random source.
        log (Callable[[str], None]): output function. Defaults to print.
        viewer (LiveView | None): frame writer, or None. Defaults to None.

    Returns:
        tuple[tuple[Packing, float, str] | None, int, dict]: ((packing, side, how) of the best
            find or None, rounds run, counters: starts, lp, finds, closest (the smallest LP side
            seen) and by_kind (finds per start kind)).
    """
    stages = parse_stages(args.stages)
    L = cur - float(args.start_below)
    best, best_side = None, cur
    stats = dict(starts=0, lp=0, finds=0, closest=math.inf, by_kind={})
    t_end = time.time() + args.minutes * 60
    rnd = 0
    while time.time() < t_end:
        rnd += 1
        Zs, kinds = make_starts(n, L, args.batch, args.hex, rng)
        Z, E = harden(relaxer, Zs, L, stages, args.steps, args.lr_start, args.lr_end)
        stats['starts'] += len(Z)
        order = [int(k) for k in np.argsort(E)[:max(1, args.finish)] if np.isfinite(E[k])]
        cap = best_side - 1e-9
        res, _ = gather(pool, [pool.submit(lp_finish_worker, (Z[k], cap)) for k in order],
                        args.job_limit, log, f'n={n}: round {rnd}: LP')
        stats['lp'] += len(order)
        for k, r in zip(order, res):
            if r is None:
                continue
            arr, side, _full = r
            stats['closest'] = min(stats['closest'], side)
            if arr is None:
                continue
            p, s = _valid(arr, f'soft-{n}|round {rnd}')
            if p is not None and s < best_side - 1e-12:
                how = f'soft-to-rigid round {rnd} ({kinds[k]} start)'
                best, best_side = (p, s, how), s
                stats['finds'] += 1
                stats['by_kind'][kinds[k]] = stats['by_kind'].get(kinds[k], 0) + 1
                log(f'  n={n}: round {rnd}: side {s:.9f} ({s - cur:+.2e}) from a {kinds[k]} start')
                if viewer is not None:
                    viewer.update(n, rnd, to_arrays(p), s, Z[k], L, how, f'{best_side - L:.1e}', improved=True,
                                  force=True, left_title=f'n={n}  best side {s:.9f}  ({s - cur:+.2e} from yours)',
                                  heading=f'Improved! {how}')
        if viewer is not None and rnd % max(1, int(getattr(args, 'frames_every', 1) or 1)) == 0 and order:
            k = order[0]
            left = to_arrays(best[0]) if best else None
            viewer.update(n, rnd, left if left is not None else Z[k], best_side, Z[k], L,
                          f'{kinds[k]} start', f'{best_side - L:.1e}', force=True,
                          left_title=f'n={n}  best side {best_side:.9f}  ({best_side - cur:+.2e} from yours)',
                          note=f'round {rnd}: lowest-energy result after the last stage ({kinds[k]} start), '
                               f'energy {E[k]:.1e}\nred: still overlapping',
                          heading=f'search-soft n={n}: left = best so far, right = this round after hardening')
        if rnd % max(1, args.log_every) == 0:
            log(f'  n={n}: round {rnd}: {stats["starts"]} starts; lowest energy {float(np.min(E)):.1e}; '
                f'closest LP side {stats["closest"]:.9f} ({stats["closest"] - cur:+.2e} from yours); '
                f'{stats["finds"]} find(s); {max(0.0, t_end - time.time()) / 60:.1f} min left')
    return best, rnd, stats


def run(args) -> None:
    """Run search-soft on the chosen puzzles; dry run unless --apply.

    Args:
        args (argparse.Namespace): portfolio, n, precision, the options of soft_one,
            lp_turn_seconds, workers, seed, frames, frames_every, output and apply.

    Returns:
        None. Prints progress and each improvement, writes a CSV report and, with --apply, saves.
    """
    parse_stages(args.stages)                                     # fail early on a bad list
    port = load_portfolio(args.portfolio)
    targets = [n for n in (int(x) for x in parse_bands(args.n)) if 2 <= n <= 1000 and math.isqrt(n) ** 2 != n]
    targets = apply_skip(targets, args)
    bits = int(getattr(args, 'precision', 64) or 64)
    print(f'search-soft: {len(targets)} puzzle(s); {args.batch} starts per round ({args.hex:.0%} hexagonal); stages '
          f'{",".join(f"{b:g}" for b in parse_stages(args.stages))} x {args.steps} steps; {args.minutes:g} min each; '
          f'GPU {bits}-bit; {args.workers} CPU workers; {"apply" if args.apply else "DRY RUN, add --apply to save"}',
          flush=True)
    rng = np.random.default_rng(args.seed)
    out = Path(args.output)
    out.parent.mkdir(parents=True, exist_ok=True)
    viewer, frames_root = None, None
    if getattr(args, 'frames', None):
        frames_root = Path(args.frames) / out.stem
        viewer = LiveView(every=1, title='SquarePak search-soft', show=False)
        print(f'  saving images under {frames_root}\\n<N>\\ (one folder per puzzle): every '
              f'{int(getattr(args, "frames_every", 1) or 1)} round(s) and at each improvement', flush=True)
    total, improved = 0.0, 0
    with out.open('w', newline='', encoding='utf-8') as fh, Workers(args.workers) as pool:
        # Lazy import: basin_tf loads TensorFlow (optional, slow); only GPU runs need it.
        from squarepak.optimizers.basin_tf import relaxer_for, setup_gpu
        if not setup_gpu():
            print('WARNING: TensorFlow sees no GPU; relaxing on the CPU through TensorFlow (slow).', flush=True)
        relaxer = relaxer_for(bits)
        w = csv.writer(fh)
        w.writerow(['n', 'old_side', 'new_side', 'score_gain', 'how', 'rounds', 'starts', 'closest_lp_side', 'seconds'])
        for k_target, n in enumerate(targets, 1):
            spin_status(f'search-soft n={n} (puzzle {k_target}/{len(targets)})')
            if n not in port:
                print(f'n={n}: not in the portfolio; skipped', flush=True)
                continue
            cur = side_of(port, n)
            print(f'n={n}: current side {cur:.9f}; starts in a box of side {cur - args.start_below:.9f}', flush=True)
            t0 = time.time()
            if viewer is not None:
                viewer.set_save_dir(frames_root / f'n{n}')
            res, rounds, st = soft_one(n, cur, args, pool, relaxer, rng, log=lambda s: print(s, flush=True),
                                       viewer=viewer)
            if res is None:
                print(f'n={n}: no improvement in {rounds} round(s) ({st["starts"]} starts); closest LP side '
                      f'{st["closest"]:.9f} ({st["closest"] - cur:+.2e} from yours)', flush=True)
                w.writerow([n, f'{cur:.12f}', '', '', '', rounds, st['starts'], f'{st["closest"]:.12f}',
                            f'{time.time() - t0:.0f}'])
                fh.flush()
                continue
            p, side, how = res
            if args.lp_turn_seconds > 0:
                r, _ = gather(pool, [pool.submit(lp_turn_worker, (to_arrays(p), side - 1e-9, args.lp_turn_seconds,
                                                                  int(rng.integers(1 << 30))))],
                              args.lp_turn_seconds + args.job_limit, lambda s: print(s, flush=True), f'n={n}: angle turns')
                if r[0] is not None and r[0][0] is not None:
                    q, s2 = _valid(r[0][0], f'soft-{n}|turns')
                    if q is not None and s2 < side - 1e-12:
                        p, side, how = q, s2, how + ' + angle turns'
            gain = (cur - side) / math.sqrt(n)
            saved = bool(save_best(p, args.portfolio)) if args.apply else False
            port[n] = p
            total += gain
            improved += 1
            print(f'n={n}: {cur:.9f} -> {side:.9f} (+{gain:.3e}) via {how}{"; saved" if saved else ""}', flush=True)
            w.writerow([n, f'{cur:.12f}', f'{side:.12f}', f'{gain:.6e}', how, rounds, st['starts'],
                        f'{st["closest"]:.12f}', f'{time.time() - t0:.0f}'])
            fh.flush()
    print(f'search-soft done: {improved} of {len(targets)} puzzle(s) improved; total gain {total:.6e}; report {out}'
          + ('' if args.apply else ' (dry run: nothing saved)'), flush=True)
    if improved and args.apply:
        print('Next: polish-angles on the improved puzzles, then export, certify --fix and gate.', flush=True)


def energy_report(Z: np.ndarray, L: float, b: float) -> float:
    """Rounded-square energy of one packing at stage b (for tests and checks).

    Args:
        Z (numpy.ndarray): (n, 3) packing.
        L (float): box side.
        b (float): stage, 0 (disk) ... 1 (square).

    Returns:
        float: the energy.
    """
    Zs = np.asarray(Z, float)[None]
    pi, pj, mask, _ = padded_pairs(Zs)
    r = radius_at(b)
    return float(soft_energy(NumpyOps, Zs, pi, pj, mask, np.array([L]), H0 - r, r)[0])
