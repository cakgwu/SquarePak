"""V2.17 search-band: try new blueprints (tilted bands, V shapes) on chosen puzzles.

For each puzzle n, within --minutes, repeat:
  1. pick one shape from --shapes and draw --candidates blueprints of it
     (60% mutations of that shape's best so far, the rest fresh),
  2. build each one at side L_build = best + that shape's current margin,
     capped just below the next whole number (CPU workers): upright corner
     blocks per region, then tilted squares swept into the tilted zones;
     small overlaps (--tol) are allowed,
  3. optionally relax all of them together on the GPU (--backend gpu),
  4. send the --polish least-overlapping layouts to the CPU workers: float64
     solve at L_build, exact validation, then a squeeze (bisection on the side)
     for --squeeze-seconds,
  5. keep the smallest valid side; save it at once with --apply if it beats
     the portfolio.
Unlike search-basin, which perturbs your current packing, every candidate here
is a fresh layout, so it can land in a different arrangement altogether.
"""
from __future__ import annotations

import csv
import math
import time
from pathlib import Path

import numpy as np

from squarepak.geometry.core import enclosing_side
from squarepak.interrupt import make_pool, map_polled
from squarepak.optimizers.band import (
    DEFAULT_SHAPES,
    SHAPES,
    construct,
    mutate,
    random_blueprint,
)
from squarepak.optimizers.basin import EPS, load_reference, top_gaps
from squarepak.optimizers.basin_core import square_violation
from squarepak.optimizers.lp_polish import lp_solve, polish
from squarepak.optimizers.seeds import print_table, rank_seeds
from squarepak.optimizers.squeeze import from_arrays, solve_at, squeeze, to_arrays
from squarepak.packing.grid import grid
from squarepak.portfolio.store import load_portfolio, save_best
from squarepak.skiplist import apply_skip
from squarepak.spinner import status as spin_status
from squarepak.validation.checks import validate
from squarepak.visualization.live import LiveView

# Side margins tried when building a layout. Each shape keeps its own position on
# this ladder: up one step when no layout held n squares, down one when some
# became valid. The build side is always capped just below the next whole number:
# at or above it a plain grid already fits, so the layout could never beat it.
MARGINS = (0.0, 0.005, 0.01, 0.02, 0.04, 0.06, 0.10, 0.15)
START = {'redesign': 1}             # other shapes start at index 3 (0.02)


def build_worker(args):
    """Worker job: build one blueprint layout.

    Args:
        args (tuple): (bp: Blueprint, L: float box side, n: int, tol: float, base: array or None).

    Returns:
        tuple[numpy.ndarray | None, int, Blueprint]: (layout or None, squares that fit, bp).
    """
    bp, L, n, tol, base = args
    try:
        a, m = construct(bp, L, n, tol, base=base)
    except Exception:
        return None, 0, bp
    return a, m, bp


def finish_worker(args):
    """Worker job: make a layout exactly feasible at L, validate, squeeze, then LP-polish.

    Args:
        args (tuple): (a: (n, 3) layout, L: float, seconds: float squeeze time, seed: int[,
            lp_seconds: float, 0 = one LP solve only]).

    Returns:
        tuple[float, numpy.ndarray] | None: (side, array) of the best valid result, or None
            if the layout could not be made feasible at L.
    """
    a, L, seconds, seed, lp_seconds = (tuple(args) + (0.0,))[:5]
    sol = solve_at(a, L, eps=EPS, max_chunks=25)
    if sol is None:
        return None
    p = from_arrays(sol, 'band')
    if not validate(p, tolerance=0.0).valid:
        return None
    side = enclosing_side(p)
    if seconds > 1:
        r = squeeze(p, time_limit=seconds, seed=seed)
        if r.packing is not None and r.best_side < side and validate(r.packing, 0.0).valid:
            p, side = r.packing, r.best_side
    arr = to_arrays(p)
    try:                                           # V2.19: exact fixed-angle LP finish
        if lp_seconds > 0:
            cand, Lc = polish(arr, seconds=lp_seconds, rng=np.random.default_rng(seed))
        else:
            out = lp_solve(arr[:, :2], arr[:, 2])
            cand, Lc = (np.column_stack([out[0], arr[:, 2]]), out[1]) if out else (arr, math.inf)
        if Lc < side - 1e-12:
            q = from_arrays(cand, 'band')
            v = validate(q, tolerance=0.0)
            if v.valid and v.side < side:
                p, side, arr = q, v.side, cand
    except Exception:
        pass
    return side, arr


def _energy(a, L):
    """Sum of squared per-square overlap depths of a layout at side L.

    Args:
        a (numpy.ndarray): (n, 3) layout.
        L (float): box side.

    Returns:
        float: the energy.
    """
    return float(np.sum(square_violation(a, L) ** 2))


def search_one(n, start, args, pool, relaxer, rng, writer, viewer=None, log=print):
    """Blueprint search on one puzzle for --minutes; keeps an archive of the best blueprints per shape.

    Each round picks a shape and a side a little above the best (the margin adapts per
    shape), builds --candidates blueprints (60 % mutations of archived ones), relaxes the
    layouts that hold n squares (GPU) and finishes the best --polish on the CPU workers.

    Args:
        n (int): puzzle size.
        start (Packing): starting packing.
        args (argparse.Namespace): minutes, shapes, candidates, polish, tol, steps,
            squeeze_seconds and the other search-band options.
        pool (concurrent.futures.Executor): CPU workers.
        relaxer (Relaxer | None): GPU relaxer, or None for the CPU backend.
        rng (numpy.random.Generator): random source.
        writer (csv.writer): report writer.
        viewer (LiveView | None): live picture, or None. Defaults to None.
        log (Callable[[str], None]): output function. Defaults to print.

    Returns:
        tuple[float, float]: (starting side, best side found).
    """
    best_p = start
    best_L = enclosing_side(start)
    first_L = best_L
    best_a = to_arrays(start)
    t0 = time.time()
    t_end = t0 + args.minutes * 60
    shapes = tuple(s for s in args.shapes.split(',') if s in SHAPES) or DEFAULT_SHAPES
    rounds = built = finished = 0
    top_found = math.inf
    archive: dict[str, list] = {s: [] for s in shapes}      # per shape: (score, tiebreak, blueprint)
    step = {s: START.get(s, 3) for s in shapes}
    shape_best = {s: math.inf for s in shapes}
    cap = math.floor(best_L) + 1 - 1e-3
    log(f'n={n}: start {best_L:.9f}; {args.minutes:g} min; shapes {",".join(shapes)}; '
        f'{args.candidates} blueprints and {args.polish} polishes per round')
    while time.time() < t_end - 5:
        rounds += 1
        shape = str(rng.choice(shapes))
        margin = MARGINS[step[shape]]
        L = min(best_L + margin, cap)
        arch = archive[shape]
        bps = []
        for _ in range(args.candidates):
            if arch and rng.random() < 0.6:              # exploit: mutate one of the best so far
                bps.append(mutate(arch[int(rng.integers(len(arch)))][2], rng))
            else:
                bps.append(random_blueprint(rng, (shape,)))
        base = best_a if shape == 'redesign' else None
        out = list(map_polled(pool, build_worker, [(bp, L, n, args.tol, base) for bp in bps]))
        for a, m, bp in out:                            # archive by squares held (more is better)
            if m:
                arch.append((-(m - n), rounds * 1000 + len(arch), bp))
        arch.sort(key=lambda x: x[:2])
        del arch[12:]
        made = [r for r in out if r[0] is not None]
        built += len(made)
        if not made:
            step[shape] = min(step[shape] + 1, len(MARGINS) - 1)
            log(f'  n={n} round {rounds} [{shape}]: no blueprint held {n} squares at side {L:.4f} '
                f'(best + {L - best_L:.3f}); next {shape} round tries + {MARGINS[step[shape]]}')
            continue
        layouts = np.stack([m[0] for m in made])
        if relaxer is not None:
            layouts, _ = relaxer.relax(layouts, L, 0.5 * (1 + EPS), steps=args.steps)
        energies = [_energy(a, L) for a in layouts]
        order = np.argsort(energies)[:args.polish]
        if viewer is not None:
            k = int(order[0])
            viewer.update(n, rounds, best_a, best_L, layouts[k], L, made[k][2].label(), -margin,
                          note=f'round {rounds}: new layout at side {L:.4f} (best + {L - best_L:.3f})\n{made[k][2].label()}')
        left = t_end - time.time()
        secs = max(0.0, min(args.squeeze_seconds, left - 5))
        jobs = [(layouts[k], L, secs, int(rng.integers(1 << 30)), getattr(args, 'lp_seconds', 0.0)) for k in order]
        res = list(map_polled(pool, finish_worker, jobs))
        valid = sum(r is not None for r in res)
        finished += valid
        if valid:
            step[shape] = max(step[shape] - 1, 0)
        for r, k in zip(res, order):
            if r is None:
                continue
            side, arr = r
            top_found = min(top_found, side)
            shape_best[shape] = min(shape_best[shape], side)
            arch.insert(0, (-1e9 + side, rounds, made[k][2]))      # valid layouts lead the archive
            if side < best_L - 1e-9:
                p = from_arrays(arr, f'band-{n}|{made[k][2].label()}')
                if not validate(p, 0.0).valid:
                    continue
                gain = (best_L - side) / math.sqrt(n)
                saved = bool(save_best(p, args.portfolio)) if args.apply else False
                log(f'  n={n} round {rounds}: {best_L:.9f} -> {side:.9f} (+{gain:.6f}) via '
                    f'{made[k][2].label()}{" saved" if saved else ""}')
                writer.writerow([n, f'{best_L:.12f}', f'{side:.12f}', f'{gain:.12f}', made[k][2].label(),
                                 f'{L - best_L:.4f}', rounds, f'{time.time() - t0:.0f}'])
                best_p, best_L, best_a = p, side, arr
                cap = math.floor(best_L) + 1 - 1e-3
                if viewer is not None:
                    viewer.update(n, rounds, best_a, best_L, None, L, '', 0, improved=True)
        log(f'  n={n} round {rounds} [{shape}]: {len(made)}/{len(bps)} blueprints held {n} squares at {L:.4f}; '
            f'{sum(r is not None for r in res)}/{len(jobs)} became valid; best of this run so far '
            f'{top_found:.6f} vs saved {best_L:.6f}; {max(0, t_end - time.time()) / 60:.1f} min left')
    total = (first_L - best_L) / math.sqrt(n)
    log(f'n={n}: done after {rounds} rounds ({built} layouts, {finished} valid); '
        f'{first_L:.9f} -> {best_L:.9f} (+{total:.6f}); best new-layout side {top_found:.6f}')
    log('  best side by shape: ' + ', '.join(f'{s} {v:.6f}' if v < math.inf else f'{s} none valid'
                                            for s, v in sorted(shape_best.items(), key=lambda kv: kv[1])))
    return first_L, best_L


def run(args) -> None:
    """Run search-band on the chosen puzzles; dry run unless --apply.

    Args:
        args (argparse.Namespace): portfolio, n, top_gaps, seeds, list, backend, precision,
            shapes, candidates, polish, tol, steps, squeeze_seconds, minutes, workers, seed,
            watch, watch_frames, output and apply.

    Returns:
        None.

    Raises:
        SystemExit: if no puzzles were chosen.
    """
    port = load_portfolio(args.portfolio)
    if args.seeds:
        rows = rank_seeds(port, load_reference())
        print_table(rows, args.seeds, 0.005)
        targets = [r['n'] for r in rows[:args.seeds]]
    elif args.top_gaps:
        targets = top_gaps(port, args.top_gaps)
    elif args.n:
        targets = [int(x) for x in str(args.n).split(',') if x.strip()]
    else:
        raise SystemExit('Give --n (e.g. 335 or 335,592), --top-gaps K or --seeds K')
    targets = [n for n in targets if 2 <= n <= 1000 and math.isqrt(n) ** 2 != n]
    targets = apply_skip(targets, args)
    if not targets:
        raise SystemExit('No puzzles to search (perfect squares are skipped)')
    if args.list:
        print('Targets:', targets)
        return
    relaxer = None
    if args.backend == 'gpu':
        # Lazy import: basin_tf loads TensorFlow (optional, slow); only GPU runs need it.
        from squarepak.optimizers.basin_tf import relaxer_for, setup_gpu
        if not setup_gpu():
            print('WARNING: TensorFlow sees no GPU; relaxing on the CPU (slow). Use --backend cpu.', flush=True)
        relaxer = relaxer_for(int(getattr(args, 'precision', 32) or 32))
    viewer = None
    if args.watch:
        viewer = LiveView(every=1, save_dir=args.watch_frames)
    bits = int(getattr(args, 'precision', 32) or 32) if args.backend == 'gpu' else 64
    print(f'search-band: {len(targets)} puzzle(s) {targets[:12]}{" ..." if len(targets) > 12 else ""}; '
          f'{args.minutes:g} min each; backend {args.backend} ({bits}-bit); '
          f'{args.workers} CPU workers; '
          f'{"apply" if args.apply else "DRY RUN, add --apply to save"}', flush=True)
    rng = np.random.default_rng(args.seed)
    out = Path(args.output)
    out.parent.mkdir(parents=True, exist_ok=True)
    total = 0.0
    with out.open('w', newline='', encoding='utf-8') as fh, \
            make_pool(max(1, args.workers)) as pool:
        w = csv.writer(fh)
        w.writerow(['n', 'old_side', 'new_side', 'score_gain', 'blueprint', 'margin', 'round', 'seconds'])
        for k_target, n in enumerate(targets, 1):
            spin_status(f'search-band n={n} (puzzle {k_target}/{len(targets)})')
            first, best = search_one(n, port.get(n, grid(n)), args, pool, relaxer, rng, w, viewer,
                                     log=lambda s: print(s, flush=True))
            fh.flush()
            total += (first - best) / math.sqrt(n)
    print(f'search-band done: total gain {total:.6f}; report {out}'
          + ('' if args.apply else ' (dry run: nothing saved)'), flush=True)
    if total > 0 and args.apply:
        print('Next: python -m squarepak search-extend --apply, then export and certify.', flush=True)
    if viewer is not None:
        print('Close the plot window to exit.', flush=True)
        viewer.hold()
