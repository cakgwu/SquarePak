"""V2.15 search-basin: perturbation basin hopping on chosen puzzles.

For each puzzle n, within --minutes:
  1. pick a target side L_try = best_side - delta (delta from a ladder),
  2. make a batch of perturbed copies of the best packing (structural moves:
     jitter, region shake, swap, block rotation, remove-and-reinsert), scaled
     into an L_try box,
  3. relax the batch:  --backend gpu  Adam on the GPU (basin_tf), then the
                                      lowest-energy copies go on
                       --backend cpu  every copy goes straight to step 4,
  4. polish on the CPU workers in float64 (squeeze.solve_at) with the
     inflated-square feasibility proof, then the exact SAT validator,
  5. keep the smallest valid side; on success, squeeze it further (bisection).
Each improvement is saved at once with --apply.
"""
from __future__ import annotations

import csv
import json
import math
import time
from pathlib import Path

import numpy as np

from squarepak.geometry.core import enclosing_side
from squarepak.interrupt import make_pool, map_polled
from squarepak.optimizers.basin_core import make_batch, polish_worker
from squarepak.optimizers.seeds import print_table, rank_seeds
from squarepak.optimizers.squeeze import from_arrays, squeeze, to_arrays
from squarepak.packing.grid import grid
from squarepak.portfolio.store import load_portfolio, save_best
from squarepak.skiplist import apply_skip
from squarepak.spinner import status as spin_status
from squarepak.validation.checks import validate
from squarepak.visualization.live import LiveView

DELTAS = (0.0005, 0.001, 0.002, 0.004, 0.008, 0.016)
EPS = 2e-7
REFERENCE = Path(__file__).resolve().parent.parent / 'data' / 'best_known.json'


def load_reference() -> dict[int, dict]:
    """Best-known sides per puzzle from the bundled reference file (empty if missing).

    Returns:
        dict[int, dict]: n -> {"best": side, ...}.
    """
    if not REFERENCE.exists():
        return {}
    return {int(k): v for k, v in json.loads(REFERENCE.read_text(encoding='utf-8')).items()}


def top_gaps(port, k: int) -> list[int]:
    """The k puzzles where the portfolio is furthest behind the best-known side (in score units).

    Args:
        port (dict[int, Packing]): portfolio by n.
        k (int): how many to return.

    Returns:
        list[int]: puzzle sizes, largest gap first (perfect squares and gaps below 1e-6 skipped).

    Raises:
        SystemExit: if the reference file is missing.
    """
    ref = load_reference()
    if not ref:
        raise SystemExit(f'No reference data at {REFERENCE}')
    gaps = []
    for n, r in ref.items():
        if n > 1000 or math.isqrt(n) ** 2 == n:
            continue
        mine = enclosing_side(port[n]) if n in port else float(math.ceil(math.sqrt(n)))
        g = (mine - r['best']) / math.sqrt(n)
        if g > 1e-6:
            gaps.append((g, n))
    return [n for _, n in sorted(gaps, reverse=True)[:k]]


def _valid_side(sol: np.ndarray, source: str):
    """Validate an (n, 3) array strictly.

    Args:
        sol (numpy.ndarray): rows x, y, angle.
        source (str): provenance label.

    Returns:
        tuple[Packing | None, float]: (packing, side) if valid, else (None, inf).
    """
    p = from_arrays(sol, source)
    v = validate(p, tolerance=0.0)
    return (p, v.side) if v.valid else (None, math.inf)


def search_one(n: int, start, args, pool, relaxer, rng, writer, log=print, viewer=None) -> tuple[float, float]:
    """Basin hopping on one puzzle for --minutes: perturb, relax at a smaller side, polish, keep validated gains.

    Each round picks a target side best - delta (delta from the DELTAS ladder), relaxes a
    batch of perturbed copies there (GPU) or uses them directly (CPU), and polishes the
    best ones on the CPU workers with float64 L-BFGS and the feasibility proof.

    Args:
        n (int): puzzle size.
        start (Packing): starting packing.
        args (argparse.Namespace): minutes, backend, batch, steps and polish settings.
        pool (concurrent.futures.Executor): CPU workers for the polish.
        relaxer (Relaxer | None): GPU relaxer, or None for the CPU backend.
        rng (numpy.random.Generator): random source.
        writer (csv.writer): report writer (one row per improvement).
        log (Callable[[str], None]): output function. Defaults to print.
        viewer (LiveView | None): live picture, or None. Defaults to None.

    Returns:
        tuple[float, float]: (starting side, best side found).
    """
    best_p = start
    best_a = to_arrays(start)
    best_L = enclosing_side(start)
    first_L = best_L
    t_end = time.time() + args.minutes * 60
    rounds = tried = 0
    wins = {d: 0 for d in DELTAS}
    log(f'n={n}: start {best_L:.9f}, {args.minutes:g} min, backend {args.backend}')
    while time.time() < t_end:
        rounds += 1
        d = float(rng.choice(DELTAS))
        L_try = best_L - d
        if L_try <= math.sqrt(n):
            continue
        if relaxer is not None:
            Zs, names = make_batch(best_a, L_try, args.batch, rng)
            Z, E = relaxer.relax(Zs, L_try, 0.5 * (1 + EPS), steps=args.steps)
            order = [k for k in np.argsort(E)[:args.polish] if np.isfinite(E[k])]
            cands = [(Z[k], names[k]) for k in order]
        else:
            Zs, names = make_batch(best_a, L_try, args.polish, rng)
            cands = list(zip(Zs, names))
        if viewer is not None and cands:
            viewer.update(n, rounds, best_a, best_L, cands[0][0], L_try, cands[0][1], d)
        tried += len(cands)
        sols = list(map_polled(pool, polish_worker, [(c, L_try, EPS) for c, _ in cands]))
        found = None
        for sol, (_, nm) in zip(sols, cands):
            if sol is None:
                continue
            p, side = _valid_side(sol, f'basin-{n}|{nm}')
            if p is not None and side < best_L - 1e-9 and (found is None or side < found[1]):
                found = (p, side, nm)
        if found is not None:
            p, side, nm = found
            wins[d] += 1
            # Lock in the new basin: bisect the side further with the CPU squeeze.
            budget = max(0.0, min(30.0, t_end - time.time()))
            if budget > 2:
                r = squeeze(p, time_limit=budget, seed=int(rng.integers(1 << 30)))
                if r.packing is not None and r.best_side < side - 1e-9 and validate(r.packing, 0.0).valid:
                    p, side = r.packing, r.best_side
            gain = (best_L - side) / math.sqrt(n)
            saved = bool(save_best(p, args.portfolio)) if args.apply else False
            log(f'  n={n} round {rounds}: {best_L:.9f} -> {side:.9f} (+{gain:.6f}) '
                f'via {nm}, delta {d}{" saved" if saved else ""}')
            writer.writerow([n, f'{best_L:.12f}', f'{side:.12f}', f'{gain:.12f}', nm, d, rounds,
                             f'{time.time() - (t_end - args.minutes * 60):.0f}'])
            best_p, best_a, best_L = p, to_arrays(p), side
            if viewer is not None:
                viewer.update(n, rounds, best_a, best_L, None, L_try, nm, d, improved=True)
        elif rounds % 10 == 0:
            left = max(0, t_end - time.time())
            log(f'  n={n} round {rounds}: no gain yet; best {best_L:.9f}; '
                f'{tried} candidates polished; {left / 60:.1f} min left')
    total = (first_L - best_L) / math.sqrt(n)
    log(f'n={n}: done after {rounds} rounds; {first_L:.9f} -> {best_L:.9f} (+{total:.6f})'
        + (f'; successful deltas {dict((k, v) for k, v in wins.items() if v)}' if total > 0 else ''))
    return first_L, best_L


def run(args) -> None:
    """Run search-basin (or its --self-test) on the chosen puzzles; dry run unless --apply.

    Puzzles come from --n, --top-gaps K (furthest behind the reference) or --seeds K
    (seed ranking for search-extend).

    Args:
        args (argparse.Namespace): self_test, precision, portfolio, n, top_gaps, seeds,
            seed_probe, include_records, list, backend (gpu/cpu), batch, steps, polish,
            minutes, workers, seed, watch_every, watch_frames, output and apply.

    Returns:
        None.

    Raises:
        SystemExit: after --self-test or --list, or if no puzzles were chosen.
    """
    if args.self_test:
        # Lazy import: basin_tf loads TensorFlow (optional, slow); only GPU runs need it.
        from squarepak.optimizers.basin_tf import self_test
        raise SystemExit(0 if self_test(int(getattr(args, 'precision', 32) or 32)) else 1)
    port = load_portfolio(args.portfolio)
    if getattr(args, 'seeds', 0):
        rows = rank_seeds(port, load_reference(), probe=args.seed_probe,
                          include_records=args.include_records)
        print_table(rows, args.seeds, args.seed_probe)
        if args.list:
            raise SystemExit(0)
        targets = [r['n'] for r in rows[:args.seeds]]
    elif args.top_gaps:
        targets = top_gaps(port, args.top_gaps)
        if args.list:
            print('Top gaps:', targets)
            raise SystemExit(0)
    elif args.n:
        targets = [int(x) for x in str(args.n).split(',') if x.strip()]
    else:
        raise SystemExit('Give --n (e.g. 335 or 335,644), --top-gaps K or --seeds K')
    targets = [n for n in targets if 2 <= n <= 1000 and math.isqrt(n) ** 2 != n]
    targets = apply_skip(targets, args)
    if not targets:
        raise SystemExit('No puzzles to search (perfect squares are skipped)')

    relaxer = None
    if args.backend == 'gpu':
        # Lazy import: basin_tf loads TensorFlow (optional, slow); only GPU runs need it.
        from squarepak.optimizers.basin_tf import relaxer_for, setup_gpu
        gpus = setup_gpu()
        if not gpus:
            print('WARNING: TensorFlow sees no GPU; the gpu backend will run on the CPU (slow). '
                  'Run --self-test, or use --backend cpu.', flush=True)
        relaxer = relaxer_for(int(getattr(args, 'precision', 32) or 32))
    bits = int(getattr(args, 'precision', 32) or 32) if args.backend == 'gpu' else 64
    print(f'search-basin: {len(targets)} puzzle(s) {targets[:12]}{" ..." if len(targets) > 12 else ""}; '
          f'{args.minutes:g} min each; backend {args.backend} ({bits}-bit); batch {args.batch if relaxer else args.polish}; '
          f'{args.workers} CPU workers; {"apply" if args.apply else "DRY RUN, add --apply to save"}', flush=True)

    rng = np.random.default_rng(args.seed)
    viewer = None
    if getattr(args, 'watch', False):
        viewer = LiveView(every=args.watch_every, save_dir=args.watch_frames)
    out = Path(args.output)
    out.parent.mkdir(parents=True, exist_ok=True)
    total = 0.0
    with out.open('w', newline='', encoding='utf-8') as fh, \
            make_pool(max(1, args.workers)) as pool:
        w = csv.writer(fh)
        w.writerow(['n', 'old_side', 'new_side', 'score_gain', 'move', 'delta', 'round', 'seconds'])
        for k_target, n in enumerate(targets, 1):
            spin_status(f'search-basin n={n} (puzzle {k_target}/{len(targets)})')
            start = port.get(n, grid(n))
            first, best = search_one(n, start, args, pool, relaxer, rng, w,
                                     log=lambda s: print(s, flush=True), viewer=viewer)
            fh.flush()
            total += (first - best) / math.sqrt(n)
    print(f'search-basin done: total gain {total:.6f}; report {out}'
          + ('' if args.apply else ' (dry run: nothing saved)'), flush=True)
    if total > 0 and args.apply:
        print('Next: python -m squarepak search-extend --apply, then export and certify.', flush=True)
    if viewer is not None:
        print('Close the plot window to exit.', flush=True)
        viewer.hold()
