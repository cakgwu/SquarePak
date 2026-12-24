"""V2.22 search-inherit: build n from a packing of n + k with k squares removed.

David Ellsworth's records on his squares-in-squares page were found this way: for example
n = 305 "starting from the latest s(306) ... with 1 square removed and 4 straightened",
then simulated annealing. A public Kaggle discussion of jammed large-n records adds two
observations: starts inherited from neighboring n land very close to the record, and one
competitor broke through only after throwing away starts with no rotated squares.

For each target n, search-inherit makes many such starts and finishes them exactly:

  1. Parents: your saved packings of n + k for each k in --from (default 1 and 2), and the
     same n + k from any --donors (other submissions, the Living Atlas, ...).
  2. A start removes k squares from a parent (around a random point, so they come out of
     one region) and straightens up to --straighten of the nearest tilted squares (turns
     them back to 0 degrees), then fits the result into the target box.
  3. Every start first goes straight to the exact fixed-angle LP (minimum side with the
     angles as they are). Then the batch is relaxed at the current side of n minus --gap
     (GPU or CPU Adam), copies that are trivial (no tilted square) or held up by a full
     line of upright squares as long as the box are thrown away (jazivxt's filter), and
     the rest get the float64 polish, the LP, and polish-angles' angle turns.
  4. A start counts if its exact side is below the saved side of n.
"""
from __future__ import annotations

import csv
import math
import time
from pathlib import Path

import numpy as np

from squarepak.optimizers.basin_core import polish_worker
from squarepak.optimizers.insert import (
    EPS,
    Workers,
    _valid,
    cpu_relax_worker,
    gather,
    line_block,
    lp_finish_worker,
    lp_turn_worker,
    lr_end,
    lr_start,
    parse_bands,
    side_of,
    staged_relax,
)
from squarepak.optimizers.splice import load_donors, origin
from squarepak.optimizers.squeeze import _fit_into, squeeze, to_arrays
from squarepak.portfolio.store import load_portfolio, save_best
from squarepak.skiplist import apply_skip
from squarepak.spinner import status as spin_status
from squarepak.validation.checks import validate

QUARTER = math.pi / 2
TILT = math.radians(1e-3)


def tilted(a: np.ndarray) -> np.ndarray:
    """Which squares are turned more than 0.001 degrees from upright (angles modulo 90 degrees).

    Args:
        a (numpy.ndarray): (n, 3) packing.

    Returns:
        numpy.ndarray: (n,) boolean mask.
    """
    t = np.asarray(a, float)[:, 2] % QUARTER
    return np.minimum(t, QUARTER - t) > TILT


def make_start(parent: np.ndarray, k: int, straighten: int, L: float, rng):
    """A start for n from a parent of n + k squares: remove k squares near a random point, straighten nearby tilted squares, fit into the box.

    The k squares are picked among the 3k nearest the point, so not always the same ones.

    Args:
        parent (numpy.ndarray): (n + k, 3) parent packing.
        k (int): squares to remove.
        straighten (int): up to this many tilted squares nearest the point are turned upright.
        L (float): box side to fit into.
        rng (numpy.random.Generator): random source.

    Returns:
        tuple[numpy.ndarray, str]: ((n, 3) start, tag describing what was done).
    """
    p = np.asarray(parent, float)
    center = p[rng.integers(len(p)), :2] + rng.normal(0, 0.5, 2)
    order = np.argsort(np.hypot(p[:, 0] - center[0], p[:, 1] - center[1]))
    # remove k of the squares nearest the point (picked among the nearest 3k, so not always the same ones)
    pool = order[:max(k, 3 * k)]
    drop = rng.choice(pool, size=k, replace=False)
    keep = np.setdiff1d(np.arange(len(p)), drop)
    a = p[keep].copy()
    s = int(rng.integers(0, straighten + 1)) if straighten > 0 else 0
    if s:
        tl = np.nonzero(tilted(a))[0]
        if len(tl):
            d = np.hypot(a[tl, 0] - center[0], a[tl, 1] - center[1])
            pick = tl[np.argsort(d)[:s]]
            a[pick, 2] = np.round(a[pick, 2] / QUARTER) * QUARTER
            s = len(pick)
        else:
            s = 0
    a = origin(a)
    side = max(np.ptp(a[:, 0]), np.ptp(a[:, 1])) + 1.0
    if side > L:
        a = _fit_into(a, L)
    return a, f'-{k}sq' + (f'+{s}straight' if s else '')


def trivial_or_blocked(a: np.ndarray, L: float) -> str | None:
    """Why a packing cannot beat side L, or None if it can.

    Args:
        a (numpy.ndarray): (n, 3) packing.
        L (float): side to beat.

    Returns:
        str | None: "no tilted square", "<k> upright squares on one <direction> line" (k
            upright squares on one line force a side of at least k), or None.
    """
    if not tilted(a).any():
        return 'no tilted square'
    d, k, _ = line_block(a)
    if k >= L - 1e-9:
        return f'{k} upright squares on one {d} line'
    return None


def inherit_one(n: int, cur: float, parents, args, pool: Workers, relaxer, rng, log=print):
    """Search one puzzle from parents with more squares: make starts, relax, polish, LP-finish, keep validated gains.

    Args:
        n (int): puzzle size.
        cur (float): current side.
        parents (list[tuple[str, int, numpy.ndarray]]): (name, k, (n + k, 3) array) per parent.
        args (argparse.Namespace): gap, batch, straighten, steps, lr settings, polish,
            lp_finish, lp_turn, lp_turn_seconds, lp_turn_within, keep_going, minutes,
            job_limit, squeeze_seconds, log_every and loosen.
        pool (Workers): CPU workers.
        relaxer (Relaxer | None): GPU relaxer, or None for the CPU backend.
        rng (numpy.random.Generator): random source.
        log (Callable[[str], None]): output function. Defaults to print.

    Returns:
        tuple[tuple[Packing, float, str] | None, int, dict]: ((packing, side, how) of the
            best improvement or None, rounds run, counters "starts" and "rejected").
    """
    L_t = cur - args.gap
    cap = cur - 1e-9
    best = None
    best_lp = math.inf
    stats = dict(starts=0, rejected=0)
    t_end = time.time() + args.minutes * 60
    rounds = 0

    def consider(sol, how):
        """Keep a candidate if it validates and beats the best so far (and the cap).

        Args:
            sol (numpy.ndarray): (n, 3) candidate.
            how (str): description of how it was made.

        Returns:
            None. Updates best in the enclosing function.
        """
        nonlocal best
        p, side = _valid(sol, f'inherit-{n}|{how}')
        if p is not None and side < cap and (best is None or side < best[1] - 1e-12):
            best = (p, side, how)
            log(f'  n={n}: round {rounds}: start at side {side:.9f} ({side - cur:+.2e}) via {how}')

    while time.time() < t_end:
        rounds += 1
        starts = []
        for _ in range(args.batch):
            name, k, par = parents[int(rng.integers(len(parents)))]
            a, tag = make_start(par, k, args.straighten, L_t, rng)
            if len(a) == n:
                starts.append((a, f'{name}{tag}'))
        stats['starts'] += len(starts)
        if not starts:
            break
        # 1. exact LP straight on every start (the parent's arrangement, squeezed, angles unchanged)
        direct, stopped = gather(pool, [pool.submit(lp_finish_worker, (a, cap)) for a, _ in starts],
                                 args.job_limit, log, f'n={n}: round {rounds}: direct LP')
        for r, (_, how) in zip(direct, starts):
            if r is None:
                continue
            arr, side, _ = r
            best_lp = min(best_lp, side)
            if arr is not None:
                consider(arr, how + '+LP')
        if best is not None and not args.keep_going:
            return best, rounds, stats
        # 2. relax the batch at the target side
        Zs = np.stack([a for a, _ in starts])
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
        # 3. jazivxt's filter: drop copies that are trivial or held up by a full upright line
        keep = []
        for k in np.argsort(E):
            if not np.isfinite(E[k]):
                continue
            why = trivial_or_blocked(Z[k], L_t)
            if why is None:
                keep.append(k)
            else:
                stats['rejected'] += 1
            if len(keep) >= args.polish:
                break
        if keep:
            pj = [pool.submit(polish_worker, (Z[k], L_t, EPS)) for k in keep]
            lj = [pool.submit(lp_finish_worker, (Z[k], cap)) for k in keep[:args.lp_finish]]
            sols, stopped = gather(pool, pj, args.job_limit, log, f'n={n}: round {rounds}: float64 polish')
            lps = [None] * len(lj) if stopped else gather(pool, lj, args.job_limit, log,
                                                          f'n={n}: round {rounds}: LP')[0]
            for s, k in zip(sols, keep):
                if s is not None:
                    consider(s, starts[k][1] + '+relax')
            near = []
            for r, k in zip(lps, keep):
                if r is None:
                    continue
                arr, side, _ = r
                best_lp = min(best_lp, side)
                if arr is not None:
                    consider(arr, starts[k][1] + '+relax+LP')
                elif side < cap + 1e-9 + args.lp_turn_within:
                    near.append((side, k))
            if args.lp_turn and near and best is None:
                near.sort()
                tj = [(pool.submit(lp_turn_worker, (Z[k], cap, args.lp_turn_seconds, int(rng.integers(1 << 30)))), k)
                      for _, k in near[:args.lp_turn]]
                t_res, _ = gather(pool, [f for f, _ in tj], args.lp_turn_seconds + args.job_limit, log,
                                  f'n={n}: round {rounds}: angle turns')
                for r, (_, k) in zip(t_res, tj):
                    if r is None:
                        continue
                    arr, side, _ = r
                    best_lp = min(best_lp, side)
                    if arr is not None:
                        consider(arr, starts[k][1] + '+relax+LP+turns')
        if best is not None and not args.keep_going:
            return best, rounds, stats
        if rounds % args.log_every == 0:
            log(f'  n={n}: round {rounds}: no improvement yet; {stats["starts"]} starts, {stats["rejected"]} '
                f'rejected as trivial or blocked; lowest relaxed energy {np.min(E):.2e}; best LP side '
                f'{best_lp:.9f} ({best_lp - cur:+.2e} from the current side); '
                f'{max(0.0, t_end - time.time()) / 60:.1f} min left')
    if best is None and math.isfinite(best_lp):
        log(f'  n={n}: closest start: LP side {best_lp:.9f} ({best_lp - cur:+.2e} from the current side)')
    return best, rounds, stats


def run(args) -> None:
    """Run search-inherit on the chosen puzzles; dry run unless --apply.

    Parents are the portfolio's n + k packings (k from --from) and, with --donors, donor
    packings of those sizes.

    Args:
        args (argparse.Namespace): portfolio, n, from_k, donors, straighten, backend,
            precision, gap, batch, steps, polish, lp_finish, lp_turn, lp_turn_seconds,
            lp_turn_within, keep_going, minutes, job_limit, squeeze_seconds, workers, seed,
            log_every, loosen, output and apply.

    Returns:
        None. Prints each improvement, writes a CSV report and, with --apply, saves.
    """
    port = load_portfolio(args.portfolio)
    targets = [n for n in (int(x) for x in parse_bands(args.n)) if 2 <= n <= 1000 and math.isqrt(n) ** 2 != n]
    targets = apply_skip(targets, args)
    ks = [int(x) for x in str(args.from_k).split(',') if x.strip()]
    donors = load_donors(args.donors) if args.donors else []
    relaxer = None
    if args.backend == 'gpu':
        # Lazy import: basin_tf loads TensorFlow (optional, slow); only GPU runs need it.
        from squarepak.optimizers.basin_tf import relaxer_for, setup_gpu
        if not setup_gpu():
            print('WARNING: TensorFlow sees no GPU; relaxing on the CPU through TensorFlow (slow). '
                  'Use --backend cpu.', flush=True)
        relaxer = relaxer_for(int(getattr(args, 'precision', 64) or 64))
    bits = int(getattr(args, 'precision', 64) or 64) if args.backend == 'gpu' else 64
    print(f'search-inherit: {len(targets)} puzzle(s); parents n+{",n+".join(map(str, ks))} from the portfolio'
          f'{" and " + str(len(donors)) + " donor source(s)" if donors else ""}; up to {args.straighten} squares '
          f'straightened; {args.minutes:g} min each; backend {args.backend} ({bits}-bit); batch {args.batch}; '
          f'{args.workers} CPU workers; {"apply" if args.apply else "DRY RUN, add --apply to save"}', flush=True)
    rng = np.random.default_rng(args.seed)
    out = Path(args.output)
    out.parent.mkdir(parents=True, exist_ok=True)
    total, improved = 0.0, 0
    with out.open('w', newline='', encoding='utf-8') as fh, Workers(args.workers) as pool:
        w = csv.writer(fh)
        w.writerow(['n', 'old_side', 'new_side', 'score_gain', 'how', 'rounds', 'starts', 'rejected', 'seconds'])
        for k_target, n in enumerate(targets, 1):
            spin_status(f'search-inherit n={n} (puzzle {k_target}/{len(targets)})')
            cur = side_of(port, n)
            parents = []
            for k in ks:
                m = n + k
                if m > 1000:
                    continue
                if m in port:
                    parents.append((f'n{m}', k, origin(to_arrays(port[m]))))
                for name, d in donors:
                    if m in d and len(d[m]) == m:
                        parents.append((f'{name}:n{m}', k, origin(np.asarray(d[m], float))))
            if not parents:
                print(f'n={n}: no parent packing of n+{",n+".join(map(str, ks))}; skipped', flush=True)
                continue
            print(f'n={n}: current side {cur:.9f}; {len(parents)} parent(s): '
                  + ', '.join(f'{nm} (side {max(np.ptp(a[:, 0]), np.ptp(a[:, 1])) + 1:.6f})' for nm, _, a in parents),
                  flush=True)
            t0 = time.time()
            res, rounds, st = inherit_one(n, cur, parents, args, pool, relaxer, rng,
                                          log=lambda s: print(s, flush=True))
            if res is None:
                print(f'n={n}: no improvement in {rounds} round(s) ({st["starts"]} starts, {st["rejected"]} '
                      f'rejected as trivial or blocked)', flush=True)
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
            print(f'n={n}: {cur:.9f} -> {side:.9f} (+{gain:.3e}) via {how}{"; saved" if saved else ""}', flush=True)
            w.writerow([n, f'{cur:.12f}', f'{side:.12f}', f'{gain:.6e}', how, rounds, st['starts'],
                        st['rejected'], f'{time.time() - t0:.0f}'])
            fh.flush()
    print(f'search-inherit done: {improved} of {len(targets)} puzzle(s) improved; total gain {total:.6e}; '
          f'report {out}' + ('' if args.apply else ' (dry run: nothing saved)'), flush=True)
    if improved and args.apply:
        print('Next: search-extend --apply (a better n can also help smaller n), then export and certify --fix.',
              flush=True)
