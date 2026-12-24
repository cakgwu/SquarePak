"""CLI driver for V2.9 search-squeeze. Dry run unless --apply."""
from __future__ import annotations

import csv
import math
import time
from pathlib import Path

from squarepak.geometry.core import enclosing_side
from squarepak.interrupt import completed, make_pool
from squarepak.optimizers.squeeze import improve, improve_worker, monotone_fill
from squarepak.packing.grid import grid
from squarepak.portfolio.store import load_portfolio, save_best
from squarepak.skiplist import apply_skip
from squarepak.validation.checks import validate


def _score(port, lo, hi):
    """Sum of the score terms of the portfolio over n = lo ... hi.

    Args:
        port (dict[int, Packing]): packings for every n in the range.
        lo (int): first n.
        hi (int): last n.

    Returns:
        float: the partial score.
    """
    return sum(enclosing_side(port[n]) / math.sqrt(n) - 1 for n in range(lo, hi + 1))


def run(args) -> None:
    """Run the squeeze command: monotone fill and/or per-puzzle squeeze passes over a range of n.

    Args:
        args (argparse.Namespace): start_n and end_n (puzzle range), portfolio (folder),
            monotone (bool, first take the best larger packing with squares removed), passes
            (int, squeeze passes), order (puzzle order within a pass), time_per_n (seconds
            per puzzle), seeds (starts per neighbor packing), seed (random seed), workers
            (int, processes), output (report file), verbose (bool) and apply (bool, save).

    Returns:
        None. Prints each improvement and, with --apply, saves them.

    Raises:
        ValueError: for an invalid puzzle range.
    """
    if not 1 <= args.start_n <= args.end_n <= 1000:
        raise ValueError('Invalid puzzle range')
    stored = load_portfolio(args.portfolio)
    port = {n: stored.get(n, grid(n)) for n in range(1, 1001)}
    lo, hi = args.start_n, args.end_n
    print(f'Portfolio: {len(stored)} stored puzzles; range {lo}-{hi} '
          f'score {_score(port, lo, hi):.9f} (local estimate)', flush=True)
    improved: dict[int, tuple[str, float, float]] = {}

    if args.monotone:
        for n, p in monotone_fill(port).items():
            old = enclosing_side(port[n])
            port[n] = p
            improved[n] = ('monotone', old, enclosing_side(p))
            if args.apply:
                save_best(p, args.portfolio)
        print(f'Monotone fill: {len(improved)} puzzles improved', flush=True)

    targets = [n for n in range(lo, hi + 1) if not math.isqrt(n) ** 2 == n]
    targets = apply_skip(targets, args)
    if args.order == 'desc':
        targets.reverse()
    report = Path(args.output)
    report.parent.mkdir(parents=True, exist_ok=True)
    t0 = time.time()
    with report.open('w', newline='', encoding='utf-8') as fh:
        w = csv.writer(fh)
        w.writerow(['pass', 'n', 'old_side', 'new_side', 'method', 'score_gain', 'seconds'])
        for n, (m, a, b) in sorted(improved.items()):
            w.writerow([0, n, f'{a:.12f}', f'{b:.12f}', m, f'{(a - b) / math.sqrt(n):.12f}', 0])
        for pass_no in range(1, args.passes + 1):
            gained = 0
            workers = max(1, args.workers)
            eta = len(targets) * args.time_per_n / workers / 60
            print(f'Pass {pass_no}: {len(targets)} puzzles on {workers} worker(s), '
                  f'about {eta:.0f} min', flush=True)

            def stream():
                """Yield (n, result) for every target puzzle as it finishes (parallel if workers > 1).

                Yields:
                    tuple[int, object]: (n, the improve()/improve_worker() result for that n).
                """
                if workers > 1:
                    with make_pool(workers) as ex:
                        futures = {ex.submit(improve_worker, (
                            n, {k: port[k] for k in (n - 1, n, n + 1) if k in port},
                            args.time_per_n, args.seeds, args.seed + 7919 * pass_no + n)): n
                            for n in targets}
                        for fut in completed(futures):
                            yield futures[fut], fut.result()
                else:
                    for n in targets:
                        yield n, improve(n, port, time_limit=args.time_per_n,
                                         seeds_per_neighbor=args.seeds,
                                         seed=args.seed + 7919 * pass_no + n)

            for done, (n, r) in enumerate(stream(), 1):
                if r.packing is not None and r.best_side < enclosing_side(port[n]) - 1e-9 \
                        and validate(r.packing, tolerance=0.0).valid:
                    old = enclosing_side(port[n])
                    port[n] = r.packing
                    improved[n] = (r.method, improved.get(n, ('', old, 0))[1], r.best_side)
                    gained += 1
                    if args.apply:
                        save_best(r.packing, args.portfolio)   # save now; survives Ctrl+C
                    gain = (old - r.best_side) / math.sqrt(n)
                    w.writerow([pass_no, n, f'{old:.12f}', f'{r.best_side:.12f}', r.method,
                                f'{gain:.12f}', f'{r.seconds:.1f}'])
                    fh.flush()
                    print(f'pass {pass_no} n={n}: {old:.9f} -> {r.best_side:.9f} '
                          f'via {r.method} (+{gain:.6f})', flush=True)
                elif args.verbose:
                    print(f'pass {pass_no} n={n}: no gain ({r.seconds:.1f}s)', flush=True)
                if done % 10 == 0 or done == len(targets):
                    print(f'  ... {done}/{len(targets)} done, {gained} improved, '
                          f'{time.time() - t0:.0f}s elapsed', flush=True)
            print(f'Pass {pass_no}: {gained} improved; range score {_score(port, lo, hi):.9f}; '
                  f'{time.time() - t0:.0f}s elapsed', flush=True)
            if gained == 0:
                break

    saved = len(improved) if args.apply else 0
    total = sum(enclosing_side(port[n]) / math.sqrt(n) - 1 for n in range(1, 1001))
    print(f'Done: {len(improved)} puzzles improved; saved={saved} '
          f'({"applied" if args.apply else "dry run, add --apply to save"}); '
          f'full score estimate {total:.9f}; report={report}', flush=True)
