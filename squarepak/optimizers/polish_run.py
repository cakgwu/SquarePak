"""V2.19 polish-angles: fixed-angle LP plus angle-class trials on saved packings.

Runs one puzzle per CPU worker, each for --minutes, and saves any packing that
is smaller and passes the exact validator (with --apply).
"""
from __future__ import annotations

import csv
import math
import time
from collections import deque
from concurrent.futures import (
    FIRST_COMPLETED,
    TimeoutError as FuturesTimeout,
    wait,
)
from concurrent.futures.process import BrokenProcessPool
from pathlib import Path

from squarepak.geometry.core import enclosing_side
from squarepak.interrupt import TICK, make_pool, wait_result
from squarepak.optimizers.basin import load_reference, top_gaps
from squarepak.optimizers.lp_polish import polish_worker
from squarepak.optimizers.seeds import rank_seeds
from squarepak.optimizers.squeeze import from_arrays, to_arrays
from squarepak.portfolio.store import load_portfolio, save_best
from squarepak.skiplist import apply_skip
from squarepak.spinner import status as spin_status
from squarepak.validation.checks import validate


def parse_n(spec: str) -> list[int]:
    """Parse a puzzle list: "335", "335,592", ranges like "330-1000", or mixtures.

    Args:
        spec (str): the list text.

    Returns:
        list[int]: puzzle sizes in the order given (ranges expanded).
    """
    out = []
    for part in str(spec).split(','):
        part = part.strip()
        if not part:
            continue
        if '-' in part:
            a, b = part.split('-', 1)
            out += list(range(int(a), int(b) + 1))
        else:
            out.append(int(part))
    return out


class _Hung(Exception):
    """Raised inside the run loop when a puzzle runs past the hang limit."""


def _kill(pool):
    """Stop every worker process of a pool at once (a hung LP does not stop by itself).

    Args:
        pool (concurrent.futures.ProcessPoolExecutor): the pool.

    Returns:
        None.
    """
    for proc in list(getattr(pool, '_processes', {}).values()):
        try:
            proc.kill()
        except Exception:
            pass
    pool.shutdown(wait=False, cancel_futures=True)


def _single(job, limit):
    """Run one puzzle in its own one-worker pool, with a time limit.

    Args:
        job (tuple): arguments for polish_worker.
        limit (float): seconds before the puzzle counts as hung.

    Returns:
        tuple[object, str]: (the polish_worker result or None, "ok", "crashed" or "hung").
    """
    pool = make_pool(1)
    try:
        return wait_result(pool.submit(polish_worker, job), limit), 'ok'
    except BrokenProcessPool:
        return None, 'crashed'
    except FuturesTimeout:
        _kill(pool)
        return None, 'hung'
    finally:
        pool.shutdown(wait=False, cancel_futures=True)


def run(args) -> None:
    """Run polish-angles: one puzzle per CPU worker for --minutes; save smaller validated packings with --apply.

    Puzzles come from --n, --all, --top-gaps K or --seeds K. If a worker process dies, the
    puzzles that were running are retried one at a time in their own worker; a puzzle still
    running after the hang limit is stopped and skipped (its saved packing is unchanged).

    Args:
        args (argparse.Namespace): portfolio, n, all, top_gaps, seeds, minutes, workers,
            seed, margin, deltas, bin_deg, trust, single_upright, hang_limit, output and apply.

    Returns:
        None. Prints each result and writes a CSV report to --output.

    Raises:
        SystemExit: if no puzzles were chosen.
    """
    port = load_portfolio(args.portfolio)
    if args.seeds:
        targets = [r['n'] for r in rank_seeds(port, load_reference())[:args.seeds]]
    elif args.top_gaps:
        targets = top_gaps(port, args.top_gaps)
    elif args.all:
        targets = [n for n in range(2, 1001) if n in port and math.isqrt(n) ** 2 != n]
    elif args.n:
        targets = parse_n(args.n)
    else:
        raise SystemExit('Give --n (e.g. 335, 335,592 or 330-1000), --top-gaps K, --seeds K or --all')
    targets = [n for n in targets if n in port and math.isqrt(n) ** 2 != n]
    targets = apply_skip(targets, args)
    print(f'polish-angles: {len(targets)} puzzle(s); {args.minutes:g} min each; {args.workers} workers; '
          f'pair margin {getattr(args, "margin", None) or 1e-9:g}; '
          f'{"apply" if args.apply else "DRY RUN, add --apply to save"}', flush=True)
    opts = {}
    if getattr(args, 'deltas', None):
        opts['deltas'] = tuple(float(x) for x in str(args.deltas).split(',') if x.strip())
    if getattr(args, 'bin_deg', None):
        opts['bin_deg'] = float(args.bin_deg)
    if getattr(args, 'trust', None):
        opts['trust'] = float(args.trust)
    if getattr(args, 'single_upright', False):
        opts['single_upright'] = True
    if opts:
        print(f'  options: {opts}', flush=True)
    out = Path(args.output)
    out.parent.mkdir(parents=True, exist_ok=True)
    totals = {'gain': 0.0, 'done': 0}
    skipped = []
    # A puzzle still running this long after it started is treated as hung, stopped and skipped.
    limit = 60.0 * (args.hang_limit if getattr(args, 'hang_limit', None) else 2 * args.minutes + 2)
    with out.open('w', newline='', encoding='utf-8') as fh:
        w = csv.writer(fh)
        w.writerow(['n', 'old_side', 'new_side', 'score_gain', 'saved'])

        def job(n):
            """polish_worker arguments for puzzle n.

            Args:
                n (int): puzzle size.

            Returns:
                tuple: (n, array, seconds, seed, margin, options).
            """
            return (n, to_arrays(port[n]), args.minutes * 60, args.seed + n, getattr(args, 'margin', None), opts)

        def handle(n, result):
            """Report one finished puzzle and save it if it validates and is smaller.

            Args:
                n (int): puzzle size.
                result (tuple): polish_worker output (n, array, side, log lines).

            Returns:
                None.
            """
            totals['done'] += 1
            _, arr, L, lines = result
            old = enclosing_side(port[n])
            p = from_arrays(arr, port[n].source.split('|')[0] + '|lp')
            v = validate(p, tolerance=0.0)
            prefix = f'[{totals["done"]}/{len(targets)}] '
            if v.valid and v.side < old - 1e-12:
                gain = (old - v.side) / math.sqrt(n)
                saved = bool(save_best(p, args.portfolio)) if args.apply else False
                totals['gain'] += gain
                print(f'{prefix}n={n}: {old:.12f} -> {v.side:.12f} (+{gain:.3e}){" saved" if saved else ""}', flush=True)
                w.writerow([n, f'{old:.12f}', f'{v.side:.12f}', f'{gain:.3e}', saved])
            else:
                print(f'{prefix}n={n}: no gain ({old:.12f}; LP {L:.12f}{"" if v.valid else ", invalid"})', flush=True)
            fh.flush()

        pending = deque(targets)
        while pending:
            # Keep at most `workers` puzzles in flight, so if a worker dies or hangs we know which
            # puzzles were running: a dead worker's puzzles are retried one at a time, a hung
            # puzzle is stopped and skipped, and the rest carry on.
            suspects = []
            pool = make_pool(max(1, args.workers))
            running, started = {}, {}
            try:
                while pending or running:
                    while pending and len(running) < max(1, args.workers):
                        n = pending.popleft()
                        f = pool.submit(polish_worker, job(n))
                        running[f], started[f] = n, time.time()
                    spin_status(f'polish-angles: {totals["done"]}/{len(targets)} puzzles done, {len(running)} running')
                    finished, _ = wait(running, timeout=TICK, return_when=FIRST_COMPLETED)   # short, so Ctrl+C is seen
                    for f in finished:
                        n = running[f]
                        try:
                            result = f.result()          # BrokenProcessPool leaves n in `running`
                        except BrokenProcessPool:
                            raise
                        except Exception as e:
                            running.pop(f)
                            totals['done'] += 1
                            print(f'n={n}: failed ({e})', flush=True)
                            continue
                        running.pop(f)
                        handle(n, result)
                    now = time.time()
                    hung = [f for f in running if now - started[f] > limit]
                    if hung:
                        raise _Hung([running[f] for f in hung])
            except BrokenProcessPool:
                suspects = sorted(running.values())
                print(f'A worker process died while puzzles {suspects} were running; '
                      f'restarting the workers and retrying those one at a time.', flush=True)
                _kill(pool)
            except _Hung as h:
                hung_ns = sorted(h.args[0])
                others = sorted(n for n in running.values() if n not in hung_ns)
                _kill(pool)
                for n in hung_ns:
                    totals['done'] += 1
                    skipped.append(n)
                    print(f'n={n}: still running after {limit / 60:.1f} min; stopped and skipped '
                          f'(saved packing unchanged)', flush=True)
                pending.extendleft(reversed(others))     # interrupted puzzles go again first
            finally:
                pool.shutdown(wait=False, cancel_futures=True)
            for n in suspects:
                result, what = _single(job(n), limit)
                if what == 'ok' and result is not None:
                    handle(n, result)
                else:
                    totals['done'] += 1
                    skipped.append(n)
                    reason = 'worker died again on this puzzle' if what == 'crashed' else \
                        f'still running after {limit / 60:.1f} min'
                    print(f'n={n}: {reason}; skipped (saved packing unchanged)', flush=True)
    print(f'polish-angles done: total gain {totals["gain"]:.3e}; report {out}'
          + (f'; skipped (crashed or hung): {sorted(skipped)}' if skipped else ''), flush=True)
