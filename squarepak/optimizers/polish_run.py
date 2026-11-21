"""V2.19 polish-angles: fixed-angle LP plus angle-class trials on saved packings.

Runs one puzzle per CPU worker, each for --minutes, and saves any packing that
is smaller and passes the exact validator (with --apply).
"""
from __future__ import annotations

import csv
import math
from collections import deque
from concurrent.futures import FIRST_COMPLETED, ProcessPoolExecutor, wait
from concurrent.futures.process import BrokenProcessPool
from pathlib import Path

import numpy as np

from squarepak.geometry.core import enclosing_side
from squarepak.optimizers.basin import load_reference, top_gaps
from squarepak.optimizers.lp_polish import polish_worker
from squarepak.optimizers.squeeze import from_arrays, to_arrays
from squarepak.portfolio.store import load_portfolio, save_best
from squarepak.validation.checks import validate


def parse_n(spec: str) -> list[int]:
    """'335', '335,592' or ranges like '330-1000' (and mixtures)."""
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


def _single(job):
    """Run one puzzle in its own one-worker pool; returns (result, crashed)."""
    try:
        with ProcessPoolExecutor(max_workers=1) as pool:
            return pool.submit(polish_worker, job).result(), False
    except BrokenProcessPool:
        return None, True


def run(args) -> None:
    port = load_portfolio(args.portfolio)
    if args.seeds:
        from squarepak.optimizers.seeds import rank_seeds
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
    with out.open('w', newline='', encoding='utf-8') as fh:
        w = csv.writer(fh)
        w.writerow(['n', 'old_side', 'new_side', 'score_gain', 'saved'])

        def job(n):
            return (n, to_arrays(port[n]), args.minutes * 60, args.seed + n, getattr(args, 'margin', None), opts)

        def handle(n, result):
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
            # Keep at most `workers` puzzles in flight, so if a worker dies we know which
            # puzzles were running: they are retried one at a time, the rest carry on.
            suspects = []
            pool = ProcessPoolExecutor(max_workers=max(1, args.workers))
            running = {}
            try:
                while pending or running:
                    while pending and len(running) < max(1, args.workers):
                        n = pending.popleft()
                        running[pool.submit(polish_worker, job(n))] = n
                    finished, _ = wait(running, return_when=FIRST_COMPLETED)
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
            except BrokenProcessPool:
                suspects = sorted(running.values())
                print(f'A worker process died while puzzles {suspects} were running; '
                      f'restarting the workers and retrying those one at a time.', flush=True)
            finally:
                pool.shutdown(wait=False, cancel_futures=True)
            for n in suspects:
                result, crashed = _single(job(n))
                if crashed:
                    totals['done'] += 1
                    skipped.append(n)
                    print(f'n={n}: worker died again on this puzzle; skipped (saved packing unchanged)', flush=True)
                elif result is not None:
                    handle(n, result)
    print(f'polish-angles done: total gain {totals["gain"]:.3e}; report {out}'
          + (f'; skipped after repeated crashes: {skipped}' if skipped else ''), flush=True)
