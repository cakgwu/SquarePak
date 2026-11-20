"""V2.19 polish-angles: fixed-angle LP plus angle-class trials on saved packings.

Runs one puzzle per CPU worker, each for --minutes, and saves any packing that
is smaller and passes the exact validator (with --apply).
"""
from __future__ import annotations

import csv
import math
from concurrent.futures import ProcessPoolExecutor, as_completed
from pathlib import Path

import numpy as np

from squarepak.geometry.core import enclosing_side
from squarepak.optimizers.basin import load_reference, top_gaps
from squarepak.optimizers.lp_polish import polish_worker
from squarepak.optimizers.squeeze import from_arrays, to_arrays
from squarepak.portfolio.store import load_portfolio, save_best
from squarepak.validation.checks import validate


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
        targets = [int(x) for x in str(args.n).split(',') if x.strip()]
    else:
        raise SystemExit('Give --n, --top-gaps K, --seeds K or --all')
    targets = [n for n in targets if n in port and math.isqrt(n) ** 2 != n]
    print(f'polish-angles: {len(targets)} puzzle(s); {args.minutes:g} min each; {args.workers} workers; '
          f'{"apply" if args.apply else "DRY RUN, add --apply to save"}', flush=True)
    out = Path(args.output)
    out.parent.mkdir(parents=True, exist_ok=True)
    total = 0.0
    with out.open('w', newline='', encoding='utf-8') as fh, ProcessPoolExecutor(max(1, args.workers)) as pool:
        w = csv.writer(fh)
        w.writerow(['n', 'old_side', 'new_side', 'score_gain', 'saved'])
        futs = {pool.submit(polish_worker, (n, to_arrays(port[n]), args.minutes * 60, args.seed + n)): n
                for n in targets}
        for f in as_completed(futs):
            n = futs[f]
            try:
                _, arr, L, lines = f.result()
            except Exception as e:
                print(f'n={n}: failed ({e})', flush=True)
                continue
            old = enclosing_side(port[n])
            p = from_arrays(arr, port[n].source.split('|')[0] + '|lp')
            v = validate(p, tolerance=0.0)
            if v.valid and v.side < old - 1e-12:
                gain = (old - v.side) / math.sqrt(n)
                saved = bool(save_best(p, args.portfolio)) if args.apply else False
                total += gain
                print(f'n={n}: {old:.12f} -> {v.side:.12f} (+{gain:.3e}){" saved" if saved else ""}', flush=True)
                w.writerow([n, f'{old:.12f}', f'{v.side:.12f}', f'{gain:.3e}', saved])
            else:
                print(f'n={n}: no gain ({old:.12f}; LP {L:.12f}{"" if v.valid else ", invalid"})', flush=True)
            fh.flush()
    print(f'polish-angles done: total gain {total:.3e}; report {out}', flush=True)
