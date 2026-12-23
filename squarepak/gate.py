"""V2.24 gate: a final GREEN / RED check of a submission CSV before you upload it.

Modeled on GeiserX's tools/gate.py (github.com/GeiserX/squares-in-squares): it checks,
and never submits.

  * format: the header is exactly id,n,square_id,x,y,angle; ids run 0, 1, 2, ... with no gap;
    every value is a finite number;
  * completeness: every n from 1 to 1000 is present, with exactly n rows and square_ids
    0 .. n-1, each once;
  * feasibility: every puzzle passes Kaggle's official metric both on the strings as written
    and on their float64 reading (what Kaggle actually loads), as in certify;
  * score: the total of the official scores, and, with --best, that it is below your best.

Writes <out>/GREEN or <out>/RED (and removes the other) plus <out>/gate-report.txt.
"""
from __future__ import annotations

import csv
import math
import time
from collections import defaultdict
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

from squarepak.certify import _load_metric, check
from squarepak.spinner import status as spin_status


def _job(args):
    """Worker job: check one puzzle with the official metric (strings and float64).

    Args:
        args (tuple): (metric_path: str, n: int, rows: list[dict]).

    Returns:
        tuple[int, float, str]: (n, score term, reason; "ok" if both readings pass).
    """
    metric_path, n, rows = args
    m = _load_metric(metric_path)
    sc, L, reason = check(m, n, rows)
    return n, sc, reason


def run(args) -> None:
    """Run gate: the final GREEN/RED check of a submission CSV. Never submits.

    Checks the header, consecutive ids, all puzzles 1 ... n_max with square_ids 0 ... n-1,
    finite values, both readings of every puzzle with the official metric, and (with
    --best) that the total is below your best.

    Args:
        args (argparse.Namespace): input (submission CSV), metric (official metric file),
            best (float or None, your best score), out (output folder), workers (int) and
            n_max (int, hidden, default 1000).

    Returns:
        None. Writes <out>/GREEN or <out>/RED and <out>/gate-report.txt.

    Raises:
        SystemExit: always at the end: code 0 for GREEN, 1 for RED.
    """
    t0 = time.time()
    n_max = int(getattr(args, 'n_max', 1000) or 1000)
    problems: list[str] = []
    puzzles: dict[int, list[dict]] = defaultdict(list)
    with open(args.input, newline='', encoding='utf-8') as fh:
        r = csv.reader(fh)
        header = next(r, None)
        if header != ['id', 'n', 'square_id', 'x', 'y', 'angle']:
            problems.append(f'header is {header}, expected id,n,square_id,x,y,angle')
        expect_id = 0
        bad_numbers = 0
        for line in r:
            if len(line) != 6:
                problems.append(f'row {expect_id}: {len(line)} fields')
                expect_id += 1
                continue
            rid, n, sid, x, y, a = line
            if rid != str(expect_id) and len(problems) < 50:
                problems.append(f'id {rid} where {expect_id} was expected')
            expect_id += 1
            try:
                vals = [float(x), float(y), float(a)]
                if not all(math.isfinite(v) for v in vals):
                    raise ValueError
                puzzles[int(n)].append(dict(n=n, square_id=sid, x=x, y=y, angle=a))
            except ValueError:
                bad_numbers += 1
        if bad_numbers:
            problems.append(f'{bad_numbers} row(s) with a value that is not a finite number')
    for n in range(1, n_max + 1):
        rows = puzzles.get(n)
        if not rows:
            problems.append(f'n={n} is missing')
            continue
        ids = sorted(int(q['square_id']) for q in rows)
        if len(rows) != n or ids != list(range(n)):
            problems.append(f'n={n}: {len(rows)} rows, square_ids not exactly 0..{n - 1}')
    extra = sorted(n for n in puzzles if not 1 <= n <= n_max)
    if extra:
        problems.append(f'unexpected n: {extra[:10]}')
    print(f'gate: {args.input}: {expect_id} rows, {len(puzzles)} puzzles; checking every puzzle with '
          f'{args.metric} (strings and float64) on {args.workers} worker(s)', flush=True)
    jobs = [(args.metric, n, puzzles[n]) for n in sorted(puzzles) if 1 <= n <= n_max]
    total = 0.0
    with ProcessPoolExecutor(max_workers=max(1, args.workers)) as ex:
        spin_status(f'gate: checking {len(jobs)} puzzles')
        for k, (n, sc, reason) in enumerate(ex.map(_job, jobs, chunksize=4), 1):
            spin_status(f'gate: {k}/{len(jobs)} puzzles checked')
            total += sc
            if reason != 'ok':
                problems.append(f'n={n}: {reason}')
            if k % 100 == 0:
                print(f'  {k}/{len(jobs)} checked', flush=True)
    missing = [n for n in range(1, n_max + 1) if n not in puzzles]
    total += sum(math.ceil(math.sqrt(n)) / math.sqrt(n) - 1 for n in missing)   # Kaggle charges the grid
    better = None
    if args.best is not None:
        better = total < float(args.best) - 1e-13
        if not better:
            problems.append(f'total {total:.10f} is not below your best {float(args.best):.10f}')
    out = Path(args.out)
    out.mkdir(parents=True, exist_ok=True)
    verdict = 'RED' if problems else 'GREEN'
    for name in ('GREEN', 'RED'):
        f = out / name
        if f.exists():
            f.unlink()
    (out / verdict).write_text(f'{verdict} {args.input} total {total:.10f}\n', encoding='utf-8')
    lines = [f'verdict: {verdict}', f'file: {args.input}', f'rows: {expect_id}', f'puzzles: {len(puzzles)}',
             f'official total (strings and float64 both checked): {total:.10f}']
    if args.best is not None:
        lines.append(f'best so far: {float(args.best):.10f}; {"better" if better else "NOT better"}')
    lines += ['problems:'] + ([f'  {p}' for p in problems] or ['  none'])
    (out / 'gate-report.txt').write_text('\n'.join(lines) + '\n', encoding='utf-8')
    print('\n'.join(lines), flush=True)
    print(f'gate: {verdict} ({time.time() - t0:.0f}s); wrote {out / verdict} and {out / "gate-report.txt"}. '
          f'Nothing was submitted.', flush=True)
    raise SystemExit(0 if verdict == 'GREEN' else 1)
