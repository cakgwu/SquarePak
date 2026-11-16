"""Certify a submission CSV with Kaggle's official metric code, puzzle by puzzle.

Usage (needs: pip install mpmath):
    python -m squarepak certify --metric metric\\kaggle_metric.py --input outputs\\submissions\\submission.csv
    python -m squarepak certify --metric ... --input ... --fix --output outputs\\submissions\\submission_certified.csv

For every puzzle the official evaluate_single_puzzle decides feasibility exactly
as Kaggle does. Rejected puzzles are charged the grid score by Kaggle; the report
lists each one with its reason and the score it costs.

--fix retries each rejected puzzle with larger dilations about its centre
(1e-9 ... 1e-5, cost at most ~1e-5 * L per puzzle) and writes a new CSV in which
every puzzle has passed the official check. Puzzles that still fail are left out
(Kaggle then charges the grid, the same as a rejection).
"""
from __future__ import annotations

import csv
import importlib.util
import math
import time
from collections import defaultdict
from concurrent.futures import ProcessPoolExecutor, as_completed
from pathlib import Path

_METRIC = None
DILATIONS = (1e-9, 1e-8, 1e-7, 1e-6, 1e-5)


def _load_metric(path: str):
    global _METRIC
    if _METRIC is None:
        spec = importlib.util.spec_from_file_location('kaggle_metric_official', path)
        mod = importlib.util.module_from_spec(spec)
        spec.loader.exec_module(mod)
        _METRIC = mod
    return _METRIC


def _read(path: str) -> dict[int, list[dict]]:
    puzzles: dict[int, list[dict]] = defaultdict(list)
    with open(path, newline='', encoding='utf-8') as fh:
        for row in csv.DictReader(fh):
            puzzles[int(row['n'])].append(
                {k: row[k] for k in ('n', 'square_id', 'x', 'y', 'angle')})
    return dict(puzzles)


def _dilate(rows: list[dict], gap: float) -> list[dict]:
    xs = [float(r['x']) for r in rows]
    ys = [float(r['y']) for r in rows]
    cx, cy = (min(xs) + max(xs)) / 2, (min(ys) + max(ys)) / 2
    f = 1.0 + gap
    return [dict(r, x=format(cx + (float(r['x']) - cx) * f, '.17g'),
                 y=format(cy + (float(r['y']) - cy) * f, '.17g')) for r in rows]


def _job(args):
    metric_path, n, rows, fix = args
    m = _load_metric(metric_path)
    t = time.time()
    _, sc, L, reason = m.evaluate_single_puzzle(n, rows)
    out = dict(n=n, score=sc, L=L, reason=reason, rows=None, gap=0.0)
    if reason != 'ok' and fix:
        for gap in DILATIONS:
            cand = _dilate(rows, gap)
            _, sc2, L2, r2 = m.evaluate_single_puzzle(n, cand)
            if r2 == 'ok':
                out.update(score=sc2, L=L2, reason=f'fixed with dilation {gap:g} (was: {reason})',
                           rows=cand, gap=gap)
                break
    out['seconds'] = time.time() - t
    return out


def run(args) -> None:
    _load_metric(args.metric)                      # fail fast if mpmath is missing
    puzzles = _read(args.input)
    print(f'Certifying {len(puzzles)} puzzles from {args.input} with {args.metric} '
          f'on {args.workers} worker(s)', flush=True)
    jobs = [(args.metric, n, rows, args.fix) for n, rows in sorted(puzzles.items())]
    results = {}
    t0 = time.time()
    with ProcessPoolExecutor(max_workers=max(1, args.workers)) as ex:
        futs = [ex.submit(_job, j) for j in jobs]
        for k, fut in enumerate(as_completed(futs), 1):
            r = fut.result()
            results[r['n']] = r
            if r['reason'] != 'ok':
                print(f"n={r['n']}: {r['reason']}", flush=True)
            if k % 100 == 0 or k == len(jobs):
                print(f'  ... {k}/{len(jobs)} checked, {time.time() - t0:.0f}s', flush=True)

    grid = lambda n: math.ceil(math.sqrt(n)) / math.sqrt(n) - 1
    missing = [n for n in range(1, 1001) if n not in results]
    rejected = [r for r in results.values() if r['reason'] != 'ok' and r['rows'] is None]
    fixed = [r for r in results.values() if r['rows'] is not None]
    total = sum(r['score'] for r in results.values()) + sum(grid(n) for n in missing)

    report = Path(args.report)
    report.parent.mkdir(parents=True, exist_ok=True)
    with report.open('w', newline='', encoding='utf-8') as fh:
        w = csv.writer(fh)
        w.writerow(['n', 'status', 'official_score', 'L', 'reason'])
        for n in sorted(results):
            r = results[n]
            status = 'ok' if r['reason'] == 'ok' else ('fixed' if r['rows'] else 'rejected')
            w.writerow([n, status, f"{r['score']:.12f}", r['L'] or '', r['reason']])

    print(f'Official-metric total: {total:.10f}  (rejected {len(rejected)}, '
          f'fixed {len(fixed)}, missing {len(missing)}); report={report}', flush=True)

    if args.fix:
        out = Path(args.output)
        out.parent.mkdir(parents=True, exist_ok=True)
        rid = 0
        with out.open('w', newline='', encoding='utf-8') as fh:
            w = csv.writer(fh)
            w.writerow(['id', 'n', 'square_id', 'x', 'y', 'angle'])
            for n in sorted(results):
                r = results[n]
                if r['reason'] != 'ok' and r['rows'] is None:
                    continue                              # Kaggle charges grid either way
                rows = r['rows'] or puzzles[n]
                for row in sorted(rows, key=lambda q: int(q['square_id'])):
                    w.writerow([rid, n, row['square_id'], row['x'], row['y'], row['angle']])
                    rid += 1
        print(f'Wrote certified submission: {out} ({rid} rows)', flush=True)
