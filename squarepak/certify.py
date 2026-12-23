"""Certify a submission CSV with Kaggle's official metric code, puzzle by puzzle.

Usage (needs: pip install mpmath):
    python -m squarepak certify --metric metric\\kaggle_metric.py --input outputs\\submissions\\submission.csv
    python -m squarepak certify --metric ... --input ... --fix --output outputs\\submissions\\submission_certified.csv

For every puzzle the official evaluate_single_puzzle decides feasibility exactly
as Kaggle does. Rejected puzzles are charged the grid score by Kaggle; the report
lists each one with its reason and the score it costs.

--fix retries each rejected puzzle with larger dilations about its center
(1e-15, 2e-15, 5e-15, 1e-14 ... 5e-8, then 1e-7, 1e-6, 1e-5: the smallest that
passes is used) and writes a new CSV in which every puzzle has passed the official
check. Puzzles that still fail are left out (Kaggle then charges the grid, the same
as a rejection).

Float64 check (V2.24, after GeiserX's floatsafe.py): Kaggle reads the coordinates as
float64, so a packing whose decimal strings pass can still fail once each value is
rounded to a double (an exact contact can become an overlap). Every puzzle is
therefore checked twice, on the strings as written and on the strings a float64
read gives back (repr(float(s))), and counts as passing only if both pass.
"""
from __future__ import annotations

import csv
import importlib.util
import math
import time
from collections import defaultdict
from concurrent.futures import ProcessPoolExecutor, as_completed
from pathlib import Path

from squarepak.spinner import status as spin_status

_METRIC = None
# smallest first: 1, 2, 5 x 10^-15 ... 10^-8 (as in GeiserX's floatsafe.py), then the older coarse steps
DILATIONS = tuple(float(f'{k}e{e}') for e in range(-15, -7) for k in (1, 2, 5)) + (1e-7, 1e-6, 1e-5)


def as_float64(rows: list[dict]) -> list[dict]:
    """The rows as Kaggle sees them after reading the CSV as float64.

    Args:
        rows (list[dict]): puzzle rows with string fields x, y and angle.

    Returns:
        list[dict]: copies with x, y and angle replaced by repr(float(value)).
    """
    return [dict(r, x=repr(float(r['x'])), y=repr(float(r['y'])), angle=repr(float(r['angle']))) for r in rows]


def check(m, n: int, rows: list[dict]):
    """Check one puzzle with the official metric, on the strings and on their float64 reading.

    Args:
        m (module): the loaded official metric module (evaluate_single_puzzle).
        n (int): puzzle size.
        rows (list[dict]): the puzzle's rows (n, square_id, x, y, angle as strings).

    Returns:
        tuple[float, float, str]: (score term, side, reason) of the stricter reading; reason
            is "ok", the metric's message, or "float64: <message>" if only the float64
            reading fails.
    """
    _, sc, L, reason = m.evaluate_single_puzzle(n, rows)
    if reason != 'ok':
        return sc, L, reason
    _, sc64, L64, r64 = m.evaluate_single_puzzle(n, as_float64(rows))
    if r64 != 'ok':
        return sc64, L64, f'float64: {r64}'
    return sc64, L64, 'ok'


def _load_metric(path: str):
    """Load Kaggle's metric file once per process and cache it.

    Args:
        path (str): path to metric/kaggle_metric.py.

    Returns:
        module: the loaded metric module.
    """
    global _METRIC
    if _METRIC is None:
        spec = importlib.util.spec_from_file_location('kaggle_metric_official', path)
        mod = importlib.util.module_from_spec(spec)
        spec.loader.exec_module(mod)
        _METRIC = mod
    return _METRIC


def _read(path: str) -> dict[int, list[dict]]:
    """Read a submission CSV into rows grouped by n (string fields kept as written).

    Args:
        path (str): the CSV file.

    Returns:
        dict[int, list[dict]]: n -> rows with keys n, square_id, x, y, angle.
    """
    puzzles: dict[int, list[dict]] = defaultdict(list)
    with open(path, newline='', encoding='utf-8') as fh:
        for row in csv.DictReader(fh):
            puzzles[int(row['n'])].append(
                {k: row[k] for k in ('n', 'square_id', 'x', 'y', 'angle')})
    return dict(puzzles)


def _dilate(rows: list[dict], gap: float) -> list[dict]:
    """Scale a puzzle's centers about its bounding-box center by (1 + gap); angles unchanged.

    Args:
        rows (list[dict]): the puzzle's rows.
        gap (float): relative dilation, e.g. 1e-15.

    Returns:
        list[dict]: new rows with x and y written with 17 significant digits.
    """
    xs = [float(r['x']) for r in rows]
    ys = [float(r['y']) for r in rows]
    cx, cy = (min(xs) + max(xs)) / 2, (min(ys) + max(ys)) / 2
    f = 1.0 + gap
    return [dict(r, x=format(cx + (float(r['x']) - cx) * f, '.17g'),
                 y=format(cy + (float(r['y']) - cy) * f, '.17g')) for r in rows]


def _job(args):
    """Worker job: check one puzzle and, with fix, try the dilation ladder until both readings pass.

    Args:
        args (tuple): (metric_path: str, n: int, rows: list[dict], fix: bool).

    Returns:
        dict: n, score, L (side), reason, rows (the fixed rows or None), gap (dilation used,
            0.0 if none) and seconds.
    """
    metric_path, n, rows, fix = args
    m = _load_metric(metric_path)
    t = time.time()
    sc, L, reason = check(m, n, rows)
    out = dict(n=n, score=sc, L=L, reason=reason, rows=None, gap=0.0)
    if reason != 'ok' and fix:
        for gap in DILATIONS:
            cand = _dilate(rows, gap)
            sc2, L2, r2 = check(m, n, cand)
            if r2 == 'ok':
                out.update(score=sc2, L=L2, reason=f'fixed with dilation {gap:g} (was: {reason})',
                           rows=cand, gap=gap)
                break
    out['seconds'] = time.time() - t
    return out


def run(args) -> None:
    """Run certify: check every puzzle of a submission with the official metric; optionally fix and write.

    Args:
        args (argparse.Namespace): metric (path to the official metric file), input
            (submission CSV), workers (int, processes), fix (bool, repair failing puzzles
            with the smallest dilation that passes), output (certified CSV to write, or
            None) and report (per-puzzle CSV report, or None).

    Returns:
        None. Prints each problem and the official total.
    """
    _load_metric(args.metric)                      # fail fast if mpmath is missing
    puzzles = _read(args.input)
    print(f'Certifying {len(puzzles)} puzzles from {args.input} with {args.metric} '
          f'on {args.workers} worker(s)', flush=True)
    jobs = [(args.metric, n, rows, args.fix) for n, rows in sorted(puzzles.items())]
    results = {}
    t0 = time.time()
    with ProcessPoolExecutor(max_workers=max(1, args.workers)) as ex:
        futs = [ex.submit(_job, j) for j in jobs]
        spin_status(f'certify: checking {len(jobs)} puzzles')
        for k, fut in enumerate(as_completed(futs), 1):
            r = fut.result()
            spin_status(f'certify: {k}/{len(jobs)} puzzles checked')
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
