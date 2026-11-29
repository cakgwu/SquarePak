"""Offline, non-destructive merging of competition-schema CSV portfolios.

Third-party source files are user supplied; no network calls, no source rewriting.
A staged merge validates all candidate puzzles before touching portfolio files.
"""
import csv
import json
import math
from datetime import datetime, timezone
from pathlib import Path
from squarepak.importers.csv_import import parse_csv
from squarepak.portfolio.store import load_portfolio, save_best
from squarepak.validation.checks import validate
from squarepak.scoring import total_score, grid_contribution, contribution


def merge_sources(sources, portfolio='outputs/portfolio', report='outputs/reports/merge_v14.json',
                  max_n=1000, min_improvement=1e-10, dry_run=False):
    """Merge competition-schema CSV files into the portfolio (validate everything before writing).

    Every source is parsed strictly first; then, per n, the smallest side across the
    portfolio and all sources wins. Writes a JSON report of the changes.

    Args:
        sources (list[str | Path]): CSV files to merge (at least one).
        portfolio (str | Path): portfolio folder. Defaults to "outputs/portfolio".
        report (str | Path): JSON report path. Defaults to "outputs/reports/merge_v14.json".
        max_n (int): ignore puzzles above this, 1 ... 1000. Defaults to 1000.
        min_improvement (float): a source packing must beat the current side by more than
            this. Defaults to 1e-10.
        dry_run (bool): report only, save nothing. Defaults to False.

    Returns:
        dict: the report (score_before, score_after_estimated, score_reduction,
            changed_puzzles, and one change record per improved n).

    Raises:
        ValueError: for no sources, max_n out of range, an invalid source puzzle, or an
            invalid packing already in the portfolio.
        FileNotFoundError: if a source file does not exist.
    """
    if not sources:
        raise ValueError('At least one source CSV is required')
    if not 1 <= max_n <= 1000:
        raise ValueError('max_n must be between 1 and 1000')
    # Validate each input completely before making any writes.
    candidate_sources = []
    for filename in sources:
        path = Path(filename)
        if not path.is_file():
            raise FileNotFoundError(str(path))
        candidates = parse_csv(path)
        candidate_sources.append((str(path), candidates))
    existing = load_portfolio(portfolio)
    for n, p in existing.items():
        if not validate(p, tolerance=0.0).valid:
            raise ValueError('Existing portfolio contains invalid n={}'.format(n))
    best = dict(existing)
    changes = []
    for filename, candidates in candidate_sources:
        for n, packing in sorted(candidates.items()):
            if n > max_n:
                continue
            old = best.get(n)
            old_side = validate(old, tolerance=0).side if old else math.ceil(math.sqrt(n))
            new_side = validate(packing, tolerance=0).side
            if new_side < old_side - min_improvement:
                changes.append({'n':n, 'source_file':filename, 'old_side':old_side,
                                'new_side':new_side, 'delta_score':(old_side-new_side)/math.sqrt(n)})
                best[n] = packing
    before = total_score(existing, max_n=max_n)
    after = total_score(best, max_n=max_n)
    if not dry_run:
        for n, p in best.items():
            if n not in existing or p is not existing[n]:
                save_best(p, portfolio)
    result = {'version':'1.4.0', 'timestamp_utc':datetime.now(timezone.utc).isoformat(),
              'dry_run':dry_run, 'source_files':[name for name,_ in candidate_sources],
              'source_puzzles':{name:len(c) for name,c in candidate_sources},
              'score_before':before, 'score_after_estimated':after,
              'score_reduction':before-after, 'changed_puzzles':len(set(c['n'] for c in changes)),
              'changes':changes, 'note':'Local float64 estimates; official Kaggle metric is authoritative.'}
    dest = Path(report)
    dest.parent.mkdir(parents=True, exist_ok=True)
    dest.write_text(json.dumps(result, indent=2)+'\n',encoding='utf-8')
    return result
