"""Portfolio diagnostics and reproducible CSV reports."""
import csv
import math
from pathlib import Path

from squarepak.scoring import contribution, grid_contribution, total_score
from squarepak.validation.checks import validate


def analyze(packings, max_n=1000):
    """Score every puzzle 1 ... max_n of a portfolio against the plain-grid baseline.

    Args:
        packings (dict[int, Packing]): portfolio, keyed by n.
        max_n (int): last puzzle to include, 1 ... 1000. Defaults to 1000.

    Returns:
        list[dict]: one row per n with keys n, side, contribution (side / sqrt(n) - 1),
            grid_contribution (same for the ceil(sqrt(n)) grid), improvement
            (grid_contribution - contribution), source and present (False when the puzzle
            is missing and the grid penalty was charged).

    Raises:
        ValueError: if max_n is outside 1 ... 1000, or a stored packing fails validation.
    """
    if not 1 <= max_n <= 1000: raise ValueError('max_n must be 1..1000')
    rows = []
    for n in range(1, max_n+1):
        p = packings.get(n)
        if p is not None:
            check = validate(p, tolerance=0.0)
            if not check.valid: raise ValueError(f'Invalid n={n}: {check.issues}')
            score, side, source = contribution(p), check.side, p.source
        else:
            score, side, source = grid_contribution(n), math.ceil(math.sqrt(n)), 'missing:grid-penalty'
        baseline = grid_contribution(n)
        rows.append(dict(n=n, side=side, contribution=score, grid_contribution=baseline,
                         improvement=baseline-score, source=source, present=p is not None))
    return rows


def write_report(packings, path, max_n=1000):
    """Write the analyze() rows to a CSV file and return the total score.

    Args:
        packings (dict[int, Packing]): portfolio, keyed by n.
        path (str | Path): CSV file to write; parent folders are created.
        max_n (int): last puzzle to include. Defaults to 1000.

    Returns:
        tuple[float, list[dict]]: (total score over 1 ... max_n, the report rows).
    """
    rows = analyze(packings,max_n)
    out = Path(path); out.parent.mkdir(parents=True, exist_ok=True)
    with out.open('w', newline='', encoding='utf-8') as f:
        writer = csv.DictWriter(f, fieldnames=list(rows[0]))
        writer.writeheader(); writer.writerows(rows)
    return total_score(packings,max_n=max_n),rows
