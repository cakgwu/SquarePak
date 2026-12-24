"""Kaggle submission CSV writer. Independent local audit; official metric still required."""
import csv
from pathlib import Path

from squarepak.geometry.core import normalize
from squarepak.importers.csv_import import parse_csv
from squarepak.models import Packing, Square
from squarepak.scoring import contribution, grid_contribution
from squarepak.validation.checks import validate

COLUMNS = ["id", "n", "square_id", "x", "y", "angle"]

def export_csv(packings: dict[int, Packing], path: str | Path,
               only_improved: bool = False, safety_gap: float = 0.0) -> int:
    """Write a Kaggle submission CSV (id, n, square_id, x, y, angle) from a portfolio.

    Every packing is validated, shifted to non-negative coordinates and, if safety_gap > 0,
    expanded about the origin by the factor (1 + safety_gap), so exact contacts become tiny
    gaps. Coordinates are written with 17 significant digits, which float64 reads back exactly.
    The file is read back afterwards as an audit.

    Since V2.28.6 the default is no expansion: certify --fix (run by validate) checks every
    puzzle the way the Kaggle metric reads it and dilates only the puzzles that fail, by the
    smallest amount that passes. The old default, 1e-10, spread the square centers by 1e-10 of
    their distance from the corner, so each gap between neighbors grew by 1e-10 (an 8 x 8 grid
    became 8.0000000007), about 1e-7 of score over 1,000 puzzles.

    Args:
        packings (dict[int, Packing]): portfolio, keyed by n (1 ... 1000).
        path (str | Path): output CSV; parent folders are created.
        only_improved (bool): skip puzzles no better than the plain grid. Defaults to False.
        safety_gap (float): relative expansion, >= 0. Defaults to 0.0 (none).

    Returns:
        int: number of rows written (one per square).

    Raises:
        ValueError: for a negative safety_gap, a key that does not match the packing size,
            an invalid packing, or a failed read-back audit.
    """
    if safety_gap < 0: raise ValueError("safety_gap must be nonnegative")
    out = Path(path)
    out.parent.mkdir(parents=True, exist_ok=True)
    count = 0
    # Validate BEFORE writing any rows.
    selected = []
    for n, packing in sorted(packings.items()):
        if n != packing.n or not 1 <= n <= 1000: raise ValueError(f"Invalid portfolio key {n}")
        if not validate(packing, tolerance=0.0).valid: raise ValueError(f"Invalid packing n={n}")
        if only_improved and contribution(packing) >= grid_contribution(n) - 1e-12:
            continue
        # Optional expansion about the origin (certify --fix handles the puzzles that need it).
        p = normalize(packing)
        factor = 1.0 + safety_gap
        expanded = Packing.from_squares((Square(s.x * factor, s.y * factor, s.angle) for s in p.squares), p.source)
        if not validate(expanded, tolerance=0.0).valid: raise ValueError(f"Invalid expanded packing n={n}")
        selected.append((n, expanded))
    with out.open("w", newline="", encoding="utf-8") as f:
        writer = csv.writer(f)
        writer.writerow(COLUMNS)
        for n, packing in selected:
            for idx, square in enumerate(packing.squares):
                writer.writerow([count, n, idx, format(square.x, ".17g"),
                                 format(square.y, ".17g"), format(square.angle, ".17g")])
                count += 1
    # Round-trip audit: reparse what is actually on disk.
    parsed = parse_csv(out)
    if set(parsed) != {n for n, _ in selected}: raise ValueError("Round-trip puzzle mismatch")
    return count

def audit_csv(path: str | Path) -> tuple[int, int]:
    """Parse a submission CSV and count what it contains.

    Args:
        path (str | Path): the CSV file.

    Returns:
        tuple[int, int]: (number of puzzles, total number of squares).
    """
    parsed = parse_csv(path)
    return len(parsed), sum(p.n for p in parsed.values())
