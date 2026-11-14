"""Import competition-schema CSV solutions (not arbitrary SVG or certificates)."""
import csv
import math
from pathlib import Path
from squarepak.models import Packing, Square
from squarepak.validation.checks import validate
from squarepak.portfolio.store import save_best

COLUMNS = ["id", "n", "square_id", "x", "y", "angle"]

def parse_csv(path: str | Path) -> dict[int, Packing]:
    groups: dict[int, dict[int, Square]] = {}
    ids: set[int] = set()
    with Path(path).open(newline="", encoding="utf-8-sig") as handle:
        reader = csv.DictReader(handle)
        if reader.fieldnames is None or not set(COLUMNS).issubset(reader.fieldnames):
            raise ValueError("Missing required CSV columns")
        for row in reader:
            identifier = int(row["id"])
            if identifier in ids: raise ValueError(f"Duplicate row id {identifier}")
            ids.add(identifier)
            n, idx = int(row["n"]), int(row["square_id"])
            if not 1 <= n <= 1000 or not 0 <= idx < n: raise ValueError("Invalid n/square_id")
            group = groups.setdefault(n, {})
            if idx in group: raise ValueError(f"Duplicate square_id n={n} idx={idx}")
            values = [float(row[k]) for k in ("x", "y", "angle")]
            if not all(math.isfinite(v) for v in values): raise ValueError("Nonfinite value")
            group[idx] = Square(*values)
    result = {}
    for n, group in groups.items():
        if len(group) != n: raise ValueError(f"Incomplete n={n}: {len(group)} / {n}")
        packing = Packing.from_squares((group[i] for i in range(n)), source=f"csv:{Path(path).name}")
        check = validate(packing, tolerance=0.0)
        if not check.valid: raise ValueError(f"Invalid n={n}: {check.issues}")
        result[n] = packing
    return result

def import_csv(path: str | Path, portfolio: str | Path) -> tuple[int, int]:
    packings = parse_csv(path)
    improved = sum(save_best(p, portfolio) for p in packings.values())
    return len(packings), improved
