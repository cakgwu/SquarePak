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


# --------------------------------------------------------------------------- V2.19.2: import-csv command

def read_rows(path: str | Path) -> dict[int, list[tuple[float, float, float]]]:
    """Competition-schema rows grouped by n, without stopping on a bad puzzle.

    Returns {n: rows in square_id order}; puzzles with missing, repeated or
    non-finite squares are left out (reported by run_csv)."""
    groups: dict[int, dict[int, tuple[float, float, float]]] = {}
    bad: set[int] = set()
    with Path(path).open(newline="", encoding="utf-8-sig") as handle:
        reader = csv.DictReader(handle)
        if reader.fieldnames is None or not set(COLUMNS).issubset(reader.fieldnames):
            raise ValueError("missing required columns id, n, square_id, x, y, angle")
        for row in reader:
            try:
                n, idx = int(row["n"]), int(row["square_id"])
                vals = tuple(float(row[k]) for k in ("x", "y", "angle"))
            except (TypeError, ValueError):
                continue
            if not 1 <= n <= 1000 or not 0 <= idx < n or not all(math.isfinite(v) for v in vals):
                bad.add(n)
                continue
            g = groups.setdefault(n, {})
            if idx in g:
                bad.add(n)
            g[idx] = vals
    out = {}
    for n, g in groups.items():
        if n in bad or len(g) != n:
            out[n] = None
        else:
            out[n] = [g[i] for i in range(n)]
    return out


def run_csv(args) -> None:
    """import-csv: best packing per n from one CSV or a folder of them; dry run unless --apply."""
    from squarepak.geometry.core import enclosing_side
    from squarepak.importers.txt_import import _to_packing
    from squarepak.portfolio.store import load_portfolio
    src = Path(args.input)
    files = sorted(src.rglob("*.csv")) if src.is_dir() else [src]
    if not files:
        raise SystemExit(f"No .csv files in {src}")
    port = load_portfolio(args.portfolio)
    best: dict[int, tuple[float, Packing, str]] = {}
    failed: dict[str, int] = {}
    for f in files:
        try:
            groups = read_rows(f)
        except Exception as e:
            print(f"{f.name}: FAILED ({e})", flush=True)
            continue
        bad = 0
        for n, rows in groups.items():
            if rows is None:
                bad += 1
                continue
            try:
                pk = _to_packing(rows, args.gap, f"csv:{f.name}")
            except Exception:
                bad += 1
                continue
            v = validate(pk, tolerance=0.0)
            if not v.valid:
                bad += 1
                if args.verbose:
                    print(f"{f.name} n={n}: rejected (overlap: {'; '.join(v.issues[:1])})", flush=True)
                continue
            if n not in best or v.side < best[n][0]:
                best[n] = (v.side, pk, f.name)
        failed[f.name] = bad
        print(f"{f.name}: {len(groups) - bad} puzzles read, {bad} rejected", flush=True)
    gain, better = 0.0, 0
    for n in sorted(best):
        side, pk, name = best[n]
        old = enclosing_side(port[n]) if n in port else float(math.ceil(math.sqrt(n)))
        if side < old - 1e-12:
            better += 1
            g = (old - side) / math.sqrt(n)
            gain += g
            saved = bool(save_best(pk, args.portfolio)) if args.apply else False
            print(f"n={n}: {old:.9f} -> {side:.9f} (+{g:.6f}) from {name}{' saved' if saved else ''}", flush=True)
        elif args.verbose:
            print(f"n={n}: {side:.9f} does not beat {old:.9f}", flush=True)
    print(f"{len(best)} puzzles read from {len(files)} file(s); {better} beat the portfolio, total gain {gain:.6f}"
          + ("" if args.apply else " (dry run, add --apply to save)"), flush=True)
