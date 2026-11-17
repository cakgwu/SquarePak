"""Import packings from Francisco Couzo's square-packing repository (n<N>.txt).

Source: https://github.com/franciscouzo/square-packing
Format:
    # n = 370
    # s = 19.767428349949636
    # x y theta(rad)
    10.19394338 11.47346601 -0.46473232
    ...

Each file holds square centres and angles in radians. The importer checks the
count against the header, dilates about the centre by `gap` so exact contacts
become certifiable gaps, validates exactly, and only saves strict improvements.
"""
from __future__ import annotations

import math
import re
from pathlib import Path

from squarepak.models import Packing, Square


def parse_txt(path: str | Path) -> tuple[int, float | None, list[tuple[float, float, float]]]:
    n = None
    s = None
    rows: list[tuple[float, float, float]] = []
    for line in Path(path).read_text(encoding='utf-8').splitlines():
        line = line.strip()
        if not line:
            continue
        if line.startswith('#'):
            m = re.match(r'#\s*n\s*=\s*(\d+)', line)
            if m:
                n = int(m.group(1))
            m = re.match(r'#\s*s\s*=\s*([0-9.eE+-]+)', line)
            if m:
                s = float(m.group(1))
            continue
        parts = line.replace(',', ' ').split()
        if len(parts) < 3:
            raise ValueError(f'bad line: {line!r}')
        rows.append((float(parts[0]), float(parts[1]), float(parts[2])))
    if n is None:
        m = re.search(r'n-?(\d+)', Path(path).stem)
        n = int(m.group(1)) if m else len(rows)
    return n, s, rows


def import_txt(path: str | Path, gap: float = 1e-9) -> tuple[int, Packing | None, str]:
    n, s_header, rows = parse_txt(path)
    if len(rows) != n:
        return n, None, f'found {len(rows)} squares, header says {n}'
    sq = [(x, y, (a + math.pi / 4) % (math.pi / 2) - math.pi / 4) for x, y, a in rows]
    xs = [p[0] for p in sq]
    ys = [p[1] for p in sq]
    mx, my = (min(xs) + max(xs)) / 2, (min(ys) + max(ys)) / 2
    f = 1.0 + gap
    sq = [(mx + (x - mx) * f, my + (y - my) * f, a) for x, y, a in sq]
    ext = [0.5 * (abs(math.cos(a)) + abs(math.sin(a))) for _, _, a in sq]
    x0 = min(x - e for (x, _, _), e in zip(sq, ext))
    y0 = min(y - e for (_, y, _), e in zip(sq, ext))
    pk = Packing.from_squares((Square(x - x0, y - y0, a) for x, y, a in sq),
                              f'couzo-txt|{Path(path).name}')
    return n, pk, 'ok'


def run(args) -> None:
    """CLI: import-txt. Dry run unless --apply; only strict improvements are saved."""
    _run(args, 'n*.txt', import_txt)


def run_cert(args) -> None:
    """CLI: import-cert. Dry run unless --apply; only strict improvements are saved."""
    _run(args, 'n*.cert', import_cert)


def _run(args, pattern: str, importer) -> None:
    from squarepak.geometry.core import enclosing_side
    from squarepak.portfolio.store import load_portfolio, save_best
    from squarepak.validation.checks import validate
    root = Path(args.input_dir)
    files = sorted(root.rglob(pattern)) if args.recursive else sorted(root.glob(pattern))
    files = [f for f in files if (m := re.match(r'n-?(\d+)', f.name)) and int(m.group(1)) <= 1000]
    if not files:
        raise SystemExit(f'No {pattern} files for n <= 1000 in {args.input_dir}')
    port = load_portfolio(args.portfolio)
    best: dict[int, tuple[float, Packing]] = {}
    failed = 0
    for f in files:
        try:
            n, pk, msg = importer(f, gap=args.gap)
        except Exception as e:                       # one bad file must not stop the rest
            n, pk, msg = 0, None, f'error: {e}'
        if pk is None:
            failed += 1
            print(f'{f.name}: FAILED ({msg})', flush=True)
            continue
        v = validate(pk, tolerance=0.0)
        if not v.valid:
            failed += 1
            print(f'{f.name}: FAILED (overlap: {"; ".join(v.issues[:2])})', flush=True)
            continue
        if n not in best or v.side < best[n][0]:
            best[n] = (v.side, pk)
    gain = 0.0
    better = 0
    for n in sorted(best):
        side, pk = best[n]
        if n > 1000:
            continue
        old = enclosing_side(port[n]) if n in port else float(math.ceil(math.sqrt(n)))
        if side < old - 1e-12:
            better += 1
            g = (old - side) / math.sqrt(n)
            gain += g
            saved = save_best(pk, args.portfolio) if args.apply else False
            print(f'n={n}: {old:.9f} -> {side:.9f} (+{g:.6f}){" saved" if saved else ""}', flush=True)
        elif args.verbose:
            print(f'n={n}: {side:.9f} does not beat {old:.9f}', flush=True)
    print(f'Read {len(best)} puzzles from {len(files)} files ({failed} failed); '
          f'{better} beat the portfolio, total gain {gain:.6f} '
          f'({"applied" if args.apply else "dry run, add --apply to save"})', flush=True)


# --------------------------------------------------------------------------- .cert files

def parse_cert(path: str | Path) -> tuple[int, float | None, list[tuple[float, float, float]]]:
    """Exact rational witness: header 'n side', then n rows 'x y t' with t = tan(theta/2).

    Values are exact fractions (possibly hundreds of digits). Comment lines start
    with '#'. Tokens are read as one stream, so wrapped lines are fine.
    """
    from fractions import Fraction
    toks: list[str] = []
    for line in Path(path).read_text(encoding='utf-8').splitlines():
        line = line.strip()
        if line and not line.startswith('#'):
            toks.extend(line.split())
    if len(toks) < 2:
        raise ValueError('empty certificate')
    n = int(toks[0])
    side = float(Fraction(toks[1]))
    body = toks[2:]
    if len(body) != 3 * n:
        raise ValueError(f'expected {3 * n} values for n={n}, found {len(body)}')
    rows = []
    for k in range(n):
        x, y, t = (Fraction(v) for v in body[3 * k:3 * k + 3])
        rows.append((float(x), float(y), 2.0 * math.atan(float(t))))
    return n, side, rows


def import_cert(path: str | Path, gap: float = 1e-9) -> tuple[int, Packing | None, str]:
    n, _, rows = parse_cert(path)
    return n, _to_packing(rows, gap, f'couzo-cert|{Path(path).name}'), 'ok'


def _to_packing(rows, gap: float, source: str) -> Packing:
    sq = [(x, y, (a + math.pi / 4) % (math.pi / 2) - math.pi / 4) for x, y, a in rows]
    xs = [p[0] for p in sq]
    ys = [p[1] for p in sq]
    mx, my = (min(xs) + max(xs)) / 2, (min(ys) + max(ys)) / 2
    f = 1.0 + gap
    sq = [(mx + (x - mx) * f, my + (y - my) * f, a) for x, y, a in sq]
    ext = [0.5 * (abs(math.cos(a)) + abs(math.sin(a))) for _, _, a in sq]
    x0 = min(x - e for (x, _, _), e in zip(sq, ext))
    y0 = min(y - e for (_, y, _), e in zip(sq, ext))
    return Packing.from_squares((Square(x - x0, y - y0, a) for x, y, a in sq), source)
