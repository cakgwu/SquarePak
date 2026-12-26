"""Import packings from Francisco Couzo's square-packing repository (n<N>.txt).

Source: https://github.com/franciscouzo/square-packing
Format:
    # n = 370
    # s = 19.767428349949636
    # x y theta(rad)
    10.19394338 11.47346601 -0.46473232
    ...

Each file holds square centers and angles in radians. The importer checks the
count against the header, dilates about the center by `gap` so exact contacts
become certifiable gaps, validates exactly, and only saves strict improvements.
"""
from __future__ import annotations

import math
import re
from decimal import Decimal, localcontext
from fractions import Fraction
from pathlib import Path

from squarepak import numfmt
from squarepak.geometry.core import enclosing_side
from squarepak.models import Packing, Square
from squarepak.portfolio.store import load_portfolio, save_best
from squarepak.validation.checks import validate

try:
    import yaml
except ImportError:  # PyYAML is optional: only import-yaml needs it
    yaml = None
import numpy as np


def parse_txt(path: str | Path) -> tuple[int, float | None, list[tuple[float, float, float]]]:
    """Read one Couzo n<N>.txt file: "# n =" and "# s =" headers, then rows "x y theta".

    Args:
        path (str | Path): the text file. Commas are accepted as separators.

    Returns:
        tuple[int, float | None, list[tuple[float, float, float]]]: (n from the header, else
            from the file name, else the row count; side from the header or None;
            (x, y, angle in radians) rows).

    Raises:
        ValueError: for a data line with fewer than 3 numbers.
    """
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
    """Import one Couzo n<N>.txt file as a packing.

    Angles are folded into [-45, 45) degrees, the packing is dilated about its center by
    (1 + gap) and shifted to start at the origin.

    Args:
        path (str | Path): the text file.
        gap (float): relative dilation that turns exact contacts into small gaps.
            Defaults to 1e-9.

    Returns:
        tuple[int, Packing | None, str]: (n, the packing or None, "ok" or the reason it failed).
    """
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
    """Run import-txt over n*.txt files; dry run unless --apply; only strict improvements are saved.

    Args:
        args (argparse.Namespace): input_dir (folder), recursive (bool, search sub-folders),
            portfolio (folder), gap (float, relative dilation), apply (bool, save
            improvements) and verbose (bool, also report puzzles that do not improve).

    Returns:
        None. Prints each improvement and a summary; with --apply saves strict improvements.
    """
    _run(args, 'n*.txt', import_txt)


def run_cert(args) -> None:
    """Run import-cert over n*.cert files; dry run unless --apply; only strict improvements are saved.

    Args:
        args (argparse.Namespace): input_dir (folder), recursive (bool, search sub-folders),
            portfolio (folder), gap (float, relative dilation), apply (bool, save
            improvements) and verbose (bool, also report puzzles that do not improve).

    Returns:
        None. Prints each improvement and a summary; with --apply saves strict improvements.
    """
    _run(args, 'n*.cert', import_cert)


def _run(args, pattern: str, importer) -> None:
    """Shared driver of the file importers: import, validate, keep the best per n, compare, save.

    Files are filtered to names with n <= 1000. One failing file is reported and skipped.

    Args:
        args (argparse.Namespace): input_dir, recursive, portfolio, gap, apply and verbose
            (see run).
        pattern (str): file name pattern, e.g. "n*.txt".
        importer (Callable[[Path, float], tuple[int, Packing | None, str]]): the per-file
            importer, called as importer(path, gap=args.gap).

    Returns:
        None.

    Raises:
        SystemExit: if no matching files with n <= 1000 are found.
    """
    root = Path(args.input_dir)
    files = sorted(root.rglob(pattern)) if args.recursive else sorted(root.glob(pattern))
    files = [f for f in files if (m := re.search(r'(?:^|[^A-Za-z0-9])n-?(\d+)', f.name)) and int(m.group(1)) <= 1000]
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
            print(f'n={n}: {numfmt.side(old)} -> {numfmt.side(side)} (side {numfmt.change(side, old)}, '
                  f'score {numfmt.score_gain(side, old, n)}){" saved" if saved else ""}', flush=True)
        elif args.verbose:
            print(f'n={n}: {numfmt.side(side)} does not beat {numfmt.side(old)}', flush=True)
    print(f'Read {len(best)} puzzles from {len(files)} files ({failed} failed); '
          f'{better} beat the portfolio, total gain {numfmt.gain(gain)} '
          f'({"applied" if args.apply else "dry run, add --apply to save"})', flush=True)


# --------------------------------------------------------------------------- .cert files

def parse_cert(path: str | Path) -> tuple[int, float | None, list[tuple[float, float, float]]]:
    """Read an exact rational witness: header "n side", then n rows "x y t" with t = tan(theta/2).

    Values are exact fractions (possibly hundreds of digits). Comment lines start with "#".
    Tokens are read as one stream, so wrapped lines are fine.

    Args:
        path (str | Path): the .cert file.

    Returns:
        tuple[int, float, list[tuple[float, float, float]]]: (n, side, (x, y, angle in
            radians) rows), converted to float.

    Raises:
        ValueError: for an empty file or the wrong number of values.
    """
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
    """Import one .cert file as a packing (dilated by gap and shifted to the origin).

    Args:
        path (str | Path): the .cert file.
        gap (float): relative dilation. Defaults to 1e-9.

    Returns:
        tuple[int, Packing | None, str]: (n, the packing or None, "ok" or the reason it failed).
    """
    n, _, rows = parse_cert(path)
    return n, _to_packing(rows, gap, f'couzo-cert|{Path(path).name}'), 'ok'


def _to_packing(rows, gap: float, source: str) -> Packing:
    """Turn (x, y, angle) rows into a packing: fold angles, dilate about the center, shift to the origin.

    Args:
        rows (list[tuple[float, float, float]]): square centers and angles (radians).
        gap (float): relative dilation; exact contacts become gaps of about gap x distance.
        source (str): provenance label for the packing.

    Returns:
        Packing: the packing (not validated here).
    """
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


# --------------------------------------------------------------------------- Witness/v2 YAML (jlevy/squares)

def _num(v) -> float:
    """Convert an exact rational or decimal string (or a number) to float.

    Args:
        v (str | int | float): e.g. "355/113" or "1.25". Algebraic strings (sqrt...) fail.

    Returns:
        float: the value.

    Raises:
        ValueError: if the string is not a fraction or decimal.
    """
    if isinstance(v, (int, float)):
        return float(v)
    return float(Fraction(str(v).strip()))


_FIELD_DIGITS = 80                       # working precision for algebraic-number-field witnesses


def _dec(v) -> Decimal:
    """Exact rational or decimal string (or number) as a Decimal at _FIELD_DIGITS digits.

    Args:
        v (str | int | float): e.g. "29/6", "1.25" or 3.

    Returns:
        Decimal: the value.
    """
    f = Fraction(str(v).strip()) if not isinstance(v, (int, float)) else Fraction(v)
    with localcontext() as ctx:
        ctx.prec = _FIELD_DIGITS
        return Decimal(f.numerator) / Decimal(f.denominator)


def _field_generator(scalar: dict) -> Decimal:
    """The generator alpha of an algebraic number field, from its minimal polynomial and interval.

    V2.28.8: jlevy's exact-algebraic witnesses (kind: algebraic-number-field) give the
    minimal polynomial's coefficients, leading coefficient first (["1", "0", "-2"] is
    x^2 - 2), and an interval holding exactly one root. Bisection in Decimal arithmetic
    finds that root to far more digits than float64 keeps.

    Args:
        scalar (dict): the witness's scalar block (minimal_polynomial, isolating_interval).

    Returns:
        Decimal: alpha, to about _FIELD_DIGITS - 10 digits.

    Raises:
        ValueError: if the polynomial does not change sign across the interval.
    """
    coeffs = [_dec(c) for c in scalar['minimal_polynomial']]
    lo, hi = (_dec(v) for v in scalar['isolating_interval'])
    with localcontext() as ctx:
        ctx.prec = _FIELD_DIGITS

        def p(x: Decimal) -> Decimal:
            acc = Decimal(0)
            for c in coeffs:                 # Horner, leading coefficient first
                acc = acc * x + c
            return acc

        plo, phi = p(lo), p(hi)
        if plo == 0:
            return lo
        if phi == 0:
            return hi
        if (plo > 0) == (phi > 0):
            raise ValueError('minimal polynomial does not change sign across the isolating interval')
        tol = Decimal(10) ** -(_FIELD_DIGITS - 10)
        while hi - lo > tol:
            mid = (lo + hi) / 2
            pm = p(mid)
            if pm == 0:
                return mid
            if (pm > 0) == (plo > 0):
                lo, plo = mid, pm
            else:
                hi = mid
        return (lo + hi) / 2


def _scalar_reader(scalar: dict | None):
    """A function turning one witness scalar into a float, for the witness's scalar kind.

    For an algebraic-number-field witness a scalar is either a rational string or a list of
    rational coefficients [c0, c1, ...] meaning c0 + c1*alpha + c2*alpha^2 + ...; it is
    evaluated at _FIELD_DIGITS digits and only then rounded to float64. Any other witness
    uses _num (rational or decimal strings).

    Args:
        scalar (dict | None): the witness's scalar block.

    Returns:
        Callable[[object], float]: the reader.
    """
    if not scalar or str(scalar.get('kind', '')).lower() != 'algebraic-number-field':
        return _num
    alpha = _field_generator(scalar)

    def read(v) -> float:
        if not isinstance(v, (list, tuple)):
            return float(_dec(v))
        with localcontext() as ctx:
            ctx.prec = _FIELD_DIGITS
            acc = Decimal(0)
            for c in reversed(v):            # Horner over c0 + c1*alpha + ...
                acc = acc * alpha + _dec(c)
            return float(acc)
    return read


def parse_yaml_witness(path: str | Path) -> tuple[int, float | None, list[tuple[float, float, float]]]:
    """Read a jlevy/squares packing.squares:Witness/v2 YAML file.

    Supported square forms: "corners" (4 points), or a center ("center"/"center") with an
    "angle" (unit from coordinates.angle_unit, radians by default) or a "basis" /
    "direction" vector. Scalars are rational or decimal strings or, since V2.28.8, for
    scalar kind algebraic-number-field, coefficient lists over the field's generator
    (there "basis" is the square's x-axis direction [ux, uy], each a field scalar).

    Args:
        path (str | Path): the .yaml file.

    Returns:
        tuple[int, float | None, list[tuple[float, float, float]]]: (n, side or None,
            (x, y, angle in radians) rows).

    Raises:
        ImportError: if PyYAML is not installed.
        ValueError: if square_size is not 1 or a square uses an unsupported form.
    """
    if yaml is None:
        raise ImportError('import-yaml needs PyYAML: pip install pyyaml')
    doc = yaml.safe_load(Path(path).read_text(encoding='utf-8'))
    w = doc.get('witness', doc)
    n = int(w['n'])
    num = _scalar_reader(w.get('scalar'))
    field = num is not _num
    try:
        side = num(w.get('side')) if w.get('side') is not None else None
    except Exception:
        side = None
    if str(w.get('square_size', '1')).strip() not in ('1', '1.0', '1/1'):
        raise ValueError(f"square_size {w.get('square_size')} is not 1")
    unit = str((w.get('coordinates') or {}).get('angle_unit', 'radians')).lower()
    rows = []
    for sq in w['squares']:
        if 'corners' in sq:
            pts = [(num(p[0]), num(p[1])) for p in sq['corners']]
            if len(pts) != 4:
                raise ValueError('square without 4 corners')
            cx = sum(p[0] for p in pts) / 4
            cy = sum(p[1] for p in pts) / 4
            ang = math.atan2(pts[1][1] - pts[0][1], pts[1][0] - pts[0][0])
            edge = math.hypot(pts[1][0] - pts[0][0], pts[1][1] - pts[0][1])
            if abs(edge - 1) > 1e-6:
                raise ValueError(f'corner edge length {edge}, not 1')
        else:
            c = sq.get('center', sq.get('centre'))
            if c is None:
                raise ValueError(f'unsupported square fields: {sorted(sq)}')
            cx, cy = num(c[0]), num(c[1])
            if 'angle' in sq:
                ang = num(sq['angle'])
                if unit.startswith('deg'):
                    ang = math.radians(ang)
            elif 'basis' in sq or 'direction' in sq:
                b = sq.get('basis', sq.get('direction'))
                if field:                        # [ux, uy], each a field scalar (list or string)
                    v = b
                else:                            # [ux, uy], or [[ux, uy], [vx, vy]]
                    v = b[0] if isinstance(b[0], (list, tuple)) else b
                ang = math.atan2(num(v[1]), num(v[0]))
            else:
                raise ValueError(f'unsupported square fields: {sorted(sq)}')
        rows.append((cx, cy, ang))
    return n, side, rows


def import_yaml(path: str | Path, gap: float = 1e-9) -> tuple[int, Packing | None, str]:
    """Import one Witness/v2 YAML file as a packing (dilated by gap and shifted to the origin).

    Args:
        path (str | Path): the .yaml file.
        gap (float): relative dilation. Defaults to 1e-9.

    Returns:
        tuple[int, Packing | None, str]: (n, the packing or None, "ok" or the reason it failed).
    """
    n, _, rows = parse_yaml_witness(path)
    if len(rows) != n:
        return n, None, f'found {len(rows)} squares, witness says {n}'
    return n, _to_packing(rows, gap, f'jlevy-yaml|{Path(path).name}'), 'ok'


def run_yaml(args) -> None:
    """Run import-yaml over *.yaml witness files; dry run unless --apply.

    Args:
        args (argparse.Namespace): input_dir (folder), recursive (bool, search sub-folders),
            portfolio (folder), gap (float, relative dilation), apply (bool, save
            improvements) and verbose (bool, also report puzzles that do not improve).

    Returns:
        None. Prints each improvement and a summary; with --apply saves strict improvements.
    """
    _run(args, '*.yaml', import_yaml)          # n-NNN.yaml (jlevy) and pingyou-nNNN-rational.yaml (BuddenPing)


# --------------------------------------------------------------------------- Living Atlas .npz (V2.19.3)

def parse_npz(path: str | Path) -> tuple[int, float, list[tuple[float, float, float]]]:
    """Read a Living Atlas nNNN.npz file: arrays xy (n, 2) centers, th (n,) radians, optional L (side).

    Loaded with allow_pickle=False, so a file can only hold plain arrays.

    Args:
        path (str | Path): the .npz file.

    Returns:
        tuple[int, float, list[tuple[float, float, float]]]: (n, side or nan, rows).

    Raises:
        ValueError: for missing arrays, mismatched shapes or non-finite values.
    """
    with np.load(Path(path), allow_pickle=False) as d:
        missing = {'xy', 'th'} - set(d.files)
        if missing:
            raise ValueError(f'missing arrays {sorted(missing)}')
        xy = np.asarray(d['xy'], dtype=float)
        th = np.asarray(d['th'], dtype=float).reshape(-1)
        L = float(d['L']) if 'L' in d.files else math.nan
    if xy.ndim != 2 or xy.shape[1] != 2 or len(th) != len(xy):
        raise ValueError(f'shape mismatch: xy {xy.shape}, th {th.shape}')
    if not (np.isfinite(xy).all() and np.isfinite(th).all()):
        raise ValueError('non-finite values')
    return len(xy), L, [(float(x), float(y), float(t)) for (x, y), t in zip(xy, th)]


def import_npz(path: str | Path, gap: float = 1e-9) -> tuple[int, Packing | None, str]:
    """Import one Living Atlas .npz file as a packing (dilated by gap and shifted to the origin).

    Args:
        path (str | Path): the .npz file; an n in its name must match the square count.
        gap (float): relative dilation. Defaults to 1e-9.

    Returns:
        tuple[int, Packing | None, str]: (n, the packing or None, "ok" or the reason it failed).
    """
    n, L, rows = parse_npz(path)
    m = re.search(r'(?:^|[^A-Za-z0-9])n-?(\d+)', Path(path).name)
    if m and int(m.group(1)) != n:
        return n, None, f'file name says n={int(m.group(1))} but it holds {n} squares'
    return n, _to_packing(rows, gap, f'living-atlas|{Path(path).name}'), 'ok'


def run_npz(args) -> None:
    """Run import-npz over n*.npz files; dry run unless --apply.

    Args:
        args (argparse.Namespace): input_dir (folder), recursive (bool, search sub-folders),
            portfolio (folder), gap (float, relative dilation), apply (bool, save
            improvements) and verbose (bool, also report puzzles that do not improve).

    Returns:
        None. Prints each improvement and a summary; with --apply saves strict improvements.
    """
    _run(args, 'n*.npz', import_npz)
