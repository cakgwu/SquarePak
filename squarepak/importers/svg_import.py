"""Import packings from David Ellsworth's Squares-in-Squares SVG catalog.

Source: https://kingbird.myphotos.cc/packing/squares.html (files square-{n}.svg).
Each packing is drawn from filled unit-cell shapes (rect with integer size,
axis-aligned staircase paths) placed by nested translate/rotate/scale
transforms and <use> references. This renderer:

1. expands the internal DTD entities (&s; &a; ...),
2. walks the tree with the full affine transform and inherited fill,
3. splits every filled rect/path into unit cells (cell centers inside the shape),
4. maps each cell to a global center and angle, removes duplicates,
5. checks the count equals n (from the file name),
6. dilates about the center by `gap` so exact contacts become certifiable gaps.

Outline paths (fill:none) and the white/outline container are ignored.
"""
from __future__ import annotations

import math
import re
import xml.etree.ElementTree as ET
from dataclasses import dataclass
from pathlib import Path

from squarepak import numfmt
from squarepak.geometry.core import enclosing_side
from squarepak.models import Packing, Square
from squarepak.portfolio.store import load_portfolio, save_best
from squarepak.validation.checks import validate

SVG = '{http://www.w3.org/2000/svg}'
XLINK = '{http://www.w3.org/1999/xlink}href'
_NUM = r'[-+]?(?:\d+\.?\d*|\.\d+)(?:[eE][-+]?\d+)?'

Matrix = tuple[float, float, float, float, float, float]   # a b c d e f
IDENTITY: Matrix = (1.0, 0.0, 0.0, 1.0, 0.0, 0.0)


def _mul(m: Matrix, n: Matrix) -> Matrix:
    """Compose two SVG affine matrices (a b c d e f): the result applies n first, then m.

    Args:
        m (Matrix): outer transform.
        n (Matrix): inner transform.

    Returns:
        Matrix: m x n.
    """
    a, b, c, d, e, f = m
    A, B, C, D, E, F = n
    return (a * A + c * B, b * A + d * B, a * C + c * D, b * C + d * D,
            a * E + c * F + e, b * E + d * F + f)


def _apply(m: Matrix, x: float, y: float) -> tuple[float, float]:
    """Apply an SVG affine matrix to a point.

    Args:
        m (Matrix): the transform (a b c d e f).
        x (float): point x.
        y (float): point y.

    Returns:
        tuple[float, float]: the transformed point.
    """
    a, b, c, d, e, f = m
    return a * x + c * y + e, b * x + d * y + f


def parse_transform(t: str | None) -> Matrix:
    """Parse an SVG transform attribute (translate, scale, rotate, matrix; applied left to right).

    Args:
        t (str | None): the attribute text, e.g. "translate(3 4) rotate(30)"; None or empty
            gives the identity.

    Returns:
        Matrix: the combined affine matrix.
    """
    m = IDENTITY
    if not t:
        return m
    for op, args in re.findall(r'(\w+)\s*\(([^)]*)\)', t):
        v = [float(x) for x in re.findall(_NUM, args)]
        if op == 'translate':
            step = (1, 0, 0, 1, v[0], v[1] if len(v) > 1 else 0.0)
        elif op == 'scale':
            step = (v[0], 0, 0, v[1] if len(v) > 1 else v[0], 0, 0)
        elif op == 'rotate':
            r = math.radians(v[0])
            c, s = math.cos(r), math.sin(r)
            step = (c, s, -s, c, 0, 0)
            if len(v) == 3:
                step = _mul(_mul((1, 0, 0, 1, v[1], v[2]), step), (1, 0, 0, 1, -v[1], -v[2]))
        elif op == 'matrix':
            step = tuple(v[:6])
        else:
            raise ValueError(f'unsupported transform {op}')
        m = _mul(m, step)
    return m


def _expand_entities(text: str) -> str:
    """Remove comments and the DOCTYPE, and expand the internal DTD entities (&s; ...).

    Entities may refer to other entities; expansion is repeated up to 5 times.

    Args:
        text (str): raw SVG file text.

    Returns:
        str: XML text that ElementTree can parse.
    """
    text = re.sub(r'<!--.*?-->', '', text, flags=re.S)
    ents = dict(re.findall(r'<!ENTITY\s+(\w+)\s+"([^"]*)"\s*>', text))
    text = re.sub(r'<!DOCTYPE.*?\]>', '', text, flags=re.S)
    for _ in range(5):                       # entities may reference entities
        new = re.sub(r'&(\w+);', lambda m: ents.get(m.group(1), m.group(0)), text)
        if new == text:
            break
        text = new
    return text


def _style(el) -> dict:
    """Collect an element's style properties (style="k:v;..." plus a fill attribute).

    Args:
        el (xml.etree.ElementTree.Element): the SVG element.

    Returns:
        dict: property name -> value; a fill attribute overrides the style's fill.
    """
    out = {}
    for part in (el.get('style') or '').split(';'):
        if ':' in part:
            k, v = part.split(':', 1)
            out[k.strip()] = v.strip()
    if el.get('fill'):
        out['fill'] = el.get('fill')
    return out


def _path_polys(d: str) -> list[list[tuple[float, float]]]:
    """Turn an SVG path's d attribute (M, L, H, V, Z, absolute or relative) into polygons.

    Args:
        d (str): the path data. Curves are not supported (the catalog uses none).

    Returns:
        list[list[tuple[float, float]]]: one vertex list per subpath.
    """
    toks = re.findall(r'[MmLlHhVvZz]|' + _NUM, d)
    polys, cur = [], []
    x = y = sx = sy = 0.0
    cmd = None
    i = 0
    while i < len(toks):
        t = toks[i]
        if re.fullmatch(r'[A-Za-z]', t):
            cmd = t
            i += 1
            if cmd in 'Zz':
                if cur:
                    polys.append(cur)
                cur = []
                x, y = sx, sy
            continue
        if cmd in ('M', 'm', 'L', 'l'):
            px, py = float(toks[i]), float(toks[i + 1])
            i += 2
            if cmd in 'ml':
                px, py = x + px, y + py
            if cmd in 'Mm':
                if cur:
                    polys.append(cur)
                cur = [(px, py)]
                sx, sy = px, py
                cmd = 'L' if cmd == 'M' else 'l'      # implicit lineto
            else:
                cur.append((px, py))
            x, y = px, py
        elif cmd in ('H', 'h'):
            x = float(t) if cmd == 'H' else x + float(t)
            cur.append((x, y))
            i += 1
        elif cmd in ('V', 'v'):
            y = float(t) if cmd == 'V' else y + float(t)
            cur.append((x, y))
            i += 1
        else:
            raise ValueError(f'unsupported path command {cmd}')
    if cur:
        polys.append(cur)
    return polys


def _inside(px: float, py: float, polys) -> bool:
    """Point-in-region test with the even-odd rule over all subpaths (each implicitly closed).

    Args:
        px (float): point x.
        py (float): point y.
        polys (list[list[tuple[float, float]]]): the region's subpaths.

    Returns:
        bool: True if the point is inside.
    """
    inside = False
    for poly in polys:
        n = len(poly)
        for k in range(n):
            (x1, y1), (x2, y2) = poly[k], poly[(k + 1) % n]
            if (y1 > py) != (y2 > py):
                if px < x1 + (py - y1) * (x2 - x1) / (y2 - y1):
                    inside = not inside
    return inside


def _area(polys) -> float:
    """Area of a region given as subpolygons (shoelace formula, absolute value of the sum).

    Args:
        polys (list[list[tuple[float, float]]]): the subpaths.

    Returns:
        float: the area.
    """
    total = 0.0
    for poly in polys:
        n = len(poly)
        total += sum(poly[k][0] * poly[(k + 1) % n][1] - poly[(k + 1) % n][0] * poly[k][1]
                     for k in range(n)) / 2
    return abs(total)


def _unit_cells_general(polys):
    """Split an axis-aligned region with non-integer vertices into unit squares.

    Candidate lower-left corners come from vertex coordinates shifted by whole numbers; a
    candidate is kept if its interior lies inside the region and it does not overlap a
    square already taken (greedy, bottom-left first). The result must cover the region's
    full area.

    Args:
        polys (list[list[tuple[float, float]]]): the region's subpaths.

    Returns:
        list[tuple[float, float]] | None: lower-left corners of the unit cells, or None if
            the region is not axis-aligned or cannot be tiled exactly.
    """
    pts = [p for poly in polys for p in poly]
    xs0 = sorted({p[0] for p in pts})
    ys0 = sorted({p[1] for p in pts})
    xmin, xmax, ymin, ymax = xs0[0], xs0[-1], ys0[0], ys0[-1]
    cand_x = sorted({round(x + k, 12) for x in xs0 for k in range(-int(xmax - xmin) - 1, int(xmax - xmin) + 2)
                     if xmin - 1e-9 <= x + k <= xmax - 1 + 1e-9})
    cand_y = sorted({round(y + k, 12) for y in ys0 for k in range(-int(ymax - ymin) - 1, int(ymax - ymin) + 2)
                     if ymin - 1e-9 <= y + k <= ymax - 1 + 1e-9})
    edges = [(poly[k], poly[(k + 1) % len(poly)]) for poly in polys for k in range(len(poly))]
    if any(abs(a[0] - b[0]) > 1e-12 and abs(a[1] - b[1]) > 1e-12 for a, b in edges):
        return None                                   # not axis-aligned

    def fits(x: float, y: float) -> bool:
        # Exact: center inside, and no boundary edge crosses the open square.
        """Whether the unit square with lower-left corner (x, y) lies inside the region.

        Exact test: its center is inside and no boundary edge crosses the open square.

        Args:
            x (float): corner x.
            y (float): corner y.

        Returns:
            bool: True if the unit square fits.
        """
        if not _inside(x + 0.5, y + 0.5, polys):
            return False
        eps = 1e-12
        for (x1, y1), (x2, y2) in edges:
            if abs(y1 - y2) <= 1e-12:                 # horizontal edge
                lo, hi = min(x1, x2), max(x1, x2)
                if y + eps < y1 < y + 1 - eps and min(hi, x + 1) - max(lo, x) > eps:
                    return False
            else:                                     # vertical edge
                lo, hi = min(y1, y2), max(y1, y2)
                if x + eps < x1 < x + 1 - eps and min(hi, y + 1) - max(lo, y) > eps:
                    return False
        return True

    taken: list[tuple[float, float]] = []
    for y in cand_y:
        for x in cand_x:
            if any(abs(x - tx) < 1 - 1e-9 and abs(y - ty) < 1 - 1e-9 for tx, ty in taken):
                continue
            if fits(x, y):
                taken.append((x, y))
    area = _area(polys)
    if abs(len(taken) - area) > 1e-6:
        return None
    return taken


def _is_int(v: float) -> bool:
    """Whether a value is a whole number (within 1e-9).

    Args:
        v (float): the value.

    Returns:
        bool: True if |v - round(v)| < 1e-9.
    """
    return abs(v - round(v)) < 1e-9


@dataclass
class ImportResult:
    """Outcome of importing one SVG file.

    Attributes:
        n (int): puzzle size from the file name (0 if the name is not square-<n>...svg).
        packing (Packing | None): the packing, or None on failure.
        side (float): enclosing side (nan on failure).
        message (str): "ok" or the reason for the failure.
    """
    n: int
    packing: Packing | None
    side: float
    message: str


class _Renderer:
    """Walks an SVG tree and records every filled unit cell as (center x, center y, angle).

    Attributes:
        ids (dict[str, Element]): elements by id, for <use> references (first one wins).
        cells (list[tuple[float, float, float]]): the cells found so far.
        warnings (list[str]): shapes that could not be split into unit cells.
    """
    def __init__(self, root):
        """Index the elements of an SVG tree by id.

        Args:
            root (xml.etree.ElementTree.Element): the <svg> root element.
        """
        self.ids = {}
        for el in root.iter():                 # first element wins for duplicate ids
            if el.get('id'):
                self.ids.setdefault(el.get('id'), el)
        self.cells: list[tuple[float, float, float]] = []
        self.warnings: list[str] = []

    def walk(self, el, m: Matrix, fill: str, in_defs: bool = False, depth: int = 0):
        """Visit an element and its children with the accumulated transform and inherited fill.

        Filled rects and axis-aligned paths are split into unit cells; <use> elements are
        followed to the element they reference; <defs> and <script> are skipped.

        Args:
            el (Element): the element to visit.
            m (Matrix): transform from this element's parent to the page.
            fill (str): fill inherited from the parent.
            in_defs (bool): True inside a definition (not drawn unless referenced). Defaults to False.
            depth (int): recursion depth, to stop circular <use> references. Defaults to 0.

        Returns:
            None. Cells are appended to self.cells.

        Raises:
            ValueError: if <use> references nest deeper than 50 levels.
        """
        if depth > 50:
            raise ValueError('use recursion too deep')
        tag = el.tag.replace(SVG, '')
        st = _style(el)
        fill = st.get('fill', fill)
        m = _mul(m, parse_transform(el.get('transform')))
        if tag in ('defs', 'script'):
            return
        if tag in ('svg', 'g'):
            for ch in el:
                self.walk(ch, m, fill, in_defs, depth)
        elif tag == 'use':
            ref = self.ids.get((el.get(XLINK) or el.get('href') or '').lstrip('#'))
            if ref is None:
                raise ValueError(f'unresolved use {el.get(XLINK)}')
            tx, ty = float(el.get('x', 0)), float(el.get('y', 0))
            self.walk(ref, _mul(m, (1, 0, 0, 1, tx, ty)), fill, in_defs, depth + 1)
        elif tag == 'rect':
            if not self._filled(fill):
                return
            x, y = float(el.get('x', 0)), float(el.get('y', 0))
            w, h = float(el.get('width')), float(el.get('height'))
            if not (_is_int(w) and _is_int(h)):
                self.warnings.append(f'filled non-integer rect {w}x{h} ignored')
                return
            for i in range(round(w)):
                for j in range(round(h)):
                    self._cell(m, x + i, y + j)
        elif tag == 'path':
            if not self._filled(fill):
                return
            polys = _path_polys(el.get('d', ''))
            pts = [p for poly in polys for p in poly]
            if not all(_is_int(px) and _is_int(py) for px, py in pts):
                cells = _unit_cells_general(polys)
                if cells is None:
                    self.warnings.append('filled path could not be split into unit squares')
                    return
                for cx, cy in cells:
                    self._cell(m, cx, cy)
                return
            x0, x1 = round(min(p[0] for p in pts)), round(max(p[0] for p in pts))
            y0, y1 = round(min(p[1] for p in pts)), round(max(p[1] for p in pts))
            for i in range(x0, x1):
                for j in range(y0, y1):
                    if _inside(i + 0.5, j + 0.5, polys):
                        self._cell(m, i, j)

    @staticmethod
    def _filled(fill: str) -> bool:
        """Whether a fill value draws a square (not none or white).

        Args:
            fill (str): the fill value.

        Returns:
            bool: True if the shape is filled with a visible color.
        """
        return fill.lower() not in ('none', 'white', '#fff', '#ffffff')

    def _cell(self, m: Matrix, x: float, y: float):
        """Record the unit cell with lower-left corner (x, y) in local coordinates.

        Args:
            m (Matrix): local-to-page transform.
            x (float): local corner x.
            y (float): local corner y.

        Returns:
            None. Appends (center x, center y, angle of the cell's bottom edge) to self.cells.
        """
        cx, cy = _apply(m, x + 0.5, y + 0.5)
        ex, ey = _apply(m, x + 1, y)
        ox, oy = _apply(m, x, y)
        ang = math.atan2(ey - oy, ex - ox)
        self.cells.append((cx, cy, ang))


def import_svg(path: str | Path, gap: float = 1e-9) -> ImportResult:
    """Import one catalog file square-<n>...svg as a packing.

    Cells drawn twice are merged, angles are folded into [-45, 45) degrees, the packing is
    dilated about its center by (1 + gap) and shifted to start at the origin.

    Args:
        path (str | Path): the SVG file; n comes from its name.
        gap (float): relative dilation that turns exact contacts into small gaps.
            Defaults to 1e-9.

    Returns:
        ImportResult: the packing and side, or None and the reason (wrong file name, or the
            number of cells found is not n).
    """
    path = Path(path)
    m = re.match(r'square-(\d+)', path.stem)
    if not m:
        return ImportResult(0, None, math.nan, 'file name is not square-<n>...svg')
    n = int(m.group(1))
    root = ET.fromstring(_expand_entities(path.read_text(encoding='utf-8')))
    r = _Renderer(root)
    r.walk(root, IDENTITY, 'black')
    # De-duplicate cells drawn twice.
    uniq: list[tuple[float, float, float]] = []
    seen = set()
    for cx, cy, a in r.cells:
        key = (round(cx * 1e6), round(cy * 1e6))
        if key not in seen:
            seen.add(key)
            uniq.append((cx, cy, a))
    if len(uniq) != n:
        return ImportResult(n, None, math.nan,
                            f'found {len(uniq)} squares, expected {n}' +
                            (f' ({"; ".join(sorted(set(r.warnings)))})' if r.warnings else ''))
    # Fold angles into [-pi/4, pi/4); unit squares have 90-degree symmetry.
    sq = [(cx, cy, (a + math.pi / 4) % (math.pi / 2) - math.pi / 4) for cx, cy, a in uniq]
    xs = [c[0] for c in sq]
    ys = [c[1] for c in sq]
    mx, my = (min(xs) + max(xs)) / 2, (min(ys) + max(ys)) / 2
    f = 1.0 + gap
    sq = [(mx + (x - mx) * f, my + (y - my) * f, a) for x, y, a in sq]
    # Shift so the bounding box starts at the origin.
    ext = [0.5 * (abs(math.cos(a)) + abs(math.sin(a))) for _, _, a in sq]
    x0 = min(x - e for (x, _, _), e in zip(sq, ext))
    y0 = min(y - e for (_, y, _), e in zip(sq, ext))
    pk = Packing.from_squares((Square(x - x0, y - y0, a) for x, y, a in sq),
                              f'ellsworth-svg|{path.name}')
    side = max(max(x + e for (x, _, _), e in zip(sq, ext)) - x0,
               max(y + e for (_, y, _), e in zip(sq, ext)) - y0)
    return ImportResult(n, pk, side, 'ok')


def run(args) -> None:
    """Run import-svg over a folder of square-*.svg files; dry run unless --apply.

    Args:
        args (argparse.Namespace): input_dir (folder), portfolio (folder), gap (float,
            relative dilation) and apply (bool, save improvements).

    Returns:
        None. Prints each improvement and a summary; with --apply saves strict improvements.

    Raises:
        SystemExit: if the folder has no square-*.svg files.
    """
    files = sorted(Path(args.input_dir).glob('square-*.svg'))
    if not files:
        raise SystemExit(f'No square-*.svg files in {args.input_dir}')
    port = load_portfolio(args.portfolio)
    best: dict[int, ImportResult] = {}
    failed = 0
    for f in files:
        try:
            r = import_svg(f, gap=args.gap)
        except Exception as e:                       # one bad file must not stop the rest
            r = ImportResult(0, None, math.nan, f'error: {e}')
        if r.packing is None or not validate(r.packing, tolerance=0.0).valid:
            failed += 1
            print(f'{f.name}: FAILED ({r.message if r.packing is None else "invalid"})', flush=True)
            continue
        if r.n not in best or r.side < best[r.n].side:
            best[r.n] = r
    gain = 0.0
    better = 0
    for n in sorted(best):
        r = best[n]
        old = enclosing_side(port[n]) if n in port else float(math.ceil(math.sqrt(n)))
        if r.side < old - 1e-12:
            better += 1
            g = (old - r.side) / math.sqrt(n)
            gain += g
            saved = save_best(r.packing, args.portfolio) if args.apply else False
            print(f'n={n}: {numfmt.side(old)} -> {numfmt.side(r.side)} (side {numfmt.change(r.side, old)}, '
                  f'score {numfmt.score_gain(r.side, old, n)}){" saved" if saved else ""}', flush=True)
    print(f'Imported {len(best)} puzzles from {len(files)} files ({failed} failed); '
          f'{better} beat the portfolio, total gain {numfmt.gain(gain)} '
          f'({"applied" if args.apply else "dry run, add --apply to save"})', flush=True)
