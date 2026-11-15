"""Independent Goebel/Ellsworth-inspired 45-degree block and corner-staircase constructions.

No competitor coordinates or packing bank files are read. Shapes are enumerated
from integer parameters; all generated configurations pass SquarePak's own SAT.
"""
from __future__ import annotations
import math
from functools import lru_cache
from squarepak.models import Packing, Square
from squarepak.validation.checks import validate

ROOT2 = math.sqrt(2.)


def triangle(t: int) -> int:
    return t * (t + 1) // 2


def shape_side(tl: int, tr: int, br: int, bl: int, a: int, b: int) -> float | None:
    if min(tl, tr, br, bl) < 0 or min(a, b) < 1:
        return None
    side = max((tl + br + 2) / 2 + a / ROOT2,
               (tr + bl + 2) / 2 + b / ROOT2)
    adjacent = ((tl, tr), (tr, br), (br, bl), (bl, tl))
    if not all(u + v <= side + 1e-10 and u + v + 2 >= side - 1e-10
               for u, v in adjacent):
        return None
    return side


def construct(shape: tuple[int, int, int, int, int, int], clearance: float = 1e-10) -> Packing:
    tl, tr, br, bl, a, b = shape
    side = shape_side(*shape)
    if side is None:
        raise ValueError(f"Invalid diagonal shape {shape}")
    squares: list[Square] = []
    for t, corner in ((tl, 'TL'), (tr, 'TR'), (br, 'BR'), (bl, 'BL')):
        for col in range(t):
            for row in range(t - col):
                u, v = col + .5, row + .5
                x = u if corner in ('TL', 'BL') else side - u
                y = side - v if corner in ('TL', 'TR') else v
                squares.append(Square(x, y, 0.))
    d1_start, d2_start = (tl + 1) / ROOT2, (bl + 1) / ROOT2
    for i in range(a):
        for j in range(b):
            d1, d2 = d1_start + i + .5, d2_start + j + .5
            x = (d1 * ROOT2 - side + d2 * ROOT2) / 2
            y = (d2 * ROOT2 - d1 * ROOT2 + side) / 2
            squares.append(Square(x, y, math.pi / 4))
    # Scale centre locations only: a tiny positive gap at exact contacts.
    cx = sum(s.x for s in squares) / len(squares)
    cy = sum(s.y for s in squares) / len(squares)
    packing = Packing.from_squares(
        (Square(cx + (s.x - cx) * (1 + clearance),
                cy + (s.y - cy) * (1 + clearance), s.angle) for s in squares),
        source=f'diagonal-45-{tl}-{tr}-{br}-{bl}-{a}-{b}')
    return packing


@lru_cache(maxsize=16)
def enumerate_shapes(start_n: int, end_n: int, max_corner: int = 10, progress: bool = False) -> dict[int, tuple[float, tuple[int, ...]]]:
    """Find minimum analytical-side parameter shape per n in range.

    Enumeration is entirely arithmetic; SAT only runs for shortlisted candidates.
    """
    if not 1 <= start_n <= end_n <= 1000 or not 0 <= max_corner <= 40:
        raise ValueError('Expected 1 <= start_n <= end_n <= 1000 and 0 <= max_corner <= 40')
    tri = [triangle(i) for i in range(max_corner + 1)]
    best: dict[int, tuple[float, tuple[int, ...]]] = {}
    for tl in range(max_corner + 1):
        if progress:
            print(f"Shape enumeration: corner {tl+1}/{max_corner+1} ({100*(tl+1)/(max_corner+1):.1f}%)", flush=True)
        for tr in range(max_corner + 1):
            for br in range(max_corner + 1):
                for bl in range(max_corner + 1):
                    corners = tri[tl] + tri[tr] + tri[br] + tri[bl]
                    if corners >= end_n:
                        continue
                    for a in range(1, math.isqrt(end_n - corners) + 1):
                        # a*b lies in [start_n-corners, end_n-corners]
                        b0 = max(a, (start_n - corners + a - 1) // a, 1)
                        b1 = (end_n - corners) // a
                        for b in range(b0, b1 + 1):
                            n = corners + a*b
                            s = shape_side(tl, tr, br, bl, a, b)
                            if s is None:
                                continue
                            shape = (tl, tr, br, bl, a, b)
                            if n not in best or s < best[n][0] - 1e-12:
                                best[n] = (s, shape)
                            # Transposed block must also be considered: corner assignments
                            # are enumerated independently; rotations are equivalent.
    return best


def candidates(start_n: int, end_n: int, max_corner: int = 10,
               clearance: float = 1e-10):
    """Yield (n, Packing) only for strictly validated constructed shapes."""
    for n, (_s, shape) in sorted(enumerate_shapes(start_n, end_n, max_corner).items()):
        p = construct(shape, clearance)
        check = validate(p, tolerance=0.)
        if check.valid and p.n == n:
            yield n, p
