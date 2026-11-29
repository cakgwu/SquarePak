"""V2.11 L-extension: grow a non-integer record packing with grid strips.

Place a packing P (n0 squares, side s0) in the corner of a box of side
S = s0 + m. Fill the L-shaped border with axis-aligned unit squares:

    right strip  [s0, s0+m] x [0, s0]     -> m columns x floor(s0) rows
    top strip    [0, s0+m]  x [s0, s0+m]  -> floor(s0+m) columns x m rows

giving n = n0 + m*floor(s0) + m*floor(s0+m) squares in side s0 + m. Unlike the
older propagation.extend, the strips sit directly against the non-integer side,
so the fractional advantage of P (for example 3.707 instead of 4) carries over
to large n. Extended packings are seeds for further rounds. Fewer squares than
the formula count reuse the same side through monotone fill.
"""
from __future__ import annotations

import math

from squarepak.geometry.core import enclosing_side
from squarepak.models import Packing, Square
from squarepak.validation.checks import validate

GAP = 1e-9


def _normalized(p: Packing) -> tuple[list[Square], float]:
    """Shift a packing's squares so the bounding box starts at (0, 0), and measure its side.

    Args:
        p (Packing): the packing.

    Returns:
        tuple[list[Square], float]: (shifted squares, side).
    """
    xs, ys = [], []
    for s in p.squares:
        e = 0.5 * (abs(math.cos(s.angle)) + abs(math.sin(s.angle)))
        xs += [s.x - e, s.x + e]
        ys += [s.y - e, s.y + e]
    x0, y0 = min(xs), min(ys)
    side = max(max(xs) - x0, max(ys) - y0)
    return [Square(s.x - x0, s.y - y0, s.angle) for s in p.squares], side


def count_for(n0: int, s0: float, m: int) -> int:
    """Number of squares in an L-extension: n0 + m*floor(s0) + m*floor(s0 + m).

    Args:
        n0 (int): squares in the core packing.
        s0 (float): side of the core packing.
        m (int): width of the added L strip, >= 1.

    Returns:
        int: the extended packing's n.
    """
    return n0 + m * math.floor(s0) + m * math.floor(s0 + m)


def l_extend(p: Packing, m: int, gap: float = GAP) -> Packing:
    """Place P in the corner and add m-wide grid strips on the right and on top.

    Args:
        p (Packing): the core packing.
        m (int): strip width in squares, >= 1.
        gap (float): space between P and the strips. Defaults to GAP (1e-9).

    Returns:
        Packing: the extended packing, side about s0 + m (not validated here).
    """
    base, s0 = _normalized(p)
    rows = math.floor(s0)
    cols = math.floor(s0 + m)
    add = []
    for i in range(m):                       # right strip, beside P
        for j in range(rows):
            add.append(Square(s0 + gap + i + 0.5, j + 0.5, 0.0))
    for r in range(m):                       # top strip, full width
        for c in range(cols):
            add.append(Square(c + 0.5, s0 + gap + r + 0.5, 0.0))
    return Packing.from_squares(base + add, f'lextend-{p.n}+{m}|{p.source}')


def best_extensions(portfolio: dict[int, Packing], rounds: int = 3, max_n: int = 1000,
                    verbose: bool = False) -> dict[int, Packing]:
    """Find L-extensions that beat the portfolio, repeating so extensions can be extended again.

    Args:
        portfolio (dict[int, Packing]): current packings by n.
        rounds (int): extension passes. Defaults to 3.
        max_n (int): largest n to build. Defaults to 1000.
        verbose (bool): print how many packings each round built. Defaults to False.

    Returns:
        dict[int, Packing]: validated packings that beat the portfolio, by n.
    """
    cur = dict(portfolio)
    sides = {n: enclosing_side(p) for n, p in cur.items()}
    found: dict[int, Packing] = {}
    for rnd in range(rounds):
        plan: dict[int, tuple[float, int, int]] = {}
        for n0, s0 in sides.items():
            if abs(s0 - round(s0)) < 1e-6:     # integer sides gain nothing
                continue
            for m in range(1, 64):
                c = count_for(n0, s0, m)
                if c > max_n:
                    break
                target = s0 + m + GAP
                best_here = sides.get(c, float(math.ceil(math.sqrt(c))))
                if target < best_here - 1e-9 and (c not in plan or target < plan[c][0]):
                    plan[c] = (target, n0, m)
        if not plan:
            break
        built = 0
        for c, (target, n0, m) in sorted(plan.items()):
            q = l_extend(cur[n0], m)
            if q.n != c:
                continue
            v = validate(q, tolerance=0.0)
            if not v.valid or v.side >= sides.get(c, math.inf) - 1e-9:
                continue
            cur[c] = q
            sides[c] = v.side
            found[c] = q
            built += 1
        if verbose:
            print(f'L-extension round {rnd + 1}: {built} new packings', flush=True)
        if built == 0:
            break
    return found
