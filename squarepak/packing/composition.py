"""V2.3 independent bounding-box-safe block composition.

Combine an existing SquarePak packing with an independently generated rectangular
unit-square grid. Blocks occupy disjoint bounding rectangles, so no cross-block
SAT pair checks are necessary. This is a conservative two-block fault-line search,
not a general interlocking fault-line solver.
"""
from __future__ import annotations
import math
from squarepak.models import Packing, Square
from squarepak.geometry.core import bounds, normalize, enclosing_side
from squarepak.packing.grid import grid


def rectangular_grid(n: int, columns: int) -> Packing:
    """n upright squares in rows of `columns`.

    Args:
        n (int): number of squares, >= 1.
        columns (int): squares per row, 1 ... n.

    Returns:
        Packing: the grid (source "rect-grid-<n>-<columns>").

    Raises:
        ValueError: for invalid dimensions.
    """
    if n < 1 or not 1 <= columns <= n:
        raise ValueError('Invalid rectangular grid dimensions')
    return Packing.from_squares((Square(i % columns + .5, i // columns + .5)
                                for i in range(n)), f'rect-grid-{n}-{columns}')


def combine(a: Packing, b: Packing, axis: str = 'x', gap: float = 1e-8) -> Packing:
    """Join two packings across a straight vertical (axis "x") or horizontal (axis "y") fault line.

    The second packing is placed beside (or above) the first, separated by gap and centred
    on the other axis.

    Args:
        a (Packing): first block.
        b (Packing): second block.
        axis (str): "x" (b to the right of a) or "y" (b above a). Defaults to "x".
        gap (float): separation, > 0. Defaults to 1e-8.

    Returns:
        Packing: the combined, normalized packing.

    Raises:
        ValueError: for an invalid axis or a non-positive gap.
    """
    if axis not in ('x', 'y') or gap <= 0:
        raise ValueError('axis must be x/y and gap must be positive')
    a, b = normalize(a), normalize(b)
    _, _, ax, ay = bounds(a)
    _, _, bx, by = bounds(b)
    if axis == 'x':
        # Centre smaller block vertically to reduce the enclosing envelope.
        shift = (ay - by) / 2
        extra = (Square(s.x + ax + gap, s.y + shift, s.angle) for s in b.squares)
    else:
        shift = (ax - bx) / 2
        extra = (Square(s.x + shift, s.y + ay + gap, s.angle) for s in b.squares)
    return normalize(Packing.from_squares((*a.squares, *extra),
                  f'composition-{axis}-{a.source}-{b.source}'))


def candidate_sides(seeds: dict[int, Packing], n: int, max_block: int = 80,
                    max_grid_widths: int = 5):
    """Enumerate block compositions for n: a stored packing of k squares plus a grid of n - k.

    Only bounding-box arithmetic is done; nothing is built or validated here.

    Args:
        seeds (dict[int, Packing]): available packings by size.
        n (int): target size, >= 2.
        max_block (int): largest k tried. Defaults to 80.
        max_grid_widths (int): grid widths tried around sqrt(n - k), on each side.
            Defaults to 5.

    Yields:
        tuple: (estimated side, k, grid columns, axis "x" or "y", parent packing, n - k).
    """
    if n < 2 or max_block < 1 or max_grid_widths < 1:
        return
    for k in range(1, min(n - 1, max_block) + 1):
        parent = seeds.get(k)
        if parent is None:
            continue
        parent_side = enclosing_side(parent)
        rem = n - k
        root = math.sqrt(rem)
        widths = {max(1, min(rem, round(root) + d))
                  for d in range(-max_grid_widths, max_grid_widths + 1)}
        widths.update((1, rem))
        for w in sorted(widths):
            h = math.ceil(rem / w)
            for axis in ('x', 'y'):
                side = max(parent_side + (w if axis == 'x' else h) + 1e-8,
                           max(parent_side, h if axis == 'x' else w))
                yield side, k, w, axis, parent, rem


def best_candidate(seeds: dict[int, Packing], n: int, current_side: float,
                   max_block: int = 80, max_grid_widths: int = 5):
    """Build the best block composition for n, if it beats the current side.

    Args:
        seeds (dict[int, Packing]): available packings by size.
        n (int): target size.
        current_side (float): side to beat (by more than 1e-7).
        max_block (int): largest stored block tried. Defaults to 80.
        max_grid_widths (int): grid widths tried per block. Defaults to 5.

    Returns:
        tuple[Packing, int, int, str] | None: (packing, parent n, grid columns, axis), or
            None if no composition is estimated to be better. The packing is not validated.
    """
    best = None
    for entry in candidate_sides(seeds, n, max_block, max_grid_widths):
        if entry[0] < current_side - 1e-7 and (best is None or entry[0] < best[0]):
            best = entry
    if best is None:
        return None
    _, parent_n, w, axis, parent, rem = best
    candidate = combine(parent, rectangular_grid(rem, w), axis)
    return candidate, parent_n, w, axis
