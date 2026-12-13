"""Fixed-angle, fixed-contact-topology linear-programming refinement.

This is a legitimate LP translation step, NOT a full sequential linear
programming rotation optimizer. For each currently non-overlapping pair, fix
one separating axis and solve for translations minimizing container side L.
Rotations are held constant; future SLP iterations can update active axes.
"""
import math

import numpy as np
from scipy.optimize import linprog

from squarepak.geometry.core import enclosing_side, vertices
from squarepak.models import Packing, Square
from squarepak.validation.checks import validate


def refine_translations(start: Packing, margin: float = 1e-9) -> Packing:
    """Shrink the box by moving squares (angles fixed), keeping each pair's current separating axis.

    Args:
        start (Packing): a strictly valid packing, n <= 150 (one constraint per pair).
        margin (float): minimum gap kept between squares, >= 0. Defaults to 1e-9.

    Returns:
        Packing: the LP result if it is valid and smaller, else start.

    Raises:
        ValueError: for an invalid start, n > 150, a negative margin, overlapping input
            squares, or an invalid LP result.
        RuntimeError: if the LP solver fails.
    """
    if not validate(start, tolerance=0.0).valid: raise ValueError("Invalid initial packing")
    n = start.n
    if n > 150: raise ValueError("LP refinement capped at n=150; pairwise O(n^2) constraints")
    if margin < 0: raise ValueError("margin must be nonnegative")
    verts = [vertices(s) for s in start.squares]
    # Variables: x_i, y_i for each square, L.
    rows, rhs = [], []
    def constraint(items, bound):
        """Append one LP row: sum(coefficient x variable) <= bound.

        Args:
            items (Iterable[tuple[int, float]]): (variable index, coefficient) pairs.
            bound (float): right-hand side.

        Returns:
            None.
        """
        row = np.zeros(2*n+1)
        for i, val in items: row[i] += val
        rows.append(row); rhs.append(bound)
    for i, v in enumerate(verts):
        min_dx = min(x - start.squares[i].x for x,y in v)
        max_dx = max(x - start.squares[i].x for x,y in v)
        min_dy = min(y - start.squares[i].y for x,y in v)
        max_dy = max(y - start.squares[i].y for x,y in v)
        constraint([(2*i,-1)], min_dx)  # x_i + min_dx >= 0
        constraint([(2*i,1),(2*n,-1)], -max_dx) # x_i + max_dx <= L
        constraint([(2*i+1,-1)], min_dy)
        constraint([(2*i+1,1),(2*n,-1)], -max_dy)
    # For each pair, find the axis with the largest current projection gap.
    for i in range(n):
        for j in range(i+1,n):
            axes = []
            for k in (i,j):
                angle = start.squares[k].angle
                axes.extend([(math.cos(angle),math.sin(angle)),(-math.sin(angle),math.cos(angle))])
            candidates = []
            for ax,ay in axes:
                ai = [x*ax+y*ay for x,y in verts[i]]
                bj = [x*ax+y*ay for x,y in verts[j]]
                # positive gap means j lies beyond i along axis
                candidates.append((min(bj)-max(ai), ax, ay, 1))
                candidates.append((min(ai)-max(bj), ax, ay, -1))
            gap, ax, ay, direction = max(candidates, key=lambda z:z[0])
            if gap < -1e-8: raise ValueError("Unexpected intersecting initial squares")
            if direction == 1:
                offset_i = max(x*ax+y*ay - (start.squares[i].x*ax+start.squares[i].y*ay) for x,y in verts[i])
                offset_j = min(x*ax+y*ay - (start.squares[j].x*ax+start.squares[j].y*ay) for x,y in verts[j])
                # i center dot axis - j center dot axis <= offset_j - offset_i - margin
                constraint([(2*i,ax),(2*i+1,ay),(2*j,-ax),(2*j+1,-ay)], offset_j-offset_i-margin)
            else:
                offset_j = max(x*ax+y*ay - (start.squares[j].x*ax+start.squares[j].y*ay) for x,y in verts[j])
                offset_i = min(x*ax+y*ay - (start.squares[i].x*ax+start.squares[i].y*ay) for x,y in verts[i])
                constraint([(2*j,ax),(2*j+1,ay),(2*i,-ax),(2*i+1,-ay)], offset_i-offset_j-margin)
    objective = np.zeros(2*n+1); objective[-1] = 1
    res = linprog(objective, A_ub=np.array(rows), b_ub=np.array(rhs),
                  bounds=[(None,None)]*(2*n)+[(0,None)], method="highs")
    if not res.success: raise RuntimeError(f"LP failed: {res.message}")
    candidate = Packing.from_squares((Square(float(res.x[2*i]),float(res.x[2*i+1]),start.squares[i].angle)
                                      for i in range(n)),source="lp-translation")
    if not validate(candidate,tolerance=0.0).valid: raise ValueError("LP produced invalid packing")
    return candidate if enclosing_side(candidate) < enclosing_side(start)-1e-10 else start
