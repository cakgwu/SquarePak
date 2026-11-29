"""Rotation-aware local nonlinear refinement. Experimental, CPU-only.

For each pair, retain a separating direction from the starting feasible packing.
The direction rotates with its owner square; SciPy SLSQP searches small changes
in translations and angles. All output is independently SAT-validated, and
only a strictly smaller feasible packing is returned.
"""
import math
import numpy as np
from scipy.optimize import minimize
from squarepak.models import Square, Packing
from squarepak.geometry.core import vertices, enclosing_side
from squarepak.validation.checks import validate


def _pair_topology(p):
    """For every pair, the separating axis (owned by one of the two squares) with the largest gap.

    Args:
        p (Packing): a valid packing.

    Returns:
        list[tuple[int, int, int, float, int]]: (i, j, owner square, axis offset 0 or 90
            degrees in radians, direction +1/-1) per pair.

    Raises:
        ValueError: if a pair is not separated.
    """
    verts = [vertices(s) for s in p.squares]
    pairs = []
    for i in range(p.n):
        for j in range(i + 1, p.n):
            options = []
            for owner in (i, j):
                theta = p.squares[owner].angle
                for offset in (0.0, math.pi / 2):
                    ax, ay = math.cos(theta + offset), math.sin(theta + offset)
                    a = [x * ax + y * ay for x, y in verts[i]]
                    b = [x * ax + y * ay for x, y in verts[j]]
                    options.append((min(b) - max(a), owner, offset, 1))
                    options.append((min(a) - max(b), owner, offset, -1))
            gap, owner, offset, direction = max(options, key=lambda z: z[0])
            if gap < -1e-8:
                raise ValueError('Input pair not separated')
            pairs.append((i, j, owner, offset, direction))
    return pairs


def refine_rotations(start: Packing, maxiter: int = 120,
                     max_angle_change: float = 0.08, margin: float = 1e-7) -> Packing:
    """Nonlinear refinement (SciPy SLSQP) of positions, angles and side, for small n.

    Each pair keeps its separating axis, which turns with its owner square.

    Args:
        start (Packing): a valid packing, 1 <= n <= 25.
        maxiter (int): SLSQP iterations, >= 1. Defaults to 120.
        max_angle_change (float): largest turn per square, radians, >= 0. Defaults to 0.08.
        margin (float): gap kept between squares, >= 0. Defaults to 1e-7.

    Returns:
        Packing: the result if it validates and is smaller, else start.

    Raises:
        ValueError: for an invalid start, n out of range or invalid settings.
    """
    if not validate(start, tolerance=0.0).valid:
        raise ValueError('Initial packing is invalid')
    if not 1 <= start.n <= 25:
        raise ValueError('Rotation refinement supports n=1..25 (CPU cost)')
    if maxiter < 1 or max_angle_change < 0 or margin < 0:
        raise ValueError('Invalid optimizer parameters')
    n = start.n
    pairs = _pair_topology(start)
    initial_side = enclosing_side(start)
    # x_i, y_i, theta_i, L; absolute coordinates permit free translation.
    x0 = np.array([v for s in start.squares for v in (s.x, s.y, s.angle)] + [initial_side + margin], dtype=float)
    def unpack(z):
        """Turn the SLSQP variable vector into squares.

        Args:
            z (numpy.ndarray): x, y, angle per square, then the side.

        Returns:
            list[Square]: the squares.
        """
        return [Square(float(z[3*i]), float(z[3*i+1]), float(z[3*i+2])) for i in range(n)]
    def constraints(z):
        """SLSQP inequality constraints (all must be >= 0): corners inside the box, pairs separated.

        Args:
            z (numpy.ndarray): x, y, angle per square, then the side.

        Returns:
            numpy.ndarray: constraint values.
        """
        squares = unpack(z)
        vs = [vertices(s) for s in squares]
        L = z[-1]
        values = []
        for poly in vs:
            for x, y in poly:
                values.extend((x, y, L-x, L-y))
        for i, j, owner, offset, direction in pairs:
            angle = squares[owner].angle + offset
            ax, ay = math.cos(angle), math.sin(angle)
            a = [x*ax+y*ay for x,y in vs[i]]
            b = [x*ax+y*ay for x,y in vs[j]]
            gap = min(b)-max(a) if direction == 1 else min(a)-max(b)
            values.append(gap-margin)
        return np.array(values)
    # Normalize first to make container constraints sensible.
    from squarepak.geometry.core import normalize
    start = normalize(start)
    x0 = np.array([v for s in start.squares for v in (s.x, s.y, s.angle)] + [initial_side + margin], dtype=float)
    bounds = []
    for s in start.squares:
        bounds.extend([(None,None),(None,None),(s.angle-max_angle_change,s.angle+max_angle_change)])
    bounds.append((math.sqrt(n),None))
    result = minimize(lambda z: z[-1], x0, method='SLSQP', bounds=bounds,
                      constraints=[{'type':'ineq','fun':constraints}],
                      options={'maxiter':maxiter,'ftol':1e-9,'disp':False})
    if not np.all(np.isfinite(result.x)):
        return start
    candidate = Packing.from_squares(unpack(result.x), source='rotation-slsqp')
    # Never trust the solver status alone; independently check exact output.
    if validate(candidate, tolerance=0.0).valid and enclosing_side(candidate) < initial_side-1e-8:
        return candidate
    return start
