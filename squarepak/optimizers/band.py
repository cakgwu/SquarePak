"""V2.17 band constructions for search-band.

Builds a starting layout for n unit squares in a box of side L from a
blueprint: one or more bands of tilted squares, with the rest of the box
filled by upright squares on grids anchored at the four corners. The layout
is allowed small overlaps (tol); the caller relaxes it (GPU Adam and/or CPU
float64 solve) and proves the result with the exact validator.

Shapes
  straight  one band crossing the box (a diagonal band is phi = 45 deg)
  double    two parallel straight bands
  v         two straight arms meeting at a vertex near a wall (a V)

The V-shaped band and the corner-block fill follow the approach described in
dostashev/square-packing (MIT): a V of tilted squares at a chosen angle, the
rest filled with axis-aligned corner blocks. Here the corner blocks are grown
greedily from each corner rather than chosen by an integer program.
"""
from __future__ import annotations

import math
from dataclasses import dataclass, field

import numpy as np

SHAPES = ('straight', 'double', 'v')


@dataclass
class Blueprint:
    shape: str
    phi: float              # band direction, degrees (arms of a V: +phi and 180 - phi)
    tilt: float             # square tilt, degrees, folded into [-45, 45)
    width: int              # rows of squares across the band
    offset: float           # perpendicular shift of the band from the box centre
    stagger: float          # along-band shift of alternate rows, in square lengths
    vertex: float = 0.5     # V only: vertex position along the bottom wall, fraction of L
    lift: float = 0.0       # V only: vertex height above the bottom wall
    gap2: float = 4.0       # double only: distance between the two bands
    extra: dict = field(default_factory=dict)

    def label(self) -> str:
        s = f'{self.shape} phi{self.phi:.0f} tilt{self.tilt:.0f} w{self.width} off{self.offset:+.2f}'
        if self.stagger:
            s += f' st{self.stagger:.2f}'
        if self.shape == 'v':
            s += f' vx{self.vertex:.2f} lift{self.lift:.1f}'
        if self.shape == 'double':
            s += f' sep{self.gap2:.1f}'
        return s


def random_blueprint(rng, shapes=SHAPES) -> Blueprint:
    """A fresh blueprint, centred on what holds the most squares (diagonal-ish bands,
    squares tilted 18-32 degrees, narrow strips), with wide tails for exploration."""
    shape = str(rng.choice(shapes))
    if shape == 'v':
        phi = float(np.clip(rng.normal(55, 10), 30, 80))
    else:
        phi = float(np.clip(rng.normal(45, 6), 25, 65))
    return Blueprint(shape=shape, phi=phi,
                     tilt=float(np.clip(rng.normal(25, 5), 10, 44)),
                     width=int(rng.choice([1, 1, 2, 2, 2, 3])),
                     offset=float(np.clip(rng.normal(0, 0.6), -3, 3)),
                     stagger=float(rng.uniform(0, 0.8)),
                     vertex=float(rng.uniform(0.3, 0.7)), lift=float(rng.uniform(0.0, 2.0)),
                     gap2=float(rng.uniform(3.0, 8.0)))


def mutate(bp: Blueprint, rng) -> Blueprint:
    """A nearby blueprint: small changes to every continuous parameter."""
    return Blueprint(shape=bp.shape,
                     phi=float(np.clip(bp.phi + rng.normal(0, 1.5), 20, 85)),
                     tilt=float(np.clip(bp.tilt + rng.normal(0, 1.5), 5, 44.9)),
                     width=int(np.clip(bp.width + rng.choice([-1, 0, 0, 0, 1]), 1, 5)),
                     offset=float(bp.offset + rng.normal(0, 0.15)),
                     stagger=float(np.clip(bp.stagger + rng.normal(0, 0.1), 0, 1)),
                     vertex=float(np.clip(bp.vertex + rng.normal(0, 0.03), 0.1, 0.9)),
                     lift=float(np.clip(bp.lift + rng.normal(0, 0.2), 0, 4)),
                     gap2=float(np.clip(bp.gap2 + rng.normal(0, 0.3), 2, 12)))


# --------------------------------------------------------------------------- geometry

def _ext(t):
    return 0.5 * (np.abs(np.cos(t)) + np.abs(np.sin(t)))


def penetration(a: np.ndarray, B: np.ndarray, h0: float = 0.5) -> np.ndarray:
    """Overlap depth of square a (x, y, t) with each square in B (m, 3); <= 0 means apart."""
    if len(B) == 0:
        return np.zeros(0)
    terms = []
    for (xa, ya, ta, xb, yb, tb) in ((a[0], a[1], a[2], B[:, 0], B[:, 1], B[:, 2]),
                                     (B[:, 0], B[:, 1], B[:, 2], a[0], a[1], a[2])):
        for off in (0.0, math.pi / 2):
            phi = ta + off
            d = (xb - xa) * np.cos(phi) + (yb - ya) * np.sin(phi)
            al = tb - phi
            r = h0 * (np.abs(np.cos(al)) + np.abs(np.sin(al)))
            terms.append(h0 + r - np.abs(d))
    return np.minimum.reduce(np.broadcast_arrays(*terms))


def _clip_segment(p, u, L):
    """Intersect the line p + s*u with the box [0, L]^2; returns (s0, s1) or None."""
    s0, s1 = -1e9, 1e9
    for k in range(2):
        if abs(u[k]) < 1e-12:
            if p[k] < 0 or p[k] > L:
                return None
            continue
        a, b = (0 - p[k]) / u[k], (L - p[k]) / u[k]
        s0, s1 = max(s0, min(a, b)), min(s1, max(a, b))
    return (s0, s1) if s1 > s0 else None


def _band_rows(p0, u, s0, s1, bp: Blueprint, L, tol):
    """Tilted squares along the segment p0 + s*u, s in [s0, s1]."""
    th = math.radians(bp.tilt)
    rel = math.atan2(u[1], u[0]) - th
    along = 1.0 / max(abs(math.cos(rel)), abs(math.sin(rel)))      # same-tilt spacing along u
    v = np.array([-u[1], u[0]])
    out = []
    for r in range(bp.width):
        off = (r - (bp.width - 1) / 2) * along
        shift = (bp.stagger * along) * (r % 2)
        s = s0 + 0.5 * along + shift
        while s <= s1 - 0.5 * along + 1e-9:
            c = p0 + u * s + v * off
            e = _ext(th)
            if -tol <= c[0] - e and c[0] + e <= L + tol and -tol <= c[1] - e and c[1] + e <= L + tol:
                out.append((c[0], c[1], th))
            s += along
    return out


def band_squares(bp: Blueprint, L: float, tol: float) -> np.ndarray:
    ctr = np.array([L / 2, L / 2])
    rows = []
    if bp.shape in ('straight', 'double'):
        a = math.radians(bp.phi)
        u = np.array([math.cos(a), math.sin(a)])
        v = np.array([-u[1], u[0]])
        offs = [bp.offset] if bp.shape == 'straight' else [bp.offset - bp.gap2 / 2, bp.offset + bp.gap2 / 2]
        for o in offs:
            p = ctr + v * o
            seg = _clip_segment(p, u, L)
            if seg:
                rows += _band_rows(p, u, seg[0], seg[1], bp, L, tol)
    else:                                            # V: vertex near the bottom wall, two arms up
        vx = np.array([bp.vertex * L, bp.lift])
        for ang in (bp.phi, 180.0 - bp.phi):
            a = math.radians(ang)
            u = np.array([math.cos(a), math.sin(a)])
            seg = _clip_segment(vx, u, L)
            if seg:
                rows += _band_rows(vx, u, max(0.0, seg[0]), seg[1], bp, L, tol)
    if not rows:
        return np.zeros((0, 3))
    B = np.array(rows)
    keep = []                                         # drop band squares that collide (arm joins)
    for i in range(len(B)):
        if not keep or penetration(B[i], B[keep]).max() <= tol:
            keep.append(i)
    return B[keep]


def band_lines(bp: Blueprint, L: float) -> list[tuple[np.ndarray, np.ndarray]]:
    """(point, unit normal) of each band's centre line, used to split the box into regions."""
    ctr = np.array([L / 2, L / 2])
    out = []
    if bp.shape in ('straight', 'double'):
        a = math.radians(bp.phi)
        nrm = np.array([-math.sin(a), math.cos(a)])
        offs = [bp.offset] if bp.shape == 'straight' else [bp.offset - bp.gap2 / 2, bp.offset + bp.gap2 / 2]
        out = [(ctr + nrm * o, nrm) for o in offs]
    else:
        vx = np.array([bp.vertex * L, bp.lift])
        for ang in (bp.phi, 180.0 - bp.phi):
            a = math.radians(ang)
            out.append((vx, np.array([-math.sin(a), math.cos(a)])))
    return out


def _grid(L, xr: bool, yt: bool):
    k = int(math.floor(L))
    xs = [(L - i - .5) if xr else (i + .5) for i in range(k)]
    ys = [(L - j - .5) if yt else (j + .5) for j in range(k)]
    return [(x, y) for x in xs for y in ys]


def _fits(cx, cy, up, fixed, tol):
    if len(up):
        dx, dy = np.abs(up[:, 0] - cx), np.abs(up[:, 1] - cy)
        if np.any((dx < 1 - 1e-9) & (dy < 1 - 1e-9) & (np.minimum(1 - dx, 1 - dy) > tol)):
            return False
    if len(fixed) and penetration(np.array([cx, cy, 0.0]), fixed).max() > tol:
        return False
    return True


def corner_fill(L: float, fixed: np.ndarray, tol: float, lines=()) -> np.ndarray:
    """Upright squares filling each region between bands with one corner-anchored grid.

    The band centre lines split the box into regions. Each region gets the grid
    alignment (left or right, bottom or top) that fits the most squares there,
    so every region is a block flush against two walls, as in the record packings.
    """
    def label(x, y):
        return tuple(bool(np.dot(np.array([x, y]) - p, nv) > 0) for p, nv in lines)

    anchors = [(xr, yt) for xr in (False, True) for yt in (False, True)]
    grids = {a: _grid(L, *a) for a in anchors}
    regions = sorted({label(x, y) for a in anchors for x, y in grids[a]})
    up = np.zeros((0, 2))
    for reg in regions:
        best = None
        for a in anchors:
            pts = [(x, y) for x, y in grids[a] if label(x, y) == reg]
            pts.sort(key=lambda q: min(q[0], L - q[0]) + min(q[1], L - q[1]))   # wall-first
            got, tmp = [], up.copy()
            for x, y in pts:
                if _fits(x, y, tmp, fixed, tol):
                    got.append((x, y))
                    tmp = np.vstack([tmp, [x, y]])
            if best is None or len(got) > len(best):
                best = got
        if best:
            up = np.vstack([up, np.array(best)])
    return np.column_stack([up, np.zeros(len(up))]) if len(up) else np.zeros((0, 3))


def overlap_scores(a: np.ndarray, L: float) -> np.ndarray:
    from squarepak.optimizers.basin_core import square_violation
    return square_violation(a, L)


def band_axes(bp: Blueprint, L: float):
    """Each band as (point, unit direction, start): a full line (start=None) or a ray (V arm)."""
    ctr = np.array([L / 2, L / 2])
    if bp.shape in ('straight', 'double'):
        a = math.radians(bp.phi)
        u = np.array([math.cos(a), math.sin(a)])
        nv = np.array([-u[1], u[0]])
        offs = [bp.offset] if bp.shape == 'straight' else [bp.offset - bp.gap2 / 2, bp.offset + bp.gap2 / 2]
        return [(ctr + nv * o, u, None) for o in offs]
    vx = np.array([bp.vertex * L, bp.lift])
    out = []
    for ang in (bp.phi, 180.0 - bp.phi):
        a = math.radians(ang)
        out.append((vx, np.array([math.cos(a), math.sin(a)]), 0.0))
    return out


def _strip_dist(pts: np.ndarray, axes) -> np.ndarray:
    """Distance from each point to the nearest band axis (line or ray)."""
    best = np.full(len(pts), np.inf)
    for p, u, s0 in axes:
        rel = pts - p
        s = rel @ u
        if s0 is not None:
            s = np.maximum(s, s0)
        d = np.linalg.norm(rel - np.outer(s, u), axis=1)
        best = np.minimum(best, d)
    return best


def _upright(L, axes, half, lines):
    """Corner-anchored upright grids per region, leaving the band strip empty."""
    def label(x, y):
        return tuple(bool(np.dot(np.array([x, y]) - p, nv) > 0) for p, nv in lines)
    anchors = [(xr, yt) for xr in (False, True) for yt in (False, True)]
    grids = {}
    for a in anchors:
        g = np.array(_grid(L, *a))
        grids[a] = g[_strip_dist(g, axes) >= half]
    regions = sorted({label(x, y) for a in anchors for x, y in grids[a]})
    up = np.zeros((0, 2))
    for reg in regions:
        best = None
        for a in anchors:
            got, tmp = [], up.copy()
            for x, y in grids[a]:
                if label(x, y) != reg:
                    continue
                if len(tmp):
                    dx, dy = np.abs(tmp[:, 0] - x), np.abs(tmp[:, 1] - y)
                    if np.any((dx < 1 - 1e-9) & (dy < 1 - 1e-9)):
                        continue
                got.append((x, y))
                tmp = np.vstack([tmp, [x, y]])
            if best is None or len(got) > len(best):
                best = got
        if best:
            up = np.vstack([up, np.array(best)])
    return np.column_stack([up, np.zeros(len(up))]) if len(up) else np.zeros((0, 3))


def _tilted_fill(L, axes, half, tilt_deg, fixed, tol, step=0.07):
    """Greedy tilted squares in the strip, swept along each band from its start."""
    th = math.radians(tilt_deg)
    e = float(_ext(th))
    placed = [tuple(r) for r in fixed]
    arr = np.array(placed) if placed else np.zeros((0, 3))
    added = 0
    for p, u, s0 in axes:
        nv = np.array([-u[1], u[0]])
        seg = _clip_segment(p, u, L)
        if not seg:
            continue
        lo = seg[0] if s0 is None else max(s0, seg[0])
        ss = np.arange(lo, seg[1] + step, step)
        ws = np.arange(-half - 0.6, half + 0.6 + 1e-9, step)
        S, W = np.meshgrid(ss, ws, indexing='ij')
        C = p + np.outer(S.ravel(), u) + np.outer(W.ravel(), nv)
        ok = (C[:, 0] - e >= -tol) & (C[:, 0] + e <= L + tol) & (C[:, 1] - e >= -tol) & (C[:, 1] + e <= L + tol)
        C = C[ok]
        for cx, cy in C:
            if len(arr):
                near = (np.abs(arr[:, 0] - cx) < 1.5) & (np.abs(arr[:, 1] - cy) < 1.5)
                if near.any() and penetration(np.array([cx, cy, th]), arr[near]).max() > tol:
                    continue
            arr = np.vstack([arr, [cx, cy, th]])
            added += 1
    return arr


def construct(bp: Blueprint, L: float, n: int, tol: float = 0.05):
    """Layout for n squares at side L from blueprint bp; returns (array or None, count)."""
    axes = band_axes(bp, L)
    half = 0.5 + 0.5 * bp.width * 0.9          # strip half-width kept free of upright squares
    half += bp.stagger * 0.5
    U = _upright(L, axes, half, band_lines(bp, L))
    a = _tilted_fill(L, axes, half, bp.tilt, U, tol)
    m = len(a)
    if m < n:
        return None, m
    if m > n:                                    # drop the most crowded squares first
        v = overlap_scores(a, L)
        a = a[np.argsort(v, kind='stable')[:n]]
    return a, m
