"""V2.18 blueprint constructions for search-band.

Builds a starting layout for n unit squares in a box of side L from a
blueprint: zones of tilted squares, with the rest of the box filled by upright
squares on grids anchored at the box corners. The layout may have small
overlaps (tol); the caller relaxes it (GPU Adam and/or CPU float64 solve) and
proves the result with the exact validator.

Shapes
  straight     one band crossing the box (a diagonal band is phi = 45 deg)
  double       two parallel straight bands
  v            two arms meeting at a vertex near the bottom wall (a V)
  corner       a band from the bottom-left corner that stops partway (extent)
  herringbone  a straight band whose two halves tilt opposite ways (+tilt / -tilt)
  patch        a rectangle of tilted squares set into upright blocks
               (patch-and-bank), standing on the bottom wall
  composition  two rectangles in opposite corners, each with its own diagonal
               band and upright fill, the rest upright
  redesign     keep your current best packing, clear one square region and
               rebuild it with tilted and upright squares
  stacks       (V2.19) an L frame of two wide patches of leaning stacks: columns
               of squares tilted 3-12 degrees, 3-9 squares wide, one patch along
               the left wall and one along the bottom (or just one), upright
               squares filling the ends and the rest of the box
  lframe       (V2.19) the same frame with steeper (12-25 degree), narrower
               (3-6 wide) bands, the "two wide bands at about 20 degrees in an L"
               reported for mid-size boxes

The V-shaped band, the corner-block fill and the opposite-corner compositions
follow the approach described in dostashev/square-packing (MIT). Patch-and-bank
follows the description in the BuddenPing/PingYou n=302 certificate. Upright
blocks are grown greedily per region rather than chosen by an integer program.
"""
from __future__ import annotations

import math
from dataclasses import dataclass, field

import numpy as np

SHAPES = ('straight', 'double', 'v', 'corner', 'herringbone', 'patch', 'composition', 'redesign',
          'stacks', 'lframe')
DEFAULT_SHAPES = ('straight', 'double', 'corner', 'herringbone', 'patch', 'composition', 'redesign')


@dataclass
class Blueprint:
    """A recipe for a starting layout: where the tilted squares go; upright squares fill the rest.

    Shapes: "straight", "double", "v", "corner", "herringbone" (bands of tilted squares),
    "patch" and "composition" (rectangles of tilted squares), "redesign" (rebuild a region
    of the current packing), "stacks" and "lframe" (tilted patches leaning on the walls).
    Each field is used only by the shapes named in its comment.

    Attributes:
        shape (str): one of SHAPES.
        phi (float): band direction, degrees (arms of a V: +phi and 180 - phi).
        tilt (float): square tilt, degrees.
        width (int): rows of squares across a band.
        offset (float): perpendicular shift of a band from the box centre (or corner).
        stagger (float): extra strip width; for redesign, which fill goes first.
        vertex (float): v: vertex position along the bottom wall, fraction of L.
        lift (float): v: vertex height above the bottom wall.
        gap2 (float): double: distance between the two bands.
        extent (float): corner: band length as a fraction of the diagonal.
        px, pw, ph (float): patch: left edge (fraction of the free width), width, height.
        ra, rb, rc, rd (float): composition: bottom-left and top-right rectangle sizes.
        cx, cy (float): redesign: region centre, fractions of L.
        r (float): redesign: region half-size.
        wv, wh (int): stacks/lframe: rows in the left-wall and bottom patches (wh 0 = none).
        ov, oh (float): stacks/lframe: patch positions, fractions of their free room.
        extra (dict): free-form extra values.
    """
    shape: str
    phi: float              # band direction, degrees (arms of a V: +phi and 180 - phi)
    tilt: float             # square tilt, degrees
    width: int              # rows of squares across a band
    offset: float           # perpendicular shift of a band from the box centre (or corner)
    stagger: float          # extra strip width, and for redesign which fill goes first
    vertex: float = 0.5     # v: vertex position along the bottom wall, fraction of L
    lift: float = 0.0       # v: vertex height above the bottom wall
    gap2: float = 4.0       # double: distance between the two bands
    extent: float = 0.6     # corner: band length as a fraction of the diagonal
    px: float = 0.0         # patch: left edge, fraction of the free width
    pw: float = 4.0         # patch: width
    ph: float = 6.0         # patch: height
    ra: float = 6.0         # composition: bottom-left rectangle width
    rb: float = 6.0         # composition: bottom-left rectangle height
    rc: float = 6.0         # composition: top-right rectangle width
    rd: float = 6.0         # composition: top-right rectangle height
    cx: float = 0.5         # redesign: region centre, fraction of L
    cy: float = 0.5
    r: float = 2.5          # redesign: region half-size
    wv: int = 6             # stacks/lframe: rows in the patch along the left wall
    wh: int = 6             # stacks/lframe: rows in the patch along the bottom (0 = none)
    ov: float = 0.5         # stacks/lframe: left patch position, fraction of its free lean room
    oh: float = 0.5         # stacks/lframe: bottom patch position, fraction of its free lean room
    extra: dict = field(default_factory=dict)

    def label(self) -> str:
        """Short human-readable description of the blueprint (only the fields its shape uses).

        Returns:
            str: e.g. "straight tilt25 phi45 w2 off+0.10".
        """
        s = f'{self.shape} tilt{self.tilt:.0f}'
        if self.shape in ('straight', 'double', 'v', 'corner', 'herringbone'):
            s += f' phi{self.phi:.0f} w{self.width} off{self.offset:+.2f}'
        if self.shape == 'v':
            s += f' vx{self.vertex:.2f} lift{self.lift:.1f}'
        if self.shape == 'double':
            s += f' sep{self.gap2:.1f}'
        if self.shape == 'corner':
            s += f' ext{self.extent:.2f}'
        if self.shape == 'patch':
            s += f' x{self.px:.2f} {self.pw:.1f}x{self.ph:.1f}'
        if self.shape == 'composition':
            s += f' w{self.width} {self.ra:.1f}x{self.rb:.1f}+{self.rc:.1f}x{self.rd:.1f}'
        if self.shape in ('stacks', 'lframe'):
            s += f' left{self.wv} bottom{self.wh} pos({self.ov:.2f},{self.oh:.2f})'
        if self.shape == 'redesign':
            s += f' at({self.cx:.2f},{self.cy:.2f}) r{self.r:.1f} {"tilted-first" if self.stagger < 0.5 else "upright-first"}'
        return s


def random_blueprint(rng, shapes=DEFAULT_SHAPES) -> Blueprint:
    """A fresh random blueprint, centred on what holds the most squares, with wide tails for exploration.

    Args:
        rng (numpy.random.Generator): random source.
        shapes (Sequence[str]): shapes to choose from. Defaults to DEFAULT_SHAPES.

    Returns:
        Blueprint: the new blueprint.
    """
    shape = str(rng.choice(shapes))
    phi = float(np.clip(rng.normal(55, 10), 30, 80)) if shape == 'v' else float(np.clip(rng.normal(45, 6), 25, 65))
    a, b = float(rng.uniform(4, 12)), float(rng.uniform(4, 12))
    if shape == 'stacks':
        tilt = float(rng.uniform(3, 12))
    elif shape in ('lframe', 'v'):
        tilt = float(rng.uniform(12, 25))
    else:
        tilt = float(np.clip(rng.normal(25, 5), 10, 44))
    wide = shape in ('stacks', 'lframe', 'v')
    return Blueprint(shape=shape, phi=phi,
                     tilt=tilt,
                     width=int(rng.integers(3, 7)) if wide else int(rng.choice([1, 1, 2, 2, 2, 3])),
                     wv=int(rng.integers(3, 10)) if shape == 'stacks' else int(rng.integers(3, 7)),
                     wh=int(rng.choice([0] + list(range(3, 10 if shape == 'stacks' else 7)))),
                     ov=float(rng.uniform(0, 1)), oh=float(rng.uniform(0, 1)),
                     offset=float(np.clip(rng.normal(0, 0.6), -3, 3)),
                     stagger=float(rng.uniform(0, 0.8)),
                     vertex=float(rng.uniform(0.3, 0.7)), lift=float(rng.uniform(0.0, 2.0)),
                     gap2=float(rng.uniform(3.0, 8.0)),
                     extent=float(rng.uniform(0.3, 0.9)),
                     px=float(rng.choice([0.0, rng.uniform(0, 1)])),
                     pw=float(rng.uniform(2.2, 6.0)), ph=float(rng.uniform(3.0, 12.0)),
                     ra=a, rb=b, rc=float(rng.uniform(4, 12)), rd=float(rng.uniform(4, 12)),
                     cx=float(rng.uniform(0.1, 0.9)), cy=float(rng.uniform(0.1, 0.9)),
                     r=float(rng.uniform(1.6, 4.0)))


def mutate(bp: Blueprint, rng) -> Blueprint:
    """A nearby blueprint: small random changes to every parameter (same shape).

    Args:
        bp (Blueprint): the blueprint to change.
        rng (numpy.random.Generator): random source.

    Returns:
        Blueprint: the changed copy (values clipped to their allowed ranges).
    """
    g = rng.normal
    return Blueprint(shape=bp.shape,
                     phi=float(np.clip(bp.phi + g(0, 1.5), 20, 85)),
                     tilt=float(np.clip(bp.tilt + g(0, 1.5), 5, 44.9)),
                     width=int(np.clip(bp.width + rng.choice([-1, 0, 0, 0, 1]), 1, 8)),
                     offset=float(bp.offset + g(0, 0.15)),
                     stagger=float(np.clip(bp.stagger + g(0, 0.1), 0, 1)),
                     vertex=float(np.clip(bp.vertex + g(0, 0.03), 0.1, 0.9)),
                     lift=float(np.clip(bp.lift + g(0, 0.2), 0, 4)),
                     gap2=float(np.clip(bp.gap2 + g(0, 0.3), 2, 12)),
                     extent=float(np.clip(bp.extent + g(0, 0.04), 0.15, 1.0)),
                     px=float(np.clip(bp.px + g(0, 0.03), 0, 1)),
                     pw=float(np.clip(bp.pw + g(0, 0.2), 1.5, 12)),
                     ph=float(np.clip(bp.ph + g(0, 0.3), 1.5, 40)),
                     ra=float(np.clip(bp.ra + g(0, 0.3), 2, 40)), rb=float(np.clip(bp.rb + g(0, 0.3), 2, 40)),
                     rc=float(np.clip(bp.rc + g(0, 0.3), 2, 40)), rd=float(np.clip(bp.rd + g(0, 0.3), 2, 40)),
                     cx=float(np.clip(bp.cx + g(0, 0.02), 0, 1)), cy=float(np.clip(bp.cy + g(0, 0.02), 0, 1)),
                     r=float(np.clip(bp.r + g(0, 0.2), 1.2, 6)),
                     wv=int(np.clip(bp.wv + rng.choice([-1, 0, 0, 0, 1]), 1, 12)),
                     wh=int(np.clip(bp.wh + rng.choice([-1, 0, 0, 0, 1]), 0, 12)) if bp.wh else 0,
                     ov=float(np.clip(bp.ov + g(0, 0.05), 0, 1)), oh=float(np.clip(bp.oh + g(0, 0.05), 0, 1)))


# --------------------------------------------------------------------------- geometry

def _ext(t):
    """Half-width of the bounding box of unit squares at angle t.

    Args:
        t (numpy.ndarray | float): angles, radians.

    Returns:
        numpy.ndarray | float: 0.5 x (|cos t| + |sin t|).
    """
    return 0.5 * (np.abs(np.cos(t)) + np.abs(np.sin(t)))


def penetration(a: np.ndarray, B: np.ndarray, h0: float = 0.5) -> np.ndarray:
    """Overlap depth of square a with each square in B (<= 0 means apart).

    Args:
        a (numpy.ndarray): (3,) x, y, angle.
        B (numpy.ndarray): (m, 3) squares.
        h0 (float): half side. Defaults to 0.5.

    Returns:
        numpy.ndarray: (m,) depths.
    """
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


def _clip_segment(p, u, x0, y0, x1, y1):
    """Intersect the line p + s*u with the box [x0, x1] x [y0, y1].

    Args:
        p (array-like): point on the line.
        u (array-like): direction.
        x0 (float): box left.
        y0 (float): box bottom.
        x1 (float): box right.
        y1 (float): box top.

    Returns:
        tuple[float, float] | None: (s0, s1) parameter range inside the box, or None.
    """
    s0, s1 = -1e9, 1e9
    for k, (lo, hi) in enumerate(((x0, x1), (y0, y1))):
        if abs(u[k]) < 1e-12:
            if p[k] < lo or p[k] > hi:
                return None
            continue
        a, b = (lo - p[k]) / u[k], (hi - p[k]) / u[k]
        s0, s1 = max(s0, min(a, b)), min(s1, max(a, b))
    return (s0, s1) if s1 > s0 else None


@dataclass
class Axis:
    """A strip of tilted squares along p + s*u for s in [s0, s1], inside a clipping box.

    Attributes:
        p (numpy.ndarray): point on the strip's centre line.
        u (numpy.ndarray): unit direction.
        s0 (float): start parameter.
        s1 (float): end parameter.
        tilts (tuple): one tilt (radians), or (left half, right half) for herringbone.
        clip (tuple): (x0, y0, x1, y1) box the strip is confined to.
    """
    p: np.ndarray
    u: np.ndarray
    s0: float
    s1: float
    tilts: tuple            # one tilt (radians), or (left half, right half) for herringbone
    clip: tuple             # (x0, y0, x1, y1)


@dataclass
class Plan:
    """Geometry of a blueprint at a given side.

    Attributes:
        axes (list[Axis]): tilted strips.
        rects (list[tuple]): (x0, y0, x1, y1, tilt) fully tilted rectangles (patches).
        regions (list[Callable]): functions pts -> bool mask; each region gets one upright grid.
        half (float): strip half-width kept free of upright squares.
    """
    axes: list
    rects: list             # (x0, y0, x1, y1, tilt) fully tilted zones (patches)
    regions: list           # callables pts -> bool mask, each filled with one upright grid
    half: float             # strip half-width kept free of upright squares


def _axis(p, u, L, tilt, s_lo=None, s_hi=None, clip=None, tilts=None):
    """Build an Axis clipped to the box (and optionally to [s_lo, s_hi]).

    Args:
        p (array-like): point on the line.
        u (array-like): direction.
        L (float): box side.
        tilt (float): square tilt, radians.
        s_lo (float | None): lower parameter limit. Defaults to None.
        s_hi (float | None): upper parameter limit. Defaults to None.
        clip (tuple | None): clipping box; default the whole box. Defaults to None.
        tilts (tuple | None): two tilts for herringbone. Defaults to None.

    Returns:
        Axis | None: the strip, or None if nothing of it lies in the box.
    """
    box = clip or (0.0, 0.0, L, L)
    seg = _clip_segment(p, u, *box)
    if not seg:
        return None
    s0 = seg[0] if s_lo is None else max(seg[0], s_lo)
    s1 = seg[1] if s_hi is None else min(seg[1], s_hi)
    if s1 <= s0:
        return None
    return Axis(np.asarray(p, float), np.asarray(u, float), s0, s1, tilts or (tilt,), box)


def band_axes(bp: Blueprint, L: float) -> list:
    """The tilted strips of a blueprint at side L (empty for patch and redesign).

    Args:
        bp (Blueprint): the blueprint.
        L (float): box side.

    Returns:
        list[Axis]: the strips.
    """
    return [a for a in _plan(bp, L).axes]


def _side_regions(axes, L):
    """Regions of the box split by each strip, used to give each region its own upright grid.

    Args:
        axes (list[Axis]): the strips.
        L (float): box side.

    Returns:
        list[Callable[[numpy.ndarray], numpy.ndarray]]: one mask function per region.
    """
    def labels(pts):
        """For each point, which side of each strip it lies on (0 where it is not alongside the strip).

        Args:
            pts (numpy.ndarray): (m, 2) points.

        Returns:
            numpy.ndarray: (m, number of strips) labels in {-1, 0, 1}.
        """
        cols = []
        for ax in axes:
            rel = pts - ax.p
            s = rel @ ax.u
            nv = np.array([-ax.u[1], ax.u[0]])
            side = np.where(rel @ nv > 0, 1, -1)
            inside = (s >= ax.s0 - 0.5) & (s <= ax.s1 + 0.5)
            cols.append(np.where(inside, side, 0))
        return np.stack(cols, axis=1) if cols else np.zeros((len(pts), 0), int)
    probe = np.array([(x + .5, y + .5) for x in range(int(L)) for y in range(int(L))], float)
    keys = sorted({tuple(r) for r in labels(probe)})
    return [(lambda pts, k=np.array(k): np.all(labels(pts) == k, axis=1)) for k in keys]


def _plan(bp: Blueprint, L: float) -> Plan:
    """Turn a blueprint into strips, tilted rectangles and upright regions at side L.

    Args:
        bp (Blueprint): the blueprint.
        L (float): box side.

    Returns:
        Plan: the geometry.
    """
    t = math.radians(bp.tilt)
    half = 0.5 + 0.5 * bp.width * 0.9 + bp.stagger * 0.5
    ctr = np.array([L / 2, L / 2])
    axes, rects, regions = [], [], []
    if bp.shape in ('straight', 'double', 'herringbone'):
        a = math.radians(bp.phi)
        u = np.array([math.cos(a), math.sin(a)])
        nv = np.array([-u[1], u[0]])
        offs = [bp.offset - bp.gap2 / 2, bp.offset + bp.gap2 / 2] if bp.shape == 'double' else [bp.offset]
        tl = (t, -t) if bp.shape == 'herringbone' else None
        axes = [x for x in (_axis(ctr + nv * o, u, L, t, tilts=tl) for o in offs) if x]
    elif bp.shape == 'v':
        vx = np.array([bp.vertex * L, bp.lift])
        for ang in (bp.phi, 180.0 - bp.phi):
            a = math.radians(ang)
            x = _axis(vx, np.array([math.cos(a), math.sin(a)]), L, t, s_lo=0.0)
            if x:
                axes.append(x)
    elif bp.shape == 'corner':
        a = math.radians(bp.phi)
        u = np.array([math.cos(a), math.sin(a)])
        nv = np.array([-u[1], u[0]])
        p = nv * bp.offset
        seg = _clip_segment(p, u, 0, 0, L, L)
        if seg:
            x = _axis(p, u, L, t, s_hi=seg[0] + bp.extent * (seg[1] - seg[0]))
            if x:
                axes.append(x)
    elif bp.shape == 'patch':
        w, h = min(bp.pw, L - 1), min(bp.ph, L - 1)
        x0 = bp.px * (L - w)
        rects.append((x0, 0.0, x0 + w, h, t))
        cxp, cyp = x0 + w / 2, h / 2
        for sx in (-1, 1):
            for sy in (-1, 1):
                regions.append(lambda pts, sx=sx, sy=sy: (np.sign(pts[:, 0] - cxp + 1e-9) == sx)
                               & (np.sign(pts[:, 1] - cyp + 1e-9) == sy))
    elif bp.shape == 'composition':
        a, b = min(bp.ra, L - 2), min(bp.rb, L - 2)
        c, d = min(bp.rc, L - 2), min(bp.rd, L - 2)
        if a + c > L and b + d > L:                     # keep the rectangles apart
            d = max(1.0, L - b)
        r1, r2 = (0.0, 0.0, a, b), (L - c, L - d, L, L)
        for (x0, y0, x1, y1) in (r1, r2):
            u = np.array([x1 - x0, y1 - y0])
            u /= np.linalg.norm(u)
            x = _axis(np.array([x0, y0]), u, L, t, clip=(x0, y0, x1, y1))
            if x:
                axes.append(x)
        in1 = lambda pts: (pts[:, 0] < a) & (pts[:, 1] < b)
        in2 = lambda pts: (pts[:, 0] > L - c) & (pts[:, 1] > L - d)
        regions = [in1, in2,
                   lambda pts: ~in1(pts) & ~in2(pts) & (pts[:, 1] > pts[:, 0]),
                   lambda pts: ~in1(pts) & ~in2(pts) & (pts[:, 1] <= pts[:, 0])]
    elif bp.shape in ('stacks', 'lframe'):
        lean = math.radians(bp.tilt)
        # Left patch: a near-vertical band leaning by `lean` (direction 90 + lean degrees),
        # squares turned by `lean` so their edges run along the band (stacks of squares).
        # Its centre line sits wv/2 rows in from the left wall plus a share (ov) of the
        # sideways drift L*tan(lean) the lean needs.
        drift = L * math.tan(lean)
        for rows, pos, vertical in ((bp.wv, bp.ov, True), (bp.wh, bp.oh, False)):
            if rows <= 0:
                continue
            ang = math.pi / 2 + lean if vertical else lean
            u = np.array([math.cos(ang), math.sin(ang)])
            c = rows / 2.0 / math.cos(lean) + pos * drift
            p = np.array([c + 0.5 * drift, L / 2]) if vertical else np.array([L / 2, c + 0.5 * drift])
            x = _axis(p, u, L, lean)
            if x:
                axes.append(x)
        half = 0.5 * max(bp.wv, bp.wh, 1) / math.cos(lean) + 0.05
    if not regions:
        regions = _side_regions(axes, L)
    return Plan(axes, rects, regions, half)


def _grid(L, xr: bool, yt: bool) -> np.ndarray:
    """Upright grid anchored at one corner of the box.

    Args:
        L (float): box side.
        xr (bool): anchor at the right wall (else the left).
        yt (bool): anchor at the top wall (else the bottom).

    Returns:
        numpy.ndarray: (floor(L)^2, 2) centres.
    """
    k = int(math.floor(L))
    xs = [(L - i - .5) if xr else (i + .5) for i in range(k)]
    ys = [(L - j - .5) if yt else (j + .5) for j in range(k)]
    return np.array([(x, y) for x in xs for y in ys], float)


def _strip_dist(pts: np.ndarray, axes) -> np.ndarray:
    """Distance of each point to the nearest strip centre line.

    Args:
        pts (numpy.ndarray): (m, 2) points.
        axes (list[Axis]): the strips.

    Returns:
        numpy.ndarray: (m,) distances (inf if there are no strips).
    """
    best = np.full(len(pts), np.inf)
    for ax in axes:
        rel = pts - ax.p
        s = np.clip(rel @ ax.u, ax.s0, ax.s1)
        d = np.linalg.norm(rel - np.outer(s, ax.u), axis=1)
        best = np.minimum(best, d)
    return best


def _upright(L, plan: Plan, fixed: np.ndarray | None = None, allowed=None) -> np.ndarray:
    """Upright squares: each region gets the corner-anchored grid that fits the most squares there.

    Args:
        L (float): box side.
        plan (Plan): the layout geometry.
        fixed (numpy.ndarray | None): squares already placed (avoided). Defaults to None.
        allowed (Callable | None): extra mask of allowed centres. Defaults to None.

    Returns:
        numpy.ndarray: (k, 3) upright squares.
    """
    anchors = [(xr, yt) for xr in (False, True) for yt in (False, True)]
    grids = {}
    for an in anchors:
        g = _grid(L, *an)
        keep = np.ones(len(g), bool)
        if plan.axes:
            keep &= _strip_dist(g, plan.axes) >= plan.half
        for (x0, y0, x1, y1, _) in plan.rects:
            keep &= ~((g[:, 0] > x0 - 0.5) & (g[:, 0] < x1 + 0.5) & (g[:, 1] > y0 - 0.5) & (g[:, 1] < y1 + 0.5))
        if allowed is not None:
            keep &= allowed(g)
        grids[an] = g[keep]
    up = np.zeros((0, 2))
    fx = fixed if fixed is not None and len(fixed) else np.zeros((0, 3))
    for reg in plan.regions:
        best = None
        for an in anchors:
            pts = grids[an][reg(grids[an])] if len(grids[an]) else grids[an]
            got, tmp = [], up
            for x, y in pts:
                if len(tmp):
                    dx, dy = np.abs(tmp[:, 0] - x), np.abs(tmp[:, 1] - y)
                    if np.any((dx < 1 - 1e-9) & (dy < 1 - 1e-9)):
                        continue
                if len(fx):
                    near = (np.abs(fx[:, 0] - x) < 1.5) & (np.abs(fx[:, 1] - y) < 1.5)
                    if near.any() and penetration(np.array([x, y, 0.0]), fx[near]).max() > 1e-9:
                        continue
                got.append((x, y))
                tmp = np.vstack([tmp, [x, y]])
            if best is None or len(got) > len(best):
                best = got
        if best:
            up = np.vstack([up, np.array(best)])
    return np.column_stack([up, np.zeros(len(up))]) if len(up) else np.zeros((0, 3))


def _candidates(plan: Plan, step: float):
    """Candidate centres and tilts for the tilted zones, swept in order along each zone.

    Args:
        plan (Plan): the layout geometry.
        step (float): sampling step.

    Returns:
        list[tuple[numpy.ndarray, numpy.ndarray, tuple]]: per zone (centres (m, 2), tilts
            (m,), clipping box).
    """
    out = []
    for ax in plan.axes:
        nv = np.array([-ax.u[1], ax.u[0]])
        ss = np.arange(ax.s0, ax.s1 + step, step)
        ws = np.arange(-plan.half - 0.6, plan.half + 0.6 + 1e-9, step)
        S, W = np.meshgrid(ss, ws, indexing='ij')
        C = ax.p + np.outer(S.ravel(), ax.u) + np.outer(W.ravel(), nv)
        T = np.full(len(C), ax.tilts[0]) if len(ax.tilts) == 1 else np.where(W.ravel() < 0, ax.tilts[0], ax.tilts[1])
        out.append((C, T, ax.clip))
    for (x0, y0, x1, y1, t) in plan.rects:
        xs, ys = np.arange(x0, x1 + 1e-9, step), np.arange(y0, y1 + 1e-9, step)
        Y, X = np.meshgrid(ys, xs, indexing='ij')                  # row by row from the wall up
        C = np.column_stack([X.ravel(), Y.ravel()])
        out.append((C, np.full(len(C), t), (x0, y0, x1, y1)))
    return out


def _tilted_fill(L, plan: Plan, fixed: np.ndarray, tol: float, step: float = 0.07) -> np.ndarray:
    """Greedily add tilted squares along the zones wherever they overlap nothing by more than tol.

    Args:
        L (float): box side.
        plan (Plan): the layout geometry.
        fixed (numpy.ndarray): squares already placed.
        tol (float): overlap allowed (the relax removes it later).
        step (float): candidate sampling step. Defaults to 0.07.

    Returns:
        numpy.ndarray: fixed plus the added squares, (m, 3).
    """
    arr = fixed.copy() if len(fixed) else np.zeros((0, 3))
    for C, T, (x0, y0, x1, y1) in _candidates(plan, step):
        e = _ext(T)
        ok = ((C[:, 0] - e >= max(0, x0) - tol) & (C[:, 0] + e <= min(L, x1) + tol)
              & (C[:, 1] - e >= max(0, y0) - tol) & (C[:, 1] + e <= min(L, y1) + tol))
        for (cx, cy), th in zip(C[ok], T[ok]):
            if len(arr):
                near = (np.abs(arr[:, 0] - cx) < 1.5) & (np.abs(arr[:, 1] - cy) < 1.5)
                if near.any() and penetration(np.array([cx, cy, th]), arr[near]).max() > tol:
                    continue
            arr = np.vstack([arr, [cx, cy, th]])
    return arr


def overlap_scores(a: np.ndarray, L: float) -> np.ndarray:
    """Per-square overlap depth (pairs and walls), see basin_core.square_violation.

    Args:
        a (numpy.ndarray): (n, 3) layout.
        L (float): box side.

    Returns:
        numpy.ndarray: (n,) depths.
    """
    from squarepak.optimizers.basin_core import square_violation
    return square_violation(a, L)


def _trim(a, L, n):
    """Cut a layout to n squares, dropping the most crowded first.

    Args:
        a (numpy.ndarray): (m, 3) layout.
        L (float): box side.
        n (int): squares wanted.

    Returns:
        tuple[numpy.ndarray | None, int]: (n squares, or None if m < n; the count m).
    """
    m = len(a)
    if m < n:
        return None, m
    if m > n:                                    # drop the most crowded squares first
        v = overlap_scores(a, L)
        a = a[np.argsort(v, kind='stable')[:n]]
    return a, m


def gap_fill(a: np.ndarray, L: float, tol: float, angles=(0.0,), res: float = 0.05) -> np.ndarray:
    """End caps (V2.19): add squares wherever free space allows.

    Rasterises the layout, finds points at least about 0.5 from every square and the walls
    (distance transform), and tries a square there at each angle in angles, keeping it if it
    overlaps nothing by more than tol.

    Args:
        a (numpy.ndarray): (m, 3) layout.
        L (float): box side.
        tol (float): overlap allowed.
        angles (tuple[float, ...]): angles to try, radians. Defaults to (0.0,).
        res (float): raster resolution. Defaults to 0.05.

    Returns:
        numpy.ndarray: the layout with the added squares.
    """
    from scipy import ndimage
    m = int(math.ceil(L / res))
    free = np.ones((m, m), bool)
    gx = (np.arange(m) + 0.5) * res
    for x, y, th in a:
        lo_i, hi_i = max(0, int((x - 0.75) / res)), min(m, int((x + 0.75) / res) + 1)
        lo_j, hi_j = max(0, int((y - 0.75) / res)), min(m, int((y + 0.75) / res) + 1)
        X, Y = np.meshgrid(gx[lo_i:hi_i] - x, gx[lo_j:hi_j] - y, indexing='ij')
        c, s = math.cos(th), math.sin(th)
        inside = (np.abs(X * c + Y * s) <= 0.5) & (np.abs(-X * s + Y * c) <= 0.5)
        free[lo_i:hi_i, lo_j:hi_j] &= ~inside
    pad = np.zeros((m + 2, m + 2), bool)
    pad[1:-1, 1:-1] = free
    dist = ndimage.distance_transform_edt(pad)[1:-1, 1:-1] * res
    cand = np.argwhere(dist >= 0.5 - tol)
    if not len(cand):
        return a
    order = np.argsort(-dist[cand[:, 0], cand[:, 1]])
    arr = a
    for ci, cj in cand[order][:400]:
        cx, cy = gx[ci], gx[cj]
        for th in angles:
            e = float(_ext(th))
            if cx - e < -tol or cx + e > L + tol or cy - e < -tol or cy + e > L + tol:
                continue
            near = (np.abs(arr[:, 0] - cx) < 1.5) & (np.abs(arr[:, 1] - cy) < 1.5)
            if near.any() and penetration(np.array([cx, cy, th]), arr[near]).max() > tol:
                continue
            arr = np.vstack([arr, [cx, cy, th]])
            break
    return arr


def construct(bp: Blueprint, L: float, n: int, tol: float = 0.05, base: np.ndarray | None = None):
    """Starting layout for n squares at side L from a blueprint.

    Args:
        bp (Blueprint): the blueprint.
        L (float): box side.
        n (int): squares wanted.
        tol (float): overlap allowed while building. Defaults to 0.05.
        base (numpy.ndarray | None): the current best packing (n, 3); required for redesign.
            Defaults to None.

    Returns:
        tuple[numpy.ndarray | None, int]: (layout of n squares, or None if fewer fit; the
            number of squares that fit).
    """
    if bp.shape == 'redesign':
        return _redesign(bp, L, n, tol, base)
    plan = _plan(bp, L)
    U = _upright(L, plan)
    a = _tilted_fill(L, plan, U, tol)
    if len(a) < n:                                   # end caps: fill whatever room is left
        a = gap_fill(a, L, tol, angles=(0.0, math.radians(bp.tilt), -math.radians(bp.tilt), math.pi / 4))
    return _trim(a, L, n)


def _local_upright(L, box, removed, arr, tol):
    """Upright squares in a cleared box, on the lattice offsets the removed upright squares used.

    Args:
        L (float): box side.
        box (tuple[float, float, float, float]): cleared region (x0, y0, x1, y1).
        removed (numpy.ndarray): squares that were removed from the region.
        arr (numpy.ndarray): squares already placed.
        tol (float): overlap allowed.

    Returns:
        numpy.ndarray: arr plus the added upright squares.
    """
    x0, y0, x1, y1 = box
    up = removed[np.abs(np.remainder(removed[:, 2] + math.pi / 4, math.pi / 2) - math.pi / 4) < 1e-3]
    if not len(up):
        return arr
    offs = {}
    for x, y, _ in up:
        k = (round(x % 1.0, 4), round(y % 1.0, 4))
        offs[k] = offs.get(k, 0) + 1
    for (fx, fy), _ in sorted(offs.items(), key=lambda kv: -kv[1])[:4]:
        xs = np.arange(math.floor(x0) - 1 + fx, x1 + 1, 1.0)
        ys = np.arange(math.floor(y0) - 1 + fy, y1 + 1, 1.0)
        for y in ys:
            for x in xs:
                if not (x0 + 0.5 - tol <= x <= x1 - 0.5 + tol and y0 + 0.5 - tol <= y <= y1 - 0.5 + tol):
                    continue
                if not (0.5 - tol <= x <= L - 0.5 + tol and 0.5 - tol <= y <= L - 0.5 + tol):
                    continue
                if len(arr):
                    near = (np.abs(arr[:, 0] - x) < 1.5) & (np.abs(arr[:, 1] - y) < 1.5)
                    if near.any() and penetration(np.array([x, y, 0.0]), arr[near]).max() > tol:
                        continue
                arr = np.vstack([arr, [x, y, 0.0]])
    return arr


def _redesign(bp: Blueprint, L: float, n: int, tol: float, base):
    """Clear a square region of the current packing and rebuild it (tilted first, or upright first).

    Args:
        bp (Blueprint): uses cx, cy, r (region), tilt and stagger (< 0.5: tilted first).
        L (float): box side.
        n (int): squares wanted.
        tol (float): overlap allowed.
        base (numpy.ndarray | None): the current best packing.

    Returns:
        tuple[numpy.ndarray | None, int]: as construct ((None, 0) without base).
    """
    if base is None:
        return None, 0
    from squarepak.optimizers.squeeze import _fit_into
    a = _fit_into(np.asarray(base, float), L)
    cx, cy, r = bp.cx * L, bp.cy * L, bp.r
    inside = (np.abs(a[:, 0] - cx) < r) & (np.abs(a[:, 1] - cy) < r)
    fixed, removed = a[~inside], a[inside]
    t = math.radians(bp.tilt)
    box = (max(0.0, cx - r - 0.5), max(0.0, cy - r - 0.5), min(L, cx + r + 0.5), min(L, cy + r + 0.5))
    zone = Plan(axes=[], rects=[(*box, t)], regions=[], half=0.0)
    if bp.stagger < 0.5:                              # tilted squares first, upright in what is left
        arr = _tilted_fill(L, zone, fixed, tol)
        arr = _local_upright(L, box, removed, arr, tol)
    else:                                             # upright block first, tilted into the gaps
        arr = _local_upright(L, box, removed, fixed, tol)
        arr = _tilted_fill(L, zone, arr, tol)
    return _trim(arr, L, n)
