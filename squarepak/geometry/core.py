"""Independent, double-precision geometry for unit squares."""
import math
from squarepak.models import Square, Packing

HALF = 0.5

def vertices(s: Square) -> tuple[tuple[float, float], ...]:
    c, sn = math.cos(s.angle), math.sin(s.angle)
    return tuple((s.x + dx*c - dy*sn, s.y + dx*sn + dy*c)
                 for dx,dy in ((-HALF,-HALF),(HALF,-HALF),(HALF,HALF),(-HALF,HALF)))

def bounds(p: Packing) -> tuple[float,float,float,float]:
    if not p.squares:
        raise ValueError("Packing must contain at least one square")
    vs = [v for s in p.squares for v in vertices(s)]
    return min(v[0] for v in vs), min(v[1] for v in vs), max(v[0] for v in vs), max(v[1] for v in vs)

def enclosing_side(p: Packing) -> float:
    a,b,c,d = bounds(p)
    return max(c-a, d-b)

def overlap(a: Square, b: Square, tolerance: float = 1e-10) -> bool:
    """SAT: touching edges are allowed. tolerance is a conservative gap allowance."""
    va,vb = vertices(a),vertices(b)
    for poly in (va,vb):
        for i in range(2):
            x1,y1=poly[i]; x2,y2=poly[(i+1)%4]
            axis=(-(y2-y1), x2-x1)
            pa=[x*axis[0]+y*axis[1] for x,y in va]
            pb=[x*axis[0]+y*axis[1] for x,y in vb]
            if max(pa) <= min(pb)+tolerance or max(pb) <= min(pa)+tolerance:
                return False
    return True

def normalize(p: Packing) -> Packing:
    """Shift packing to nonnegative coordinates; no scaling or geometric changes."""
    xmin,ymin,_,_=bounds(p)
    return Packing.from_squares((Square(s.x-xmin,s.y-ymin,s.angle) for s in p.squares),p.source)
