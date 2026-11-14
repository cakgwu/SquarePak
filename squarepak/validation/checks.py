from dataclasses import dataclass
import math
from squarepak.models import Packing
from squarepak.geometry.core import bounds, overlap

@dataclass(frozen=True)
class ValidationResult:
    valid: bool
    side: float
    issues: tuple[str,...]

def validate(p: Packing, tolerance: float = 1e-10) -> ValidationResult:
    issues=[]
    if p.n < 1:
        return ValidationResult(False, math.inf, ("Empty packing",))
    if any(not all(math.isfinite(z) for z in (s.x,s.y,s.angle)) for s in p.squares):
        return ValidationResult(False, math.inf, ("Non-finite coordinate or angle",))
    xmin,ymin,xmax,ymax=bounds(p)
    side=max(xmax-xmin,ymax-ymin)
    if side + tolerance < math.sqrt(p.n):
        issues.append("Below area lower bound; check geometry")
    # AABB prefilter avoids most SAT calls on sparse grids.
    from squarepak.geometry.core import vertices
    boxes=[]
    for s in p.squares:
        vs=vertices(s)
        boxes.append((min(x for x,y in vs), min(y for x,y in vs),
                      max(x for x,y in vs), max(y for x,y in vs)))
    for i in range(p.n):
        a=boxes[i]
        for j in range(i+1,p.n):
            b=boxes[j]
            if a[2]<=b[0]+tolerance or b[2]<=a[0]+tolerance or a[3]<=b[1]+tolerance or b[3]<=a[1]+tolerance:
                continue
            if overlap(p.squares[i],p.squares[j],tolerance):
                issues.append(f"Overlap: square {i} and {j}")
                if len(issues)>=10:
                    return ValidationResult(False,side,tuple(issues))
    return ValidationResult(not issues,side,tuple(issues))
