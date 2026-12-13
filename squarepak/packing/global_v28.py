"""V2.8 independent global candidate constructions; no external coordinates."""
import math
from dataclasses import dataclass

from squarepak.geometry.core import enclosing_side
from squarepak.models import Packing, Square
from squarepak.validation.checks import validate


@dataclass
class SearchStats:
    """Counters and best result of search_global.

    Attributes:
        attempted (int): arrangements generated.
        valid (int): arrangements that passed validation.
        invalid (int): arrangements that failed validation.
        best_side (float): smallest valid side found (inf if none).
        best_family (str): label of the arrangement family that gave best_side.
        packing (Packing | None): the best packing, or None.
    """
    attempted: int = 0
    valid: int = 0
    invalid: int = 0
    best_side: float = math.inf
    best_family: str = ''
    packing: Packing | None = None


def _candidate(rows, offsets, angle=0.0, clearance=1e-9, source='shelves'):
    """Build a shelf arrangement: rows of upright (or uniformly turned) squares.

    Args:
        rows (list[int]): squares per row, bottom to top.
        offsets (list[float]): horizontal start of each row.
        angle (float): angle of every square, radians. Defaults to 0.0.
        clearance (float): relative spacing between neighbors. Defaults to 1e-9.
        source (str): provenance label. Defaults to "shelves".

    Returns:
        Packing: the arrangement (not validated).
    """
    squares=[]
    for y,(count, offset) in enumerate(zip(rows,offsets)):
        for x in range(count):
            squares.append(Square(offset+x*(1+clearance)+.5,y*(1+clearance)+.5,angle))
    return Packing.from_squares(squares,source=source)


def _row_profiles(n, width, variants):
    """Generate row partitions of n squares at a given width, with different row offsets.

    Args:
        n (int): number of squares.
        width (int): squares in a full row.
        variants (int): how many offset patterns to try per partition.

    Yields:
        tuple[list[int], list[float], str]: (rows, offsets, family label).
    """
    height=(n+width-1)//width
    if height < 1: return
    # Full rows and one short row, at bottom, top or middle.
    base=[width]*height
    base[-1]=n-width*(height-1)
    for pos in sorted(set((0,height//2,height-1))):
        rows=[width]*height
        rows[pos]=base[-1]
        for mode in range(variants):
            if mode==0: offsets=[0.]*height
            elif mode==1: offsets=[(width-r)/2 for r in rows]
            elif mode==2: offsets=[float(width-r) for r in rows]
            elif mode==3: offsets=[(width-r)*(i%2) for i,r in enumerate(rows)]
            else: offsets=[(width-r)*((i+mode)%3)/2 for i,r in enumerate(rows)]
            yield rows,offsets,f'shelf-w{width}-pos{pos}-v{mode}'
    # Tapered row distributions: reallocate from full rows to the short row.
    if height>1 and base[-1]<width:
        for t in range(1,min(width-base[-1],height-1)+1):
            rows=base[:]
            for k in range(t): rows[k]-=1
            rows[-1]+=t
            for mode in range(min(variants,4)):
                offsets=[0. if mode==0 else (width-r)*(0.5 if mode==1 else (1 if mode==2 else i%2)) for i,r in enumerate(rows)]
                yield rows,offsets,f'taper-w{width}-t{t}-v{mode}'


def search_global(n, incumbent_side=math.inf, width_span=8, variants=4, clearance=1e-9):
    """Generate and strictly validate complete shelf arrangements for n around width sqrt(n).

    A conservative constructor: it does not reuse stored coordinates and may find nothing.

    Args:
        n (int): puzzle size, 1 ... 1000.
        incumbent_side (float): skip arrangements not smaller than this. Defaults to inf.
        width_span (int): row widths tried on each side of sqrt(n), >= 0. Defaults to 8.
        variants (int): offset patterns per partition, >= 1. Defaults to 4.
        clearance (float): relative spacing, in (0, 1e-4]. Defaults to 1e-9.

    Returns:
        SearchStats: counters and the best valid packing found.

    Raises:
        ValueError: for n out of range or invalid search parameters.
    """
    if not 1<=n<=1000: raise ValueError('n must be 1..1000')
    if width_span<0 or variants<1 or not 0<clearance<=1e-4: raise ValueError('Invalid search parameters')
    stats=SearchStats()
    center=math.sqrt(n)
    lo=max(1,int(center)-width_span)
    hi=min(n,int(center)+width_span+1)
    for width in range(lo,hi+1):
        for rows,offsets,family in _row_profiles(n,width,variants):
            p=_candidate(rows,offsets,clearance=clearance,source='v28-'+family)
            stats.attempted+=1
            # Side-based pruning before expensive SAT, but keep diagnostics honest.
            side=enclosing_side(p)
            if side>=min(stats.best_side,incumbent_side)-1e-10:
                continue
            result=validate(p,tolerance=0.)
            if result.valid:
                stats.valid+=1
                if result.side<stats.best_side:
                    stats.best_side=result.side;stats.best_family=family;stats.packing=p
            else: stats.invalid+=1
    return stats
