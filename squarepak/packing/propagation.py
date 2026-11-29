"""Independent construction propagation: removal, symmetry and integer-frame extension.

No competitor packing bank is imported. Existing SquarePak portfolio configurations
are the only seeds. Each proposed layout is validated before portfolio updates.
"""
from __future__ import annotations
import math
from dataclasses import dataclass
from squarepak.models import Packing, Square
from squarepak.geometry.core import bounds, enclosing_side, normalize
from squarepak.validation.checks import validate

@dataclass(frozen=True)
class Proposal:
    """A candidate packing produced from a parent packing.

    Attributes:
        packing (Packing): the candidate.
        parent_n (int): size of the packing it was derived from.
        method (str): "removal" or "extension".
    """
    packing: Packing
    parent_n: int
    method: str


def symmetry(p: Packing, kind: str) -> Packing:
    """Apply a rigid reflection or quarter turn about the origin, then normalize.

    Args:
        p (Packing): the packing.
        kind (str): "identity", "reflect-x", "reflect-y" or "rotate-90".

    Returns:
        Packing: the transformed packing (angles folded into [-45, 45) degrees).

    Raises:
        ValueError: for an unknown kind.
    """
    if kind not in ('identity','reflect-x','reflect-y','rotate-90'):
        raise ValueError(kind)
    squares=[]
    for s in p.squares:
        if kind == 'identity': x,y,a=s.x,s.y,s.angle
        elif kind == 'reflect-x': x,y,a=-s.x,s.y,-s.angle
        elif kind == 'reflect-y': x,y,a=s.x,-s.y,-s.angle
        else: x,y,a=-s.y,s.x,s.angle+math.pi/2
        squares.append(Square(x,y,((a+math.pi/4)%(math.pi/2))-math.pi/4))
    return normalize(Packing.from_squares(squares,f'{p.source}|{kind}'))


def _extreme_indices(p: Packing, limit: int) -> list[int]:
    """Squares closest to the bounding box edges (removing these can shrink the box).

    Args:
        p (Packing): the packing.
        limit (int): how many to return (at least 1).

    Returns:
        list[int]: square indices, nearest the edge first (empty if p has <= 1 square).
    """
    from squarepak.geometry.core import vertices
    if p.n <= 1: return []
    vv=[vertices(s) for s in p.squares]
    xmin,ymin,xmax,ymax=bounds(p)
    ranked=[]
    for i, v in enumerate(vv):
        edge=min(min(abs(x-xmin),abs(x-xmax),abs(y-ymin),abs(y-ymax)) for x,y in v)
        ranked.append((edge,i))
    return [i for _,i in sorted(ranked)[:max(1,limit)]]


def removal(p: Packing, target_n: int, beam: int = 4, choices: int = 16) -> Packing:
    """Beam search for the best subset of target_n squares; no square is moved.

    Args:
        p (Packing): the parent packing.
        target_n (int): squares to keep, 1 ... p.n.
        beam (int): candidates kept per step, >= 1. Defaults to 4.
        choices (int): edge squares tried per candidate, >= 1. Defaults to 16.

    Returns:
        Packing: the smallest-side subset found.

    Raises:
        ValueError: for invalid target_n, beam or choices.
        RuntimeError: if no candidate remains (should not happen).
    """
    if not 1 <= target_n <= p.n: raise ValueError('target_n must be 1..parent_n')
    if beam < 1 or choices < 1: raise ValueError('beam and choices must be positive')
    frontier=[p]
    for count in range(p.n,target_n,-1):
        next_level={}
        for q in frontier:
            for i in _extreme_indices(q,choices):
                r=Packing.from_squares(q.squares[:i]+q.squares[i+1:],f'propagate-remove-from-{p.n}')
                r=normalize(r)
                # Rounding of coordinates is deliberately avoided.
                key=tuple((round(s.x,9),round(s.y,9),round(s.angle,9)) for s in r.squares)
                if key not in next_level: next_level[key]=r
        frontier=sorted(next_level.values(),key=enclosing_side)[:beam]
        if not frontier: raise RuntimeError('No removal candidates')
    return min(frontier,key=enclosing_side)


def extend(p: Packing, target_n: int, anchor: str = 'bottom-left') -> Packing:
    """Place a packing in an integer frame and add squares along the top and right.

    Frame side k = ceil(side - epsilon); added squares lie outside [0, k]^2, so they never
    overlap the original. At most 2k + 1 squares can be added.

    Args:
        p (Packing): the parent packing.
        target_n (int): size of the result, >= p.n.
        anchor (str): corner the parent sits in: "bottom-left", "top-right", "top-left" or
            "bottom-right". Defaults to "bottom-left".

    Returns:
        Packing: the validated extension.

    Raises:
        ValueError: for an unknown anchor, target_n < p.n, or more squares than fit.
        RuntimeError: if the result fails validation.
    """
    if anchor not in ('bottom-left','top-right','top-left','bottom-right'):
        raise ValueError(anchor)
    if target_n < p.n: raise ValueError('target_n must be >= parent_n')
    q=symmetry(p, {'bottom-left':'identity','top-right':'rotate-90',
                   'top-left':'reflect-y','bottom-right':'reflect-x'}[anchor])
    k=math.ceil(enclosing_side(q)-1e-9)
    capacity=2*k+1
    extra=target_n-q.n
    if extra>capacity: raise ValueError(f'extension supports at most {capacity} extra squares')
    additions=[]
    # Full right column, then top row. At a partial count this keeps the
    # occupied envelope compact, but may be improved by removal/refinement.
    for j in range(k): additions.append(Square(k+.5,j+.5,0.))
    for i in range(k+1): additions.append(Square(i+.5,k+.5,0.))
    result=Packing.from_squares(q.squares+tuple(additions[:extra]),
                                f'propagate-extension-from-{p.n}-{anchor}')
    result=normalize(result)
    check=validate(result,tolerance=0.)
    if not check.valid: raise RuntimeError(f'Invalid extension: {check.issues}')
    return result


def proposals(seeds: dict[int,Packing], start_n: int, end_n: int,
              remove_depth: int = 3, extend_depth: int = 0,
              beam: int = 4, choices: int = 16):
    """Generate removal (and optionally extension) candidates from every seed packing.

    Args:
        seeds (dict[int, Packing]): parent packings by n.
        start_n (int): smallest target n.
        end_n (int): largest target n, <= 1000.
        remove_depth (int): try parent_n - 1 ... parent_n - remove_depth, >= 0. Defaults to 3.
        extend_depth (int): try parent_n + 1 ... parent_n + extend_depth, >= 0. Defaults to 0.
        beam (int): beam width for removal. Defaults to 4.
        choices (int): edge squares tried per removal step. Defaults to 16.

    Yields:
        Proposal: each candidate (not compared with the portfolio).

    Raises:
        ValueError: for an invalid range or negative depths.
    """
    if not 1<=start_n<=end_n<=1000: raise ValueError('Invalid target range')
    if remove_depth<0 or extend_depth<0: raise ValueError('Depths must be nonnegative')
    for parent_n, parent in sorted(seeds.items()):
        if not validate(parent).valid: continue
        for target in range(max(start_n,parent_n-remove_depth),min(end_n,parent_n-1)+1):
            yield Proposal(removal(parent,target,beam,choices),parent_n,'removal')
        if extend_depth:
            cap=2*math.ceil(enclosing_side(parent)-1e-9)+1
            for target in range(max(start_n,parent_n+1),min(end_n,parent_n+extend_depth,parent_n+cap)+1):
                for anchor in ('bottom-left','top-right','top-left','bottom-right'):
                    yield Proposal(extend(parent,target,anchor),parent_n,'extension')
