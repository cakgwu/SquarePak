"""V2.4.1 feasibility-aware sparse sequential LP with optional rotation and strict geometric acceptance.

Linearizes support functions of rotated unit squares on currently selected
separating axes. Only nearby pairs are constrained; every candidate is checked
against ALL squares by the independent SAT validator before acceptance.
"""
from __future__ import annotations

import math
from collections import defaultdict
from dataclasses import dataclass

import numpy as np
from scipy.optimize import linprog
from scipy.sparse import coo_matrix

from squarepak.geometry.core import normalize
from squarepak.models import Packing, Square
from squarepak.validation.checks import validate


@dataclass(frozen=True)
class RefinementResult:
    """Outcome of refine_slp.

    Attributes:
        packing (Packing): best packing found (the normalized start if none was better).
        iterations (int): LP iterations run.
        accepted (int): steps accepted by the exact check.
        attempted (int): LP steps tried.
        status (str): final state, e.g. "accepted", "stationary" or "rejected by exact geometry".
        diagnostics (tuple[str, ...]): one line per iteration and step.
    """
    packing: Packing
    iterations: int
    accepted: int
    attempted: int
    status: str
    diagnostics: tuple[str, ...] = ()

def _support(theta: float, phi: float) -> tuple[float,float]:
    """Half-extent of a unit square along direction phi, and its derivative with respect to the square's angle.

    Args:
        theta (float): the square's angle, radians.
        phi (float): direction of the axis, radians.

    Returns:
        tuple[float, float]: (half-extent h, dh/dtheta). At multiples of 90 degrees the
            subgradient 0 is used.
    """
    t = theta - phi
    c, s = math.cos(t), math.sin(t)
    h = .5 * (abs(c) + abs(s))
    # At k*pi/2 the absolute-value derivative is not unique. Use zero
    # subgradient to avoid selecting a nonconservative linearization.
    dc = 0. if abs(c) < 1e-10 else math.copysign(1.,c)
    ds = 0. if abs(s) < 1e-10 else math.copysign(1.,s)
    dh = .5 * (-dc*s + ds*c)
    return h, dh

def _nearby(squares, reach=2.6):
    """Pairs of squares whose centers are closer than reach in both x and y (grid hashing).

    Args:
        squares (Sequence[Square]): the squares.
        reach (float): neighborhood size. Defaults to 2.6.

    Yields:
        tuple[int, int]: (i, j) with i < j.
    """
    cells=defaultdict(list)
    for i,s in enumerate(squares):
        cells[(math.floor(s.x/reach),math.floor(s.y/reach))].append(i)
    for i,s in enumerate(squares):
        cx,cy=math.floor(s.x/reach),math.floor(s.y/reach)
        for gx in range(cx-1,cx+2):
            for gy in range(cy-1,cy+2):
                for j in cells.get((gx,gy),()):
                    if j>i and abs(s.x-squares[j].x)<reach and abs(s.y-squares[j].y)<reach:
                        yield i,j

def _step(p: Packing, trust: float, angle_trust: float, clearance: float, allow_rotation: bool):
    """Solve one linearized LP step: moves, turns and the side change, within trust regions.

    Args:
        p (Packing): current packing.
        trust (float): largest move per square.
        angle_trust (float): largest turn per square, radians (0 = no turns).
        clearance (float): gap kept on contacting pairs.
        allow_rotation (bool): let angles change.

    Returns:
        tuple[numpy.ndarray | None, int, str]: (step vector dx, dy, dtheta per square, then
            dL and slack; or None), number of pairs constrained, and a status ("ok",
            "stationary ...", "LP infeasible", "elastic slack=..." or "overlapping input pair").
    """
    sq=p.squares; n=len(sq)
    side=validate(p,tolerance=0.).side
    # variables: delta-x, delta-y, delta-theta, delta-L, elastic slack
    # The original V2.4 enforced positive clearance on every touching pair
    # while forbidding any initial expansion. Dense contact networks then
    # became infeasible even at an otherwise valid starting configuration.
    nv=3*n+2; li=3*n; si=3*n+1
    rr=[]; cc=[]; vv=[]; rhs=[]
    def add(items,b):
        # Shared nonnegative elastic slack guarantees an LP feasible start.
        """Append one sparse LP row with the shared elastic slack: sum(coefficient x variable) - slack <= b.

        Args:
            items (Iterable[tuple[int, float]]): (variable index, coefficient) pairs.
            b (float): right-hand side.

        Returns:
            None.
        """
        items=list(items)+[(si,-1.)]
        k=len(rhs)
        for col,val in items:
            if abs(val)>1e-14:
                rr.append(k);cc.append(col);vv.append(val)
        rhs.append(b)
    for i,s in enumerate(sq):
        for phi,center,col in ((0.,s.x,3*i),(math.pi/2,s.y,3*i+1)):
            h,dh=_support(s.angle,phi)
            add([(col,-1),(3*i+2,-dh)],center-h)
            add([(col,1),(3*i+2,dh),(li,-1)],side-center-h)
    near=0
    for i,j in _nearby(sq):
        a,b=sq[i],sq[j]
        choices=[]
        for angle in (a.angle,a.angle+math.pi/2,b.angle,b.angle+math.pi/2):
            for phi in (angle,angle+math.pi):
                ux,uy=math.cos(phi),math.sin(phi)
                hi,dhi=_support(a.angle,phi)
                hj,dhj=_support(b.angle,phi)
                gap=(b.x-a.x)*ux+(b.y-a.y)*uy-hi-hj
                choices.append((gap,ux,uy,dhi,dhj))
        gap,ux,uy,dhi,dhj=max(choices,key=lambda v:v[0])
        # If an initial pair is touching, numerical error can yield a tiny negative gap.
        if gap < -1e-7: return None,near,'overlapping input pair'
        add([(3*i,ux),(3*i+1,uy),(3*j,-ux),(3*j+1,-uy),
             (3*i+2,dhi),(3*j+2,dhj)],gap)
        near+=1
    obj=np.zeros(nv);obj[li]=1.;obj[si]=1000. # strongly penalize infeasibility
    bounds=[]
    for _ in range(n):
        bounds.extend([(-trust,trust),(-trust,trust),
                       (-angle_trust,angle_trust) if allow_rotation else (0.,0.)])
    bounds.append((-trust,trust*.1)) # allow temporary expansion, never save it
    bounds.append((0.,None))
    mat=coo_matrix((vv,(rr,cc)),shape=(len(rhs),nv)).tocsr()
    result=linprog(obj,A_ub=mat,b_ub=np.asarray(rhs),bounds=bounds,method='highs',
                   options={'time_limit':30.0})
    if not result.success: return None,near,"LP " + ("infeasible" if result.status == 2 else "solver status " + str(result.status))
    delta=result.x
    if delta[si]>1e-7: return None,near,f'elastic slack={delta[si]:.3g}, pairs={near}'
    if delta[li]>=-1e-9: return None,near,f'stationary (LP dL={delta[li]:.3g}, pairs={near})'
    return delta,near,'ok'

def refine_slp(start: Packing, *, iterations: int=8, trust: float=.04,
               angle_trust: float=.01, clearance: float=1e-8,
               allow_rotation: bool=True) -> RefinementResult:
    """Sequential LP refinement with optional rotation and strict acceptance of every step.

    Each LP step is tried at full length and shorter (backtracking); a step is accepted only
    if the exact geometry is valid and the side shrinks. The trust region halves on failure.

    Args:
        start (Packing): a strictly valid packing, 1 <= n <= 1000.
        iterations (int): LP steps, >= 1. Defaults to 8.
        trust (float): initial move trust region, > 0. Defaults to 0.04.
        angle_trust (float): turn trust region, radians, >= 0. Defaults to 0.01.
        clearance (float): gap kept on contacts, >= 0. Defaults to 1e-8.
        allow_rotation (bool): let angles change. Defaults to True.

    Returns:
        RefinementResult: best packing, counters, status and diagnostics.

    Raises:
        ValueError: for n out of range, invalid settings, or an invalid start.
    """
    if not 1<=start.n<=1000: raise ValueError('n must be 1..1000')
    if iterations<1 or trust<=0 or angle_trust<0 or clearance<0:
        raise ValueError('invalid SLP settings')
    if not validate(start,tolerance=0.).valid:
        raise ValueError('initial packing is not strictly valid')
    best=normalize(start); accepted=attempted=0; status='stationary'
    radius=trust
    diagnostics=[]
    for k in range(iterations):
        delta,near,status=_step(best,radius,angle_trust,clearance,allow_rotation)
        diagnostics.append(f'iteration={k+1} radius={radius:.5g} pairs={near} result={status}')
        # Rotation can cause incompatible local support derivatives at tight contacts.
        # Try a translation-only subproblem before abandoning this radius.
        if delta is None and allow_rotation and status not in ('stationary', 'overlapping input pair'):
            fallback,_,fallback_status=_step(best,radius,0.,clearance,False)
            if fallback is not None:
                delta,status=fallback,'translation fallback'
            else:
                diagnostics.append(f'translation fallback: {fallback_status}')
                if fallback_status.startswith('stationary'):
                    status='stationary (translation fallback)'
        if delta is None:
            if not status.startswith('stationary') and radius>1e-4:
                radius*=.5;continue
            break
        attempted+=1
        diagnostics.append(f'LP step dL={delta[3*best.n]:.8g}, max_translation={max(max(abs(delta[3*i]),abs(delta[3*i+1])) for i in range(best.n)):.6g}, max_rotation={max(abs(delta[3*i+2]) for i in range(best.n)):.6g}')
        old=validate(best,tolerance=0.).side
        # Backtracking is important because rotated support functions are nonlinear.
        improved=False
        for alpha in (1.,.5,.25,.125,.0625,.03125):
            candidate=Packing.from_squares((Square(
                s.x+alpha*delta[3*i],s.y+alpha*delta[3*i+1],
                (s.angle+alpha*delta[3*i+2])%(math.pi/2))
                for i,s in enumerate(best.squares)),source='v2.4-slp')
            check=validate(candidate,tolerance=0.)
            if not check.valid:
                diagnostics.append(f'alpha={alpha:.5g}: invalid: {check.issues[0]}')
            elif check.side>=old-1e-8:
                diagnostics.append(f'alpha={alpha:.5g}: no exact improvement, side={check.side:.10g}')
            if check.valid and check.side<old-1e-8:
                best=normalize(candidate);accepted+=1;improved=True;status='accepted';break
        if not improved:
            radius*=.5;status='rejected by exact geometry'
            if radius<1e-4:break
    return RefinementResult(best,k+1,accepted,attempted,status,tuple(diagnostics))
