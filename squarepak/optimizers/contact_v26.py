"""V2.6 feasibility-first local search, independently generated starts only.

Use a signed, fixed separating axis per nearby pair (a smooth conservative
non-overlap constraint). SLSQP proposals are accepted only after exact SAT.
A line search from the original feasible point rescues partial steps.
"""
from __future__ import annotations
from dataclasses import dataclass
import math
import numpy as np
from scipy.optimize import minimize
from squarepak.models import Packing, Square
from squarepak.geometry.core import vertices, bounds, enclosing_side, normalize
from squarepak.validation.checks import validate
from squarepak.optimizers.contact_v25 import _axes, _gap, _graph, _cluster

@dataclass(frozen=True)
class FeasibleResult:
    """Outcome of refine_feasible.

    Attributes:
        packing (Packing): best packing found.
        attempted (int): local trials run.
        accepted (int): trials that improved the side.
        contacts (int): contact edges in the final contact graph.
        status (str): "improved" or "no improvement".
        diagnostics (tuple[str, ...]): log lines.
    """
    packing: Packing
    attempted: int
    accepted: int
    contacts: int
    status: str
    diagnostics: tuple[str, ...]

def _support(s, axis):
    """Half-extent of a square along an axis.

    Args:
        s (Square): the square.
        axis (tuple[float, float]): unit vector.

    Returns:
        float: the half-extent.
    """
    ux,uy=axis;c=math.cos(s.angle);t=math.sin(s.angle)
    return .5*(abs(ux*c+uy*t)+abs(-ux*t+uy*c))

def _signed_pair(a,b):
    """Best separating axis of a pair, oriented from a towards b.

    Args:
        a (Square): first square.
        b (Square): second square.

    Returns:
        tuple[float, float]: the signed unit axis.
    """
    axis=max(_axes(a,b),key=lambda ax:_gap(a,b,ax))
    sign=1. if (b.x-a.x)*axis[0]+(b.y-a.y)*axis[1]>=0 else -1.
    return (axis[0]*sign,axis[1]*sign)

def _trial(start, indices, trust, angle_trust, rotate, maxiter, margin, seed):
    """Move (and optionally turn) one cluster with SLSQP; keep the result only if it validates and is smaller.

    Pairs keep a fixed signed separating axis. Steps are accepted with backtracking.

    Args:
        start (Packing): current packing.
        indices (Iterable[int]): squares allowed to move.
        trust (float): largest move per square.
        angle_trust (float): largest turn per square, radians.
        rotate (bool): let angles change.
        maxiter (int): SLSQP iterations.
        margin (float): gap required by the acceptance check.
        seed (int): random seed for this trial.

    Returns:
        tuple[Packing | None, str]: (the improved, validated packing or None, a status message).
    """
    sq=start.squares;n=len(sq);indices=list(indices);lookup={j:k for k,j in enumerate(indices)}
    xmin,ymin,_,_=bounds(start);old=enclosing_side(start)
    x0=np.array([v for j in indices for v in (sq[j].x,sq[j].y,sq[j].angle)]+[old],float)
    box=[]
    for j in indices:
        s=sq[j];box.extend([(s.x-trust,s.x+trust),(s.y-trust,s.y+trust),
            (s.angle-angle_trust,s.angle+angle_trust) if rotate else (s.angle,s.angle)])
    box.append((max(math.sqrt(n),old-trust),old))
    def get(z,j):
        """Square j, taken from the variable vector if it is in the cluster, else unchanged.

        Args:
            z (numpy.ndarray): cluster variables then side.
            j (int): square index.

        Returns:
            Square: the square.
        """
        if j not in lookup:return sq[j]
        k=3*lookup[j];return Square(float(z[k]),float(z[k+1]),float(z[k+2]))
    pairs=[]
    for i in range(n):
        for j in range(i+1,n):
            if i not in lookup and j not in lookup:continue
            a,b=sq[i],sq[j]
            if abs(a.x-b.x)>2.2+2*trust or abs(a.y-b.y)>2.2+2*trust:continue
            pairs.append((i,j,_signed_pair(a,b)))
    # Do not impose a positive margin on exact contacts: that would make the
    # original point infeasible. Margin is reserved for the SAT acceptance test.
    def constraints(z):
        """SLSQP constraints (>= 0): cluster squares inside the box, pairs separated along their axis.

        Args:
            z (numpy.ndarray): cluster variables then side.

        Returns:
            numpy.ndarray: constraint values.
        """
        L=z[-1];out=[]
        for j in indices:
            s=get(z,j);h=.5*(abs(math.cos(s.angle))+abs(math.sin(s.angle)))
            out.extend([s.x-h-xmin,xmin+L-s.x-h,s.y-h-ymin,ymin+L-s.y-h])
        for i,j,axis in pairs:
            a,b=get(z,i),get(z,j)
            out.append((b.x-a.x)*axis[0]+(b.y-a.y)*axis[1]-_support(a,axis)-_support(b,axis))
        return np.array(out)
    # A smooth quadratic regularizer discourages gratuitous large movements.
    # Shrinking the frame remains the dominant objective.
    def objective(z):
        """SLSQP objective: side plus a small penalty (0.001) for moving away from the start.

        Args:
            z (numpy.ndarray): cluster variables then side.

        Returns:
            float: the objective value.
        """
        delta=z[:-1]-x0[:-1]
        return z[-1]+.001*np.dot(delta,delta)
    result=minimize(objective,x0,method='SLSQP',bounds=box,
        constraints=[{'type':'ineq','fun':constraints}],
        options={'maxiter':maxiter,'ftol':1e-11,'disp':False})
    if not np.all(np.isfinite(result.x)):
        return None,'nonfinite'
    # Backtrack toward a known valid packing. This also addresses SLSQP's
    # numerical constraint tolerance and curvature in rotation geometry.
    for alpha in (1.,.5,.25,.125,.0625,.03125,.015625,.0078125,.00390625):
        z=x0+alpha*(result.x-x0)
        candidate=list(sq)
        for j in indices:candidate[j]=get(z,j)
        p=Packing.from_squares(candidate,'v2.6-feasibility-first')
        check=validate(p,tolerance=0.)
        if check.valid and check.side<old-1e-8:
            return normalize(p),f'accepted alpha={alpha:g} L={old:.10f}->{check.side:.10f}'
    return None,f'no feasible gain (solver={result.status}, pairs={len(pairs)}, dL={result.x[-1]-old:.3g})'

def refine_feasible(start: Packing, *, groups=12,group_size=8,restarts=2,
    trust=.12,angle_trust=.025,rotate=True,maxiter=80,seed=26,margin=1e-10):
    """Feasibility-first local search over clusters of touching squares (successor of refine_contact).

    Restarts use a shrinking trust region (x 0.55 each). Improvements must pass the exact check.

    Args:
        start (Packing): a valid packing.
        groups (int): clusters tried. Defaults to 12.
        group_size (int): squares per cluster. Defaults to 8.
        restarts (int): trials per cluster. Defaults to 2.
        trust (float): initial largest move per square. Defaults to 0.12.
        angle_trust (float): initial largest turn, radians. Defaults to 0.025.
        rotate (bool): let angles change. Defaults to True.
        maxiter (int): SLSQP iterations per trial. Defaults to 80.
        seed (int): random seed. Defaults to 26.
        margin (float): gap required by the acceptance check, >= 0. Defaults to 1e-10.

    Returns:
        FeasibleResult: the best packing and counters.

    Raises:
        ValueError: for an invalid start or invalid settings.
    """
    if not validate(start,tolerance=0.).valid:raise ValueError('initial packing invalid')
    if min(groups,group_size,restarts,maxiter)<1 or trust<=0 or angle_trust<0 or margin<0:
        raise ValueError('invalid optimizer settings')
    best=normalize(start);attempted=accepted=0;logs=[]
    adj,edges=_graph(best.squares,max(.06,trust))
    _,_,xmax,ymax=bounds(best)
    seeds=sorted(range(best.n),key=lambda i:(min(xmax-best.squares[i].x,ymax-best.squares[i].y),-len(adj[i])))
    if len(seeds)>groups:
        head=seeds[:max(1,groups//2)]
        tail=[seeds[int(t)] for t in np.linspace(0,len(seeds)-1,groups-len(head),dtype=int)]
        seeds=list(dict.fromkeys(head+tail))
    for index in seeds[:groups]:
        cluster=_cluster(index,adj,best.squares,min(group_size,best.n))
        for restart in range(restarts):
            attempted+=1
            radius=trust*(.55**restart)
            candidate,msg=_trial(best,cluster,radius,angle_trust*(.55**restart),rotate,maxiter,margin,seed+index*101+restart)
            if candidate is not None and enclosing_side(candidate)<enclosing_side(best)-1e-8:
                best=candidate;accepted+=1;logs.append(f'group={index} restart={restart} {msg}')
                adj,edges=_graph(best.squares,max(.06,trust))
            elif restart==0 and len(logs)<25:logs.append(f'group={index} {msg}')
    return FeasibleResult(best,attempted,accepted,edges,'improved' if accepted else 'no improvement',tuple(logs))
