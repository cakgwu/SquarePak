"""V2.5 contact-aware, multistart local nonlinear search.

No imported coordinates. Existing independently generated portfolio positions are
used as starts. Every accepted candidate passes the independent exact SAT audit.
"""
from __future__ import annotations

import math
from dataclasses import dataclass

import numpy as np
from scipy.optimize import minimize

from squarepak.geometry.core import enclosing_side, normalize, vertices
from squarepak.models import Packing, Square
from squarepak.validation.checks import validate


@dataclass(frozen=True)
class ContactResult:
    """Outcome of refine_contact.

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
    diagnostics: tuple[str,...]

def _axes(a,b):
    """Distinct edge directions of two squares (up to 4 unit vectors).

    Args:
        a (Square): first square.
        b (Square): second square.

    Returns:
        list[tuple[float, float]]: unit axis vectors.
    """
    out=[]
    for theta in (a.angle, a.angle+math.pi/2,b.angle,b.angle+math.pi/2):
        ux,uy=math.cos(theta),math.sin(theta)
        if not any(abs(abs(ux*x+uy*y)-1)<1e-9 for x,y in out):out.append((ux,uy))
    return out

def _gap(a,b,axis):
    """Separation of two squares along one axis (negative = overlap along that axis).

    Args:
        a (Square): first square.
        b (Square): second square.
        axis (tuple[float, float]): unit vector.

    Returns:
        float: |projected center distance| minus both half-extents.
    """
    ux,uy=axis
    def half(s):
        """Half-extent of a square along the axis.

        Args:
            s (Square): the square.

        Returns:
            float: the half-extent.
        """
        t=s.angle
        return .5*(abs(ux*math.cos(t)+uy*math.sin(t))+abs(-ux*math.sin(t)+uy*math.cos(t)))
    return abs((b.x-a.x)*ux+(b.y-a.y)*uy)-half(a)-half(b)

def _graph(squares, threshold):
    """Contact graph: squares within threshold of each other (best-axis separation).

    Args:
        squares (Sequence[Square]): the squares.
        threshold (float): largest separation counted as a contact.

    Returns:
        tuple[list[set[int]], int]: (adjacency sets, number of edges).
    """
    adj=[set() for _ in squares]; edges=0
    for i,a in enumerate(squares):
        for j in range(i+1,len(squares)):
            b=squares[j]
            if abs(a.x-b.x)>2.2 or abs(a.y-b.y)>2.2:continue
            g=max(_gap(a,b,axis) for axis in _axes(a,b))
            if g<=threshold:
                adj[i].add(j);adj[j].add(i);edges+=1
    return adj,edges

def _cluster(seed,adj,coords,limit):
    """Breadth-first cluster of up to limit squares around a seed square (nearest first).

    Falls back to nearest neighbors when the contact graph is too sparse.

    Args:
        seed (int): starting square.
        adj (list[set[int]]): contact graph.
        coords (Sequence[Square]): the squares (for distances).
        limit (int): cluster size.

    Returns:
        list[int]: square indices, seed first.
    """
    chosen=[seed];seen={seed};front=[seed]
    while front and len(chosen)<limit:
        u=front.pop(0)
        for v in sorted(adj[u],key=lambda j:(coords[j].x-coords[seed].x)**2+(coords[j].y-coords[seed].y)**2):
            if v not in seen:
                seen.add(v);chosen.append(v);front.append(v)
                if len(chosen)>=limit:break
    # A loose synthetic layout can have no contact edges; add nearest neighbors.
    if len(chosen)<min(limit,len(coords)):
        for v in sorted(range(len(coords)),key=lambda j:(coords[j].x-coords[seed].x)**2+(coords[j].y-coords[seed].y)**2):
            if v not in seen:chosen.append(v);seen.add(v)
            if len(chosen)>=limit:break
    return chosen

def _trial(start,indices,trust,angle_trust,rotate,rng,maxiter):
    """Move (and optionally turn) one cluster with SLSQP to shrink the box; other squares stay fixed.

    Args:
        start (Packing): current packing.
        indices (Iterable[int]): squares allowed to move.
        trust (float): largest move per square.
        angle_trust (float): largest turn per square, radians.
        rotate (bool): let angles change.
        rng (numpy.random.Generator | None): if given (restarts), the start point is jittered
            by up to 0.12 x trust; None starts from the current positions.
        maxiter (int): SLSQP iterations.

    Returns:
        tuple[Packing | None, str]: (the improved, validated packing or None, a status message).
    """
    sq=start.squares;n=len(sq);indices=list(indices);m=len(indices)
    old=enclosing_side(start)
    xmin=min(v[0] for s in sq for v in vertices(s));ymin=min(v[1] for s in sq for v in vertices(s))
    # Hold the enclosing frame fixed at the existing lower-left corner.
    # Fixed squares retain exact positions; the upper boundary can contract.
    idxmap={j:k for k,j in enumerate(indices)}
    relevant=[]
    for i in range(n):
        for j in range(i+1,n):
            if i not in idxmap and j not in idxmap:continue
            a,b=sq[i],sq[j]
            if abs(a.x-b.x)>2.2+2*trust or abs(a.y-b.y)>2.2+2*trust:continue
            axes=_axes(a,b)
            axis=max(axes,key=lambda ax:_gap(a,b,ax))
            relevant.append((i,j,axis))
    x0=np.array([v for j in indices for v in (sq[j].x,sq[j].y,sq[j].angle)]+[old],dtype=float)
    bounds=[]
    for j in indices:
        s=sq[j]
        bounds.extend(((s.x-trust,s.x+trust),(s.y-trust,s.y+trust),
                       (s.angle-angle_trust,s.angle+angle_trust) if rotate else (s.angle,s.angle)))
    bounds.append((max(math.sqrt(n)-1e-8,old-trust),old))
    def get(z,j):
        """Square j, taken from the variable vector if it is in the cluster, else unchanged.

        Args:
            z (numpy.ndarray): cluster variables then side.
            j (int): square index.

        Returns:
            Square: the square.
        """
        if j not in idxmap:return sq[j]
        k=3*idxmap[j]
        return Square(float(z[k]),float(z[k+1]),float(z[k+2]))
    def constraints(z):
        """SLSQP constraints (>= 0): cluster squares inside the box, and relevant pairs separated.

        Args:
            z (numpy.ndarray): cluster variables then side.

        Returns:
            numpy.ndarray: constraint values.
        """
        side=z[-1];out=[]
        for j in indices:
            s=get(z,j);c=math.cos(s.angle);t=math.sin(s.angle);h=.5*(abs(c)+abs(t))
            out.extend((s.x-h-xmin,xmin+side-s.x-h,s.y-h-ymin,ymin+side-s.y-h))
        for i,j,axis in relevant:
            out.append(_gap(get(z,i),get(z,j),axis)-1e-10)
        return np.asarray(out)
    # Randomized perturbation of the start (only when initially feasible).
    if rng is not None:
        trial=x0.copy()
        for k in range(m):
            trial[3*k]+=rng.uniform(-trust*.12,trust*.12)
            trial[3*k+1]+=rng.uniform(-trust*.12,trust*.12)
        if np.min(constraints(trial))>=-1e-8:x0=trial
    res=minimize(lambda z:z[-1],x0,method='SLSQP',bounds=bounds,
                 constraints=[{'type':'ineq','fun':constraints}],
                 options={'maxiter':maxiter,'ftol':1e-10,'disp':False})
    if not np.all(np.isfinite(res.x)):return None,'nonfinite'
    proposal=list(sq)
    for j in indices:proposal[j]=get(res.x,j)
    p=Packing.from_squares(proposal,'v2.5-contact-nonlinear')
    audit=validate(p,tolerance=0.)
    if not audit.valid:return None,'invalid '+audit.issues[0]
    if audit.side>=old-1e-8:return None,'no exact gain'
    return normalize(p),f'accepted L={old:.9f}->{audit.side:.9f}'

def refine_contact(start: Packing, *, groups:int=12, group_size:int=8,
                   restarts:int=2, trust:float=.12, angle_trust:float=.025,
                   rotate:bool=True, maxiter:int=80, seed:int=25)->ContactResult:
    """Contact-aware multistart local search: re-optimize small clusters of touching squares.

    Boundary squares and squares with many contacts are tried first. An improvement is kept
    only if it passes the exact check.

    Args:
        start (Packing): a valid packing.
        groups (int): clusters tried, >= 1. Defaults to 12.
        group_size (int): squares per cluster, >= 1. Defaults to 8.
        restarts (int): trials per cluster, >= 1. Defaults to 2.
        trust (float): largest move per square, > 0. Defaults to 0.12.
        angle_trust (float): largest turn per square, radians, >= 0. Defaults to 0.025.
        rotate (bool): let angles change. Defaults to True.
        maxiter (int): SLSQP iterations per trial, >= 1. Defaults to 80.
        seed (int): random seed. Defaults to 25.

    Returns:
        ContactResult: the best packing and counters.

    Raises:
        ValueError: for an invalid start or invalid settings.
    """
    if not validate(start,tolerance=0.).valid:raise ValueError('initial packing is invalid')
    if min(groups,group_size,restarts,maxiter)<1 or trust<=0 or angle_trust<0:
        raise ValueError('invalid contact search settings')
    best=normalize(start);initial=enclosing_side(best);rng=np.random.default_rng(seed)
    adj,edges=_graph(best.squares,max(.06,trust));attempted=accepted=0;logs=[]
    # Prioritize squares at the upper/right boundary and those with many contacts.
    sq=best.squares
    xmax=max(v[0] for s in sq for v in vertices(s));ymax=max(v[1] for s in sq for v in vertices(s))
    priority=sorted(range(best.n),key=lambda i:(max(xmax-sq[i].x,ymax-sq[i].y),-len(adj[i])))
    # First try the boundary-constraining squares, then diversified contacts.
    seeds=sorted(range(best.n),key=lambda i:(min(xmax-sq[i].x,ymax-sq[i].y),-len(adj[i])))
    if len(seeds)>groups:
        head=seeds[:max(1,groups//2)]
        tail=[seeds[int(t)] for t in np.linspace(0,len(seeds)-1,groups-len(head),dtype=int)]
        seeds=list(dict.fromkeys(head+tail))
    for seed_index in seeds[:groups]:
        cluster=_cluster(seed_index,adj,best.squares,min(group_size,best.n))
        for restart in range(restarts):
            attempted+=1
            candidate,msg=_trial(best,cluster,trust,angle_trust,rotate,rng if restart else None,maxiter)
            if candidate is not None and enclosing_side(candidate)<enclosing_side(best)-1e-8:
                best=candidate;accepted+=1
                logs.append(f'group={seed_index} restart={restart} {msg}')
                adj,edges=_graph(best.squares,max(.06,trust))
            elif len(logs)<20 and restart==0:
                logs.append(f'group={seed_index} {msg}')
    return ContactResult(best,attempted,accepted,edges,
                         'improved' if accepted else 'no improvement',tuple(logs))
