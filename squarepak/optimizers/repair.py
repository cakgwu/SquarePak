"""Float64 geometry repair using explicit, iteratively reselected SAT constraints.

For each square pair choose a separating axis and side, then solve a
nonlinear program with SLSQP. Rechoose axes after each pass. All accepted
results must pass the independent strict float64 geometry validator.
"""
from dataclasses import dataclass
import math
import numpy as np
from scipy.optimize import minimize
from squarepak.models import Packing, Square
from squarepak.geometry.core import normalize
from squarepak.validation.checks import validate

@dataclass(frozen=True)
class RepairResult:
    packing: Packing
    valid: bool
    initial_side: float
    final_side: float
    initial_max_penetration: float
    final_max_penetration: float
    iterations: int


def _axes(a):
    c, s = math.cos(a), math.sin(a)
    return ((c, s), (-s, c))


def _pair_gaps(s, i, j):
    a, b = s[i], s[j]
    dx, dy = b[0]-a[0], b[1]-a[1]
    out = []
    for owner, axis_index, axis in ((i,k,v) for k,v in enumerate(_axes(a[2]))):
        proj = abs(dx*axis[0]+dy*axis[1])
        da = abs(axis[0]*math.cos(a[2])+axis[1]*math.sin(a[2])) + abs(-axis[0]*math.sin(a[2])+axis[1]*math.cos(a[2]))
        db = abs(axis[0]*math.cos(b[2])+axis[1]*math.sin(b[2])) + abs(-axis[0]*math.sin(b[2])+axis[1]*math.cos(b[2]))
        out.append((proj - .5*(da+db), owner, axis_index, 1 if dx*axis[0]+dy*axis[1]>=0 else -1))
    for k,axis in enumerate(_axes(b[2])):
        proj = dx*axis[0]+dy*axis[1]
        da = abs(axis[0]*math.cos(a[2])+axis[1]*math.sin(a[2])) + abs(-axis[0]*math.sin(a[2])+axis[1]*math.cos(a[2]))
        db = abs(axis[0]*math.cos(b[2])+axis[1]*math.sin(b[2])) + abs(-axis[0]*math.sin(b[2])+axis[1]*math.cos(b[2]))
        out.append((abs(proj)-.5*(da+db),j,k,1 if proj>=0 else -1))
    return out


def max_penetration(state):
    s=np.asarray(state,dtype=np.float64)
    return max((max(0.,-max(t[0] for t in _pair_gaps(s,i,j))) for i in range(len(s)) for j in range(i+1,len(s))),default=0.)


def _packing(s, source):
    return Packing.from_squares((Square(float(x),float(y),float(a)) for x,y,a in s),source)


def repair_candidate(state, incumbent_side=math.inf, passes=3, maxiter=180, clearance=2e-7,
                     side_cap=None, proximity_weight=0.0):
    """Attempt to convert an overlapping GPU state into a strictly valid packing.

    Returns diagnostics even on failure. Never treats a small penalty as proof
    of feasibility. Repair is CPU-only and intended for selected GPU elites.
    """
    s=np.asarray(state,dtype=np.float64).copy()
    if s.ndim!=2 or s.shape[1]!=3 or len(s)<1 or not np.all(np.isfinite(s)):
        raise ValueError('state must be finite (n,3)')
    if side_cap is not None and (not math.isfinite(side_cap) or side_cap <= 0):
        raise ValueError('side_cap must be positive and finite')
    if proximity_weight < 0 or not math.isfinite(proximity_weight):
        raise ValueError('proximity_weight must be finite and nonnegative')
    n=len(s)
    initial=_packing(s,'v18-before-repair')
    initial_side=validate(initial,tolerance=0).side
    initial_pen=max_penetration(s)
    best=initial
    best_valid=validate(initial,tolerance=0).valid
    best_side=initial_side if best_valid else math.inf
    iterations=0
    # Center state near origin to reduce numerical conditioning issues.
    s[:,:2]-=np.mean(s[:,:2],axis=0)
    for iteration in range(passes):
        choices=[]
        for i in range(n):
            for j in range(i+1,n):
                gap,owner,k,sign=max(_pair_gaps(s,i,j),key=lambda q:q[0])
                choices.append((i,j,owner,k,sign))
        # Variables are x,y,angle for each square, plus enclosing side L.
        x0=np.r_[s.ravel(), max(initial_side,math.sqrt(n))+.02]
        def bounds_constraints(v):
            q=v[:-1].reshape(n,3)
            radius=.5*(np.abs(np.cos(q[:,2]))+np.abs(np.sin(q[:,2])))
            # center the bounding box about the origin; translation invariant
            L=v[-1]
            return np.r_[L/2-q[:,0]-radius,L/2+q[:,0]-radius,
                         L/2-q[:,1]-radius,L/2+q[:,1]-radius]
        def pair_constraints(v):
            q=v[:-1].reshape(n,3)
            vals=[]
            for i,j,owner,k,sign in choices:
                axis=_axes(q[owner,2])[k]
                delta=q[j,:2]-q[i,:2]
                def extent(angle):
                    c,si=math.cos(angle),math.sin(angle)
                    return .5*(abs(axis[0]*c+axis[1]*si)+abs(-axis[0]*si+axis[1]*c))
                vals.append(sign*(delta[0]*axis[0]+delta[1]*axis[1])-extent(q[i,2])-extent(q[j,2])-clearance)
            return np.asarray(vals)
        reference=s.copy()
        constraints=[{'type':'ineq','fun':bounds_constraints},
                     {'type':'ineq','fun':pair_constraints}]
        if side_cap is not None:
            constraints.append({'type':'ineq','fun':lambda v: side_cap-v[-1]})
        # Side length remains the primary objective. A small regularizer
        # discourages disruptive repairs that lose the GPU contact structure.
        def objective(v):
            q=v[:-1].reshape(n,3)
            delta=q-reference
            delta[:,2]=np.arctan2(np.sin(delta[:,2]),np.cos(delta[:,2]))
            return v[-1]+proximity_weight*float(np.sum(delta*delta))
        result=minimize(objective,x0,method='SLSQP',
                        constraints=constraints,
                        bounds=[(None,None)]*(3*n)+[(math.sqrt(n),None)],
                        options={'maxiter':maxiter,'ftol':1e-9,'disp':False})
        iterations+=int(result.nit)
        q=np.asarray(result.x[:-1]).reshape(n,3)
        if np.all(np.isfinite(q)):
            s=q
            p=_packing(s,'v18-slsqp-repaired')
            check=validate(p,tolerance=0)
            if check.valid and check.side < best_side:
                best=normalize(p)
                best_valid=True
                best_side=check.side
            if check.valid and check.side < incumbent_side-1e-8:
                break
    final=best if best_valid else _packing(s,'v18-repair-unresolved')
    return RepairResult(final,best_valid,initial_side,validate(final,tolerance=0).side,
                        initial_pen,max_penetration(np.asarray([(a.x,a.y,a.angle) for a in final.squares])),iterations)
