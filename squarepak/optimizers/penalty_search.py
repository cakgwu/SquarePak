"""Independent CPU rotation-aware multi-start search, with soft collision penalties.

All stored incumbents are independently SAT-validated. Soft states are never saved.
"""
import math
import random
from dataclasses import dataclass
import numpy as np
from squarepak.models import Packing, Square
from squarepak.geometry.core import enclosing_side, normalize
from squarepak.validation.checks import validate
from squarepak.packing.grid import grid
from squarepak.packing.constructive import constructive_seed

@dataclass(frozen=True)
class SearchResult:
    """Outcome of search().

    Attributes:
        packing (Packing): best validated packing (normalized).
        starts (int): starts run.
        evaluations (int): energy evaluations.
        feasible (int): states that passed the exact check.
        improved (bool): whether the result is smaller than the start.
    """
    packing: Packing
    starts: int
    evaluations: int
    feasible: int
    improved: bool


def _energy(z, weight):
    """Continuous penalty: enclosing side + weight x sum of squared pair penetrations.

    Penetration is zero when a separating axis exists; for an overlapping pair the
    smallest axis penetration is used (a non-smooth proxy).

    Args:
        z (numpy.ndarray): (n, 3) state.
        weight (float): penalty weight.

    Returns:
        float: the energy.
    """
    n = z.shape[0]
    xy=z[:,:2]; angle=z[:,2]
    co=np.cos(angle); si=np.sin(angle)
    extent=(np.abs(co)+np.abs(si))*.5
    lo=xy.min(axis=0) if n == 0 else np.min(xy-extent[:,None],axis=0)
    hi=np.max(xy+extent[:,None],axis=0)
    side=float(np.max(hi-lo))
    if n<2: return side
    delta=xy[:,None,:]-xy[None,:,:]
    # Four possible separating directions: local axes of both squares.
    axes=np.stack((np.stack((co,si),axis=-1),np.stack((-si,co),axis=-1)),axis=1)
    projection=np.abs(np.einsum('ijk,ilk->ijl',delta,axes)) # (n,n,2) owner i axes
    # projection from j's perspective is transpose, giving other two axes
    # projected half-widths of squares i and j on i's axes
    diff=angle[:,None]-angle[None,:]
    other=.5*(np.abs(np.cos(diff))+np.abs(np.sin(diff)))
    depth=0.5+other
    gap_i=np.minimum(depth-projection[:,:,0],depth-projection[:,:,1])
    penetration=np.minimum(gap_i,gap_i.T)
    ids=np.triu_indices(n,1)
    positive=np.maximum(penetration[ids],0.0)
    return side+weight*float(positive@positive)


def _packing(z, source):
    """Turn an (n, 3) state into a Packing.

    Args:
        z (numpy.ndarray): rows x, y, angle.
        source (str): provenance label.

    Returns:
        Packing: the packing.
    """
    return Packing.from_squares((Square(float(x),float(y),float(a)) for x,y,a in z),source)


def search(start: Packing, starts=8, iterations=2500, seed=2026,
           penalty=12.0, translation=0.28, rotation=0.18,
           refine=False, max_n=80):
    """CPU multi-start annealing on the penalty energy (moves of one square, of groups, and compression).

    Starts: the given packing, the grid, a perturbed copy, and the constructive seed in
    turn. Only exactly validated states can become the result; optional SLSQP rotation
    refinement at the end.

    Args:
        start (Packing): a valid packing, 1 <= n <= max_n.
        starts (int): number of starts, >= 1. Defaults to 8.
        iterations (int): moves per start, >= 1. Defaults to 2500.
        seed (int): random seed. Defaults to 2026.
        penalty (float): overlap weight, > 0. Defaults to 12.0.
        translation (float): initial move size, > 0. Defaults to 0.28.
        rotation (float): initial turn size, radians, > 0. Defaults to 0.18.
        refine (bool): run refine_rotations on the result. Defaults to False.
        max_n (int): largest n allowed (CPU cost). Defaults to 80.

    Returns:
        SearchResult: the best packing and counters.

    Raises:
        ValueError: for an invalid start, n above max_n, or invalid settings.
    """
    if not validate(start,tolerance=0.0).valid: raise ValueError('Start must be feasible')
    if not 1 <= start.n <= max_n: raise ValueError('n exceeds configured CPU search limit')
    if starts<1 or iterations<1 or penalty<=0 or translation<=0 or rotation<=0:
        raise ValueError('Invalid search settings')
    rng=random.Random(seed)
    best=start; best_side=enclosing_side(best)
    evaluations=0; feasible=0
    initial=np.array([(s.x,s.y,s.angle) for s in start.squares],dtype=float)
    for run in range(starts):
        if run==0:
            state=initial.copy()
        elif run%3==0:
            source=grid(start.n)
            state=np.array([(s.x,s.y,s.angle) for s in source.squares],dtype=float)
        elif run%3==1:
            state=initial.copy()
            state[:,:2]+=np.array([[rng.gauss(0,.28),rng.gauss(0,.28)] for _ in range(start.n)])
            state[:,2]+=np.array([rng.gauss(0,.12) for _ in range(start.n)])
        else:
            source=constructive_seed(start.n)
            state=np.array([(s.x,s.y,s.angle) for s in source.squares],dtype=float)
            state[:,:2]+=np.array([[rng.gauss(0,.18),rng.gauss(0,.18)] for _ in range(start.n)])
        energy=_energy(state,penalty); evaluations+=1
        for k in range(iterations):
            frac=k/max(1,iterations-1)
            temp=.18*(.0008/.18)**frac
            step=translation*(.12+.88*(1-frac))
            trial=state.copy()
            mode=rng.random()
            if mode<.78:
                i=rng.randrange(start.n)
                trial[i,0]+=rng.gauss(0,step)
                trial[i,1]+=rng.gauss(0,step)
                trial[i,2]+=rng.gauss(0,rotation*(.1+.9*(1-frac)))
            elif mode<.94:
                # Coherent group translation can alter the contact topology.
                count=max(1,min(start.n,rng.randint(2, max(2,start.n//3))))
                ids=rng.sample(range(start.n),count)
                dx,dy=rng.gauss(0,step),rng.gauss(0,step)
                trial[ids,0]+=dx; trial[ids,1]+=dy
            else:
                # Gentle compression deliberately enters infeasible states.
                centroid=np.mean(trial[:,:2],axis=0)
                trial[:,:2]=centroid+(trial[:,:2]-centroid)*rng.uniform(.985,1.005)
            e=_energy(trial,penalty); evaluations+=1
            if e<=energy or rng.random()<math.exp(min(0,(energy-e)/max(temp,1e-12))):
                state=trial; energy=e
                # Validate occasionally and whenever penalty energy is competitive.
                if k%100==0 or e<best_side:
                    candidate=_packing(state,'v15-anneal-seed-%d-run-%d'%(seed,run))
                    if validate(candidate,tolerance=0.0).valid:
                        feasible+=1
                        side=enclosing_side(candidate)
                        if side<best_side-1e-9:
                            best=candidate; best_side=side
    if refine and start.n<=25:
        from squarepak.optimizers.rotation import refine_rotations
        try:
            candidate=refine_rotations(best,maxiter=80)
            if validate(candidate,tolerance=0.0).valid and enclosing_side(candidate)<best_side-1e-9:
                best=candidate; best_side=enclosing_side(candidate)
        except (ValueError,RuntimeError):
            pass
    return SearchResult(normalize(best),starts,evaluations,feasible,best_side<enclosing_side(start)-1e-9)
