"""V1.9 repair-aware elite selection and reproducible local repair restarts."""
import math
import numpy as np
from squarepak.optimizers.repair import repair_candidate, max_penetration


def select_repair_candidates(states, sides, overlaps, incumbent_side, count):
    """Prioritize estimated repairability, with diversity across risk profiles.

    Soft overlap is a *heuristic*, not proof of geometric feasibility.
    Choose a blend of low-overlap and low-side candidates, rather than only
    the lowest-penalty candidates (which often repair back to the grid).
    """
    states=np.asarray(states)
    sides=np.asarray(sides,dtype=float)
    overlaps=np.asarray(overlaps,dtype=float)
    if states.ndim!=3 or states.shape[2]!=3 or sides.shape!=(len(states),) or overlaps.shape!=(len(states),):
        raise ValueError('Inconsistent candidate shapes')
    if not (1<=count<=len(states)) or not np.all(np.isfinite(sides)) or not np.all(np.isfinite(overlaps)):
        raise ValueError('Invalid candidate count or scores')
    # Relative side excess + square-root penalty estimates the amount of
    # expansion likely required to repair. Scale to be dimensionally similar.
    risk=np.sqrt(np.maximum(overlaps,0.0))
    predicted=sides + 2.0*risk
    # Three complementary orderings promote both compactness and repairability.
    rankings=(np.argsort(predicted,kind='stable'),
              np.argsort(overlaps,kind='stable'),
              np.argsort(sides,kind='stable'))
    chosen=[]
    # Round-robin balances the three rankings and prevents a single metric
    # from monopolizing the expensive CPU repair budget.
    for rank in range(len(states)):
        for order in rankings:
            idx=int(order[rank])
            if idx not in chosen:
                chosen.append(idx)
                if len(chosen)==count:
                    return chosen
    return chosen


def perturb_for_repair(state, rng, scale, attempt):
    """Perturb a small subset of squares to explore different SAT contacts."""
    q=np.asarray(state,dtype=np.float64).copy()
    if attempt==0 or scale==0:
        return q
    n=len(q)
    indices=rng.choice(n,size=max(1,min(n,math.ceil(n*.25))),replace=False)
    q[indices,:2]+=rng.normal(0,scale,size=(len(indices),2))
    q[indices,2]+=rng.normal(0,scale*.3,size=len(indices))
    return q


def repair_with_restarts(state, incumbent_side, attempts=3, perturbation=.012,
                         passes=3,maxiter=180,seed=0,proximity_weight=.003):
    """Try bounded, compactness-preserving repair, then an unconstrained fallback.

    Only strict float64 validated packings returned by repair_candidate count.
    """
    if attempts<1 or perturbation<0:
        raise ValueError('Invalid repair restart parameters')
    rng=np.random.default_rng(seed)
    best=None
    valid_count=0
    best_side=math.inf
    for k in range(attempts):
        trial=perturb_for_repair(state,rng,perturbation,k)
        # If a strictly better incumbent is feasible, cap the enclosing side.
        cap=incumbent_side-1e-7 if math.isfinite(incumbent_side) else None
        if cap is not None and cap <= math.sqrt(len(trial))+1e-9:
            cap=None
        r=repair_candidate(trial,incumbent_side=incumbent_side,passes=passes,
                           maxiter=maxiter,side_cap=cap,
                           proximity_weight=proximity_weight)
        if r.valid:
            valid_count+=1
            if r.final_side < best_side:
                best,best_side=r,r.final_side
    # Fallback ensures repair statistics still include ordinary feasibility,
    # even if the improvement-constrained NLP cannot find a solution.
    total_attempts=attempts
    if best is None:
        total_attempts+=1
        r=repair_candidate(state,incumbent_side=incumbent_side,passes=passes,maxiter=maxiter)
        if r.valid:
            best,best_side=r,r.final_side
            valid_count+=1
    return best,valid_count,total_attempts
