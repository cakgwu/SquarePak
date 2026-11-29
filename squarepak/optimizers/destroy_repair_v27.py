"""V2.7 topology-changing destroy/repair beam search.

All starts come from the user's independently generated portfolio. Beam states
are collision-free at every insertion. Final improvements require exact SAT.
"""
from __future__ import annotations
from dataclasses import dataclass
import math
import random
from squarepak.models import Square, Packing
from squarepak.geometry.core import bounds, enclosing_side, normalize, overlap
from squarepak.validation.checks import validate
from squarepak.optimizers.contact_v25 import _graph, _cluster

@dataclass(frozen=True)
class RepairResult:
    """Outcome of refine_repair.

    Attributes:
        packing (Packing): best packing found.
        attempted (int): destroy/repair attempts.
        accepted (int): attempts that improved the side (plus a successful polish).
        status (str): "improved" or "no improvement".
        diagnostics (tuple[str, ...]): log lines.
    """
    packing: Packing
    attempted: int
    accepted: int
    status: str
    diagnostics: tuple[str, ...]

def _box(squares):
    """Bounding box of a list of squares ((0, 0, 0, 0) if empty).

    Args:
        squares (list[Square]): the squares.

    Returns:
        tuple[float, float, float, float]: (xmin, ymin, xmax, ymax).
    """
    if not squares:return (0.,0.,0.,0.)
    return bounds(Packing.from_squares(squares))

def _anchors(placed, original, side, rng, limit):
    # Centers at a square's edge and corners, plus existing locations.
    """Candidate centres for re-inserting a removed square: next to edges and corners of placed squares.

    Args:
        placed (list[Square]): squares already placed.
        original (Square): the removed square (its old position is always a candidate).
        side (float): current side (limits how far candidates may be).
        rng (random.Random): random source for the diverse tail of the list.
        limit (int): candidates to return.

    Returns:
        list[tuple[float, float]]: candidate centres, most compact first.
    """
    coords={(round(original.x,8),round(original.y,8))}
    if not placed:return [(original.x,original.y)]
    xmin,ymin,xmax,ymax=_box(placed)
    xs=[xmin+.5,xmax+.5,original.x]
    ys=[ymin+.5,ymax+.5,original.y]
    for s in placed:
        h=.5*(abs(math.cos(s.angle))+abs(math.sin(s.angle)))
        xs.extend((s.x-1,s.x+1,s.x-h-.5,s.x+h+.5,s.x))
        ys.extend((s.y-1,s.y+1,s.y-h-.5,s.y+h+.5,s.y))
    # Pair x and y edge coordinates; these are distinct topological placements.
    xs=sorted(set(round(v,7) for v in xs));ys=sorted(set(round(v,7) for v in ys))
    for x in xs:
        for y in ys:
            if abs(x-original.x)>max(3.,side*.75) or abs(y-original.y)>max(3.,side*.75):continue
            coords.add((x,y))
    candidates=sorted(coords,key=lambda p:(max(xmax,p[0]+.5)-min(xmin,p[0]-.5),
                          max(ymax,p[1]+.5)-min(ymin,p[1]-.5),
                          (p[0]-original.x)**2+(p[1]-original.y)**2))
    # Keep a mixture of compact candidates and farther structural alternatives.
    if len(candidates)>limit:
        near=candidates[:max(1,limit*3//4)]
        tail=candidates[len(near):]
        rng.shuffle(tail)
        candidates=near+tail[:limit-len(near)]
    return candidates

def _insert(placed, square, side, rng, candidate_limit, rotations):
    """Collision-free placements of one square among the placed ones.

    Args:
        placed (list[Square]): squares already placed.
        square (Square): the square to insert (its angle is always tried).
        side (float): current side.
        rng (random.Random): random source.
        candidate_limit (int): anchor positions tried.
        rotations (bool): also try 0, 45, -45 and 90 degrees.

    Yields:
        Square: each placement that does not overlap a placed square.
    """
    angles=[square.angle]
    if rotations:
        angles.extend((0.,math.pi/4,-math.pi/4,math.pi/2))
    angles=list(dict.fromkeys(round(a,10) for a in angles))
    for x,y in _anchors(placed,square,side,rng,candidate_limit):
        for angle in angles:
            cand=Square(x,y,angle)
            # Broad phase, then exact SAT.
            h=.5*(abs(math.cos(angle))+abs(math.sin(angle)))
            if any(abs(x-p.x)<h+.5*(abs(math.cos(p.angle))+abs(math.sin(p.angle)))+1e-9 and
                   abs(y-p.y)<h+.5*(abs(math.cos(p.angle))+abs(math.sin(p.angle)))+1e-9 and
                   overlap(cand,p,tolerance=0.) for p in placed):continue
            yield cand

def _repair(start, removed, beam_width, candidate_limit, rotations, rng):
    """Beam-search re-insertion of the removed squares (two insertion orders).

    Args:
        start (Packing): the current packing.
        removed (Iterable[int]): indices of the squares taken out.
        beam_width (int): partial states kept per step.
        candidate_limit (int): placements tried per square.
        rotations (bool): allow other angles on re-insertion.
        rng (random.Random): random source.

    Returns:
        Packing | None: the best validated packing smaller than start, or None.
    """
    original=start.squares
    remaining={i:s for i,s in enumerate(original) if i not in removed}
    base=list(remaining.values())
    base_side=enclosing_side(Packing.from_squares(base)) if base else 0.
    # Two insertion orders explore different contact topologies.
    orders=[sorted(removed),list(reversed(sorted(removed)))]
    best=None
    for order in orders:
        states=[({},base_side,0.)]
        for idx in order:
            next_states=[]
            for inserted,_,_ in states:
                placed=base+list(inserted.values())
                for candidate in _insert(placed,original[idx],enclosing_side(start),rng,candidate_limit,rotations):
                    new=dict(inserted);new[idx]=candidate
                    box=_box(placed+[candidate]);width=box[2]-box[0];height=box[3]-box[1]
                    side=max(width,height)
                    # Lower bound cannot improve as more squares are inserted.
                    if side>=enclosing_side(start)-1e-8:continue
                    displacement=sum((new[j].x-original[j].x)**2+(new[j].y-original[j].y)**2 for j in new)
                    next_states.append((new,side,displacement))
            if not next_states:break
            next_states.sort(key=lambda state:(state[1],state[2]))
            # Preserve spatial diversity instead of keeping near-duplicates.
            seen=set();states=[]
            for item in next_states:
                key=tuple((j,round(s.x,3),round(s.y,3),round(s.angle,3)) for j,s in sorted(item[0].items()))
                if key in seen:continue
                seen.add(key);states.append(item)
                if len(states)>=beam_width:break
        else:
            for inserted,_,_ in states:
                full=[inserted.get(i,original[i]) for i in range(start.n)]
                p=Packing.from_squares(full,'v2.7-destroy-repair')
                check=validate(p,tolerance=0.)
                if check.valid and check.side<enclosing_side(start)-1e-8 and (best is None or check.side<enclosing_side(best)):
                    best=normalize(p)
    return best

def refine_repair(start: Packing, *, groups=12,remove_count=3,beam_width=8,
                  candidates=60,rotations=False,seed=27,polish=False,
                  polish_groups=3,polish_maxiter=40):
    """Destroy-and-repair search: remove a few neighbouring squares and re-insert them elsewhere.

    Changes contact topology, which local refiners cannot do. Optionally polishes an
    improvement with refine_feasible.

    Args:
        start (Packing): a valid packing.
        groups (int): destroy attempts. Defaults to 12.
        remove_count (int): squares removed per attempt. Defaults to 3.
        beam_width (int): beam width of the re-insertion. Defaults to 8.
        candidates (int): placements tried per square. Defaults to 60.
        rotations (bool): allow other angles on re-insertion. Defaults to False.
        seed (int): random seed. Defaults to 27.
        polish (bool): run refine_feasible after an improvement. Defaults to False.
        polish_groups (int): clusters for the polish. Defaults to 3.
        polish_maxiter (int): SLSQP iterations for the polish. Defaults to 40.

    Returns:
        RepairResult: the best packing and counters.

    Raises:
        ValueError: for an invalid start or non-positive settings.
    """
    if not validate(start,tolerance=0.).valid:raise ValueError('initial packing invalid')
    if min(groups,remove_count,beam_width,candidates)<1:raise ValueError('positive search settings required')
    rng=random.Random(seed)
    best=normalize(start);attempted=accepted=0;logs=[]
    adj,_=_graph(best.squares,.08)
    _,_,xmax,ymax=bounds(best)
    seeds=sorted(range(best.n),key=lambda i:(min(xmax-best.squares[i].x,ymax-best.squares[i].y),-len(adj[i])))
    # Spread search across boundary and interior seeds.
    if len(seeds)>groups:
        head=seeds[:max(1,groups//2)]
        tail=seeds[max(1,groups//2):];rng.shuffle(tail)
        seeds=head+tail[:groups-len(head)]
    for center in seeds[:groups]:
        cluster=_cluster(center,adj,best.squares,min(remove_count,best.n))
        attempted+=1
        candidate=_repair(best,cluster,beam_width,candidates,rotations,rng)
        if candidate is not None and enclosing_side(candidate)<enclosing_side(best)-1e-8:
            old=enclosing_side(best);best=candidate;accepted+=1
            logs.append(f'group={center} removed={cluster} accepted L={old:.10f}->{enclosing_side(best):.10f}')
            adj,_=_graph(best.squares,.08)
        elif len(logs)<25:logs.append(f'group={center} removed={cluster} no valid gain')
    if polish and accepted:
        from squarepak.optimizers.contact_v26 import refine_feasible
        result=refine_feasible(best,groups=polish_groups,group_size=min(8,best.n),restarts=1,maxiter=polish_maxiter)
        if validate(result.packing,tolerance=0.).valid and enclosing_side(result.packing)<enclosing_side(best)-1e-8:
            best=result.packing;logs.append('V2.6 polish improved');accepted+=1
    return RepairResult(best,attempted,accepted,'improved' if accepted else 'no improvement',tuple(logs))
