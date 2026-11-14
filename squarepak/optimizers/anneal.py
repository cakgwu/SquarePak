"""Experimental CPU local search. Not expected to beat strong public packings yet."""
import math
import random
from dataclasses import replace
from squarepak.models import Packing
from squarepak.geometry.core import enclosing_side
from squarepak.validation.checks import validate

def anneal(start:Packing,iterations:int=3000,seed:int=42,
           translation_step:float=0.10,rotation_step:float=0.05,
           start_temperature:float=0.03,end_temperature:float=0.0001)->Packing:
    if not validate(start).valid: raise ValueError('Initial packing invalid')
    rng=random.Random(seed)
    current=start
    best=start
    best_side=enclosing_side(start)
    current_side=best_side
    for step in range(max(0,iterations)):
        frac=step/max(1,iterations-1)
        temp=start_temperature*(end_temperature/start_temperature)**frac
        idx=rng.randrange(start.n)
        squares=list(current.squares)
        s=squares[idx]
        squares[idx]=replace(s,x=s.x+rng.uniform(-translation_step,translation_step),
                             y=s.y+rng.uniform(-translation_step,translation_step),
                             angle=s.angle+rng.uniform(-rotation_step,rotation_step))
        candidate=Packing.from_squares(squares,'anneal')
        # V1 accepts only valid candidates; contact-rich grids rarely improve.
        if not validate(candidate).valid: continue
        side=enclosing_side(candidate)
        delta=side-current_side
        if delta<=0 or rng.random()<math.exp(-delta/max(temp,1e-15)):
            current,current_side=candidate,side
            if side<best_side-1e-12:
                best,best_side=candidate,side
    return best
