import math
from squarepak.geometry.core import enclosing_side
from squarepak.models import Packing

def contribution(p: Packing)->float:
    '''

    :param p:
    :return:
    '''
    if p.n<1: raise ValueError("Empty packing")
    return enclosing_side(p)/math.sqrt(p.n)-1.0

def total_score(packings:dict[int,Packing], min_n:int=1,max_n:int=1000)->float:
    '''

    :param packings:
    :param min_n:
    :param max_n:
    :return:
    '''
    missing=[n for n in range(min_n,max_n+1) if n not in packings]
    if missing: raise ValueError(f"Missing packings, e.g. {missing[:8]}")
    return sum(contribution(packings[n]) for n in range(min_n,max_n+1))
