"""Kaggle normalized side objective. Local float64 approximations are NOT official certification."""
import math
from squarepak.geometry.core import enclosing_side
from squarepak.models import Packing

def contribution(p: Packing) -> float:
    if p.n < 1: raise ValueError("Empty packing")
    return max(0.0, enclosing_side(p) / math.sqrt(p.n) - 1.0)

def grid_contribution(n: int) -> float:
    if n < 1: raise ValueError("n must be positive")
    return math.ceil(math.sqrt(n)) / math.sqrt(n) - 1.0

def total_score(packings: dict[int, Packing], min_n: int = 1, max_n: int = 1000,
                missing_grid: bool = True) -> float:
    total = 0.0
    for n in range(min_n, max_n + 1):
        if n in packings:
            if packings[n].n != n: raise ValueError(f"n mismatch: {n}")
            total += contribution(packings[n])
        elif missing_grid:
            total += grid_contribution(n)
        else:
            raise ValueError(f"Missing packing n={n}")
    return total
