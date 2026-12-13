"""Kaggle normalized side objective. Local float64 approximations are NOT official certification."""
import math

from squarepak.geometry.core import enclosing_side
from squarepak.models import Packing


def contribution(p: Packing) -> float:
    """Score term of one packing: side / sqrt(n) - 1 (0 for a perfect fit).

    Args:
        p (Packing): the packing.

    Returns:
        float: max(0, enclosing_side(p) / sqrt(p.n) - 1).

    Raises:
        ValueError: if the packing is empty.
    """
    if p.n < 1: raise ValueError("Empty packing")
    return max(0.0, enclosing_side(p) / math.sqrt(p.n) - 1.0)

def grid_contribution(n: int) -> float:
    """Score term of the plain ceil(sqrt(n)) x ceil(sqrt(n)) grid; Kaggle charges this for a missing n.

    Args:
        n (int): puzzle size, n >= 1.

    Returns:
        float: ceil(sqrt(n)) / sqrt(n) - 1.

    Raises:
        ValueError: if n < 1.
    """
    if n < 1: raise ValueError("n must be positive")
    return math.ceil(math.sqrt(n)) / math.sqrt(n) - 1.0

def total_score(packings: dict[int, Packing], min_n: int = 1, max_n: int = 1000,
                missing_grid: bool = True) -> float:
    """Competition score: the sum of the score terms over n = min_n ... max_n.

    Args:
        packings (dict[int, Packing]): portfolio, keyed by n.
        min_n (int): first puzzle. Defaults to 1.
        max_n (int): last puzzle. Defaults to 1000.
        missing_grid (bool): charge the grid term for a missing n (True, as Kaggle does) or
            raise (False). Defaults to True.

    Returns:
        float: the total (lower is better). A local float64 estimate, not the official metric.

    Raises:
        ValueError: if a stored packing has the wrong number of squares, or an n is missing
            while missing_grid is False.
    """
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
