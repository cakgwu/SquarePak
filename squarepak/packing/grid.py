"""The plain upright grid packing, the fallback for every n."""
import math

from squarepak.models import Packing, Square


def grid(n:int)->Packing:
    """Place n upright squares row by row in a ceil(sqrt(n))-wide grid.

    Args:
        n (int): number of squares, 1 ... 1000.

    Returns:
        Packing: the grid packing (source "grid"), side ceil(sqrt(n)).

    Raises:
        ValueError: if n is outside 1 ... 1000.
    """
    if not 1<=n<=1000:
        raise ValueError("n must be between 1 and 1000")
    cols=math.ceil(math.sqrt(n))
    return Packing.from_squares((Square(float(i%cols)+0.5,float(i//cols)+0.5,0.0)
                                 for i in range(n)),"grid")
