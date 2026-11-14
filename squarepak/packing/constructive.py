"""Validated constructive seed packings. All coordinates describe unit squares."""
import math
from squarepak.models import Packing, Square
from squarepak.packing.grid import grid
from squarepak.validation.checks import validate


def five_square_seed(clearance: float = 1e-7) -> Packing:
    """Four corner squares surrounding a 45-degree central square.

    Side length 2 + 1/sqrt(2) plus clearance, below the 3x3 grid side.
    """
    if clearance <= 0:
        raise ValueError("clearance must be positive")
    side = 2.0 + 1.0 / math.sqrt(2.0) + clearance
    c = side / 2.0
    squares = [Square(.5, .5), Square(side-.5, .5),
               Square(.5, side-.5), Square(side-.5, side-.5),
               Square(c, c, math.pi/4)]
    result = Packing.from_squares(squares, "constructive-five-diamond")
    check = validate(result, tolerance=0.0)
    if not check.valid:
        raise RuntimeError(f"Constructive seed invalid: {check.issues}")
    return result


def constructive_seed(n: int) -> Packing:
    if n == 5:
        return five_square_seed()
    return grid(n)
