"""Validated constructive seed packings. All coordinates describe unit squares."""
import math

from squarepak.models import Packing, Square
from squarepak.packing.grid import grid
from squarepak.validation.checks import validate


def five_square_seed(clearance: float = 1e-7) -> Packing:
    """The n = 5 optimum: four corner squares around a 45-degree central square.

    Side 2 + 1/sqrt(2) plus clearance, below the 3 x 3 grid side.

    Args:
        clearance (float): extra side length, > 0, so the packing validates strictly.
            Defaults to 1e-7.

    Returns:
        Packing: the validated packing (source "constructive-five-diamond").

    Raises:
        ValueError: if clearance <= 0.
        RuntimeError: if the result fails validation (should not happen).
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
    """A simple starting packing for n: the five-square diamond for n = 5, else the grid.

    Args:
        n (int): puzzle size, 1 ... 1000.

    Returns:
        Packing: the seed packing.
    """
    if n == 5:
        return five_square_seed()
    return grid(n)
