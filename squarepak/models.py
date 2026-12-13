"""Core immutable data types: one unit square and one packing of n unit squares."""
from dataclasses import dataclass
from typing import Iterable


@dataclass(frozen=True)
class Square:
    """One unit square (side length 1) placed in the plane.

    Attributes:
        x (float): x coordinate of the square's center.
        y (float): y coordinate of the square's center.
        angle (float): rotation about the center, in radians (0 = edges parallel to the axes).
            Defaults to 0.0.
    """
    x: float
    y: float
    angle: float = 0.0  # radians; x/y refer to square center

@dataclass(frozen=True)
class Packing:
    """An arrangement of unit squares, the candidate answer for one puzzle n.

    Immutable (frozen dataclass), so a Packing can be shared safely between optimizers.

    Attributes:
        squares (tuple[Square, ...]): the squares, in square_id order.
        source (str): free-text provenance, e.g. "grid", "csv:jazivxt" or an optimizer
            trail such as "ga-456|GA island 3 ...". Defaults to "unknown".
    """
    squares: tuple[Square, ...]
    source: str = "unknown"

    @property
    def n(self) -> int:
        """Number of squares in the packing (the puzzle size n).

        Returns:
            int: len(self.squares).
        """
        return len(self.squares)

    @classmethod
    def from_squares(cls, squares: Iterable[Square], source: str = "unknown") -> "Packing":
        """Build a Packing from any iterable of squares.

        Args:
            squares (Iterable[Square]): the squares; consumed once and stored as a tuple.
            source (str): provenance label. Defaults to "unknown".

        Returns:
            Packing: the new packing.
        """
        return cls(tuple(squares), source)
