from dataclasses import dataclass
from typing import Iterable

@dataclass(frozen=True)
class Square:
    x: float
    y: float
    angle: float = 0.0  # radians; x/y refer to square center

@dataclass(frozen=True)
class Packing:
    squares: tuple[Square, ...]
    source: str = "unknown"

    @property
    def n(self) -> int:
        return len(self.squares)

    @classmethod
    def from_squares(cls, squares: Iterable[Square], source: str = "unknown") -> "Packing":
        return cls(tuple(squares), source)
