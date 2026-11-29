"""Independent constructive multi-start discovery; no external packing data.

Uses randomized bottom-left placement and a deterministic 5-square diamond seed.
Candidate generation is stochastic but reproducible with a seed. Every candidate
is validated before entering the portfolio; this is a heuristic, not a guarantee.
"""
import math
import random
from dataclasses import dataclass
from squarepak.models import Packing, Square
from squarepak.packing.grid import grid
from squarepak.packing.constructive import constructive_seed
from squarepak.geometry.core import enclosing_side
from squarepak.validation.checks import validate

@dataclass(frozen=True)
class DiscoveryResult:
    """Outcome of discover().

    Attributes:
        packing (Packing): best valid packing found.
        trials (int): random constructions generated.
        valid_candidates (int): constructions that validated.
        improved_candidates (int): times the best was improved.
    """
    packing: Packing
    trials: int
    valid_candidates: int
    improved_candidates: int


def _candidate(n, rng, variant):
    """Random row ("skyline") arrangement of n upright squares on the integer lattice.

    All squares are axis-aligned and on the lattice, so the result has no overlaps by
    construction. Random row widths and row offsets give distinct contact topologies.

    Args:
        n (int): number of squares.
        rng (random.Random): random source.
        variant (str): "balanced" (row widths near sqrt(n)) or any other value (random widths).

    Returns:
        Packing: the arrangement.
    """
    widths = []
    left = n
    while left:
        if variant == 'balanced':
            w = max(1, min(left, round(math.sqrt(n)) + rng.choice([-2,-1,0,1,2])))
        else:
            w = rng.randint(1, min(left, max(2, math.ceil(math.sqrt(n))*2)))
        widths.append(w)
        left -= w
    squares = []
    for row,w in enumerate(widths):
        # left-aligned, centered, and right-aligned rows are distinct layouts
        offset = rng.choice([0, (max(widths)-w)//2, max(widths)-w])
        for col in range(w):
            squares.append(Square(offset+col+.5,row+.5))
    return Packing.from_squares(squares, 'independent-random-rows')


def discover(n, trials=100, seed=42, initial=None, lp=False):
    """Multi-start search over random row arrangements, optionally refined with the fixed-angle LP.

    Args:
        n (int): puzzle size, 1 ... 1000.
        trials (int): random arrangements to try, >= 0. Defaults to 100.
        seed (int): random seed. Defaults to 42.
        initial (Packing | None): an existing packing to beat (also a candidate). Defaults to None.
        lp (bool): refine the best with the translation LP (only for n <= 150). Defaults to False.

    Returns:
        DiscoveryResult: the best valid packing and counters.

    Raises:
        ValueError: for n out of range, negative trials, or an initial packing of the wrong size.
    """
    if not 1 <= n <= 1000: raise ValueError('n must be 1..1000')
    if trials < 0: raise ValueError('trials must be nonnegative')
    if initial is not None and initial.n != n: raise ValueError('initial n mismatch')
    rng = random.Random(seed)
    candidates = [grid(n), constructive_seed(n)]
    if initial is not None: candidates.append(initial)
    best = min((p for p in candidates if validate(p, tolerance=0.0).valid),
               key=enclosing_side)
    best_side = enclosing_side(best)
    valid_count = 0
    improvements = 0
    for i in range(trials):
        p = _candidate(n,rng,'balanced' if i % 2 else 'variable')
        if not validate(p, tolerance=0.0).valid: continue
        valid_count += 1
        side = enclosing_side(p)
        if side < best_side - 1e-10:
            best,best_side=p,side
            improvements += 1
    if lp and n <= 150:
        from squarepak.optimizers.slp import refine_translations
        try:
            refined = refine_translations(best)
            if validate(refined, tolerance=0.0).valid and enclosing_side(refined) < best_side-1e-10:
                best=refined
                improvements += 1
        except (ValueError,RuntimeError):
            pass
    return DiscoveryResult(best,trials,valid_count,improvements)
