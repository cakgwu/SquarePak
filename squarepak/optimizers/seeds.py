"""V2.16 seed ranking for search-basin --seeds.

Large-n packings are mostly grown from small non-integer packings by
L-extension (search-extend): a seed with n0 squares in side s0 gives
n0 + m*floor(s0) + m*floor(s0+m) squares in side s0 + m, and every smaller
count can reuse that side. So shaving d off one seed can lower the side of
many larger puzzles at once.

For each candidate seed this module asks: if its side dropped by d, how much
would the total score fall once search-extend propagates it? d is the larger
of --seed-probe and the gap to the best-known side for that seed (matching a
known record is a realistic target; beating one is not).
"""
from __future__ import annotations

import math

from squarepak.geometry.core import enclosing_side
from squarepak.packing.lextend import count_for, GAP

# Sides proven optimal (Friedman / Ellsworth surveys); no search can beat them.
PROVEN = {2, 3, 5, 6, 7, 8, 10, 13, 14, 15, 24, 34, 35, 46, 47, 48}


def current_sides(port, max_n: int = 1000) -> dict[int, float]:
    """Side of every puzzle 1 ... max_n (the grid side where the portfolio has none).

    Args:
        port (dict[int, Packing]): portfolio by n.
        max_n (int): last puzzle. Defaults to 1000.

    Returns:
        dict[int, float]: n -> side.
    """
    return {n: (enclosing_side(port[n]) if n in port else float(math.ceil(math.sqrt(n))))
            for n in range(1, max_n + 1)}


def seed_gain(n0: int, s_new: float, sides: dict[int, float], max_n: int = 1000):
    """Score gain, and puzzles improved, if seed n0 had side s_new (after L-extension and monotone fill).

    Args:
        n0 (int): the seed puzzle.
        s_new (float): hypothetical new side of n0.
        sides (dict[int, float]): current sides of all puzzles.
        max_n (int): last puzzle counted. Defaults to 1000.

    Returns:
        tuple[float, list[int]]: (total score gain, puzzles that would improve).
    """
    gain, improved = 0.0, []

    def credit(lo: int, hi: int, side: float):
        """Add the gain for puzzles lo ... hi if a packing of the given side would beat them.

        Args:
            lo (int): first puzzle.
            hi (int): last puzzle.
            side (float): side available for these puzzles.

        Returns:
            None. Updates gain and improved in the enclosing function.
        """
        nonlocal gain
        for n in range(max(lo, 2), min(hi, max_n) + 1):
            if side < sides[n] - 1e-9:
                gain += (sides[n] - side) / math.sqrt(n)
                improved.append(n)

    credit(2, n0, s_new)                                 # the seed itself, and fill below it
    prev = n0
    for m in range(1, 200):
        c = count_for(n0, s_new, m)
        credit(prev + 1, c, s_new + m + GAP)
        prev = c
        if c >= max_n:
            break
    return gain, improved


def rank_seeds(port, reference: dict[int, dict], probe: float = 0.005,
               seed_max_n: int = 1000, max_n: int = 1000, include_records: bool = False) -> list[dict]:
    """Rank seed puzzles by the total gain if each reached the best-known side.

    Args:
        port (dict[int, Packing]): portfolio by n.
        reference (dict[int, dict]): best-known sides, n -> {"best": side, ...}.
        probe (float): assumed improvement for puzzles already at the record. Defaults to 0.005.
        seed_max_n (int): largest seed considered. Defaults to 1000.
        max_n (int): last puzzle counted. Defaults to 1000.
        include_records (bool): also rank puzzles already at the record. Defaults to False.

    Returns:
        list[dict]: rows with n, side, best_known, behind, delta, gain, feeds (puzzles fed)
            and largest (largest puzzle fed), best gain first.
    """
    sides = current_sides(port, max_n)
    rows = []
    for n0 in range(2, min(seed_max_n, max_n) + 1):
        s0 = sides[n0]
        if math.isqrt(n0) ** 2 == n0 or n0 in PROVEN or abs(s0 - round(s0)) < 1e-6:
            continue
        ref = reference.get(n0, {}).get('best', s0)
        behind = max(0.0, s0 - ref)
        if behind < 1e-7 and not include_records:
            continue                      # already at the record: beating it is a long shot
        d = behind if behind >= 1e-7 else probe
        gain, imp = seed_gain(n0, s0 - d, sides, max_n)
        if gain <= 0:
            continue
        rows.append({'n': n0, 'side': s0, 'best_known': ref, 'behind': behind, 'delta': d,
                     'gain': gain, 'feeds': len([k for k in imp if k != n0]),
                     'largest': max(imp) if imp else n0})
    rows.sort(key=lambda r: -r['gain'])
    return rows


def print_table(rows: list[dict], k: int, probe: float) -> None:
    """Print the seed ranking table.

    Args:
        rows (list[dict]): output of rank_seeds.
        k (int): how many rows to print.
        probe (float): the probe value, for the explanation line.

    Returns:
        None.
    """
    print('Seed ranking: total score gain if this puzzle reached the best-known side (delta),\n'
          'counting the puzzle itself plus every larger puzzle search-extend could grow from it.\n'
          f'Puzzles already at the record are listed only with --include-records (delta {probe}).')
    print(f'{"rank":>4} {"n":>5} {"your side":>13} {"best known":>13} {"behind":>9} '
          f'{"delta":>8} {"puzzles helped":>15} {"up to n":>8} {"score gain":>11}')
    for i, r in enumerate(rows[:k], 1):
        print(f'{i:>4} {r["n"]:>5} {r["side"]:>13.9f} {r["best_known"]:>13.9f} {r["behind"]:>9.6f} '
              f'{r["delta"]:>8.5f} {r["feeds"]:>15} {r["largest"]:>8} {r["gain"]:>11.6f}')
