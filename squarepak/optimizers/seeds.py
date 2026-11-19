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
    return {n: (enclosing_side(port[n]) if n in port else float(math.ceil(math.sqrt(n))))
            for n in range(1, max_n + 1)}


def seed_gain(n0: int, s_new: float, sides: dict[int, float], max_n: int = 1000):
    """Score gain and puzzles improved if seed n0 had side s_new (after extend + fill)."""
    gain, improved = 0.0, []

    def credit(lo: int, hi: int, side: float):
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
    print('Seed ranking: total score gain if this puzzle reached the best-known side (delta),\n'
          'counting the puzzle itself plus every larger puzzle search-extend could grow from it.\n'
          f'Puzzles already at the record are listed only with --include-records (delta {probe}).')
    print(f'{"rank":>4} {"n":>5} {"your side":>13} {"best known":>13} {"behind":>9} '
          f'{"delta":>8} {"puzzles helped":>15} {"up to n":>8} {"score gain":>11}')
    for i, r in enumerate(rows[:k], 1):
        print(f'{i:>4} {r["n"]:>5} {r["side"]:>13.9f} {r["best_known"]:>13.9f} {r["behind"]:>9.6f} '
              f'{r["delta"]:>8.5f} {r["feeds"]:>15} {r["largest"]:>8} {r["gain"]:>11.6f}')
