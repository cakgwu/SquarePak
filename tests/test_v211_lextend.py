import math
from squarepak.models import Packing, Square
from squarepak.packing.lextend import l_extend, count_for, best_extensions
from squarepak.packing.grid import grid
from squarepak.validation.checks import validate


def five():
    s = 2 + math.sqrt(2) / 2 + 1e-9
    c = s / 2
    sq = [Square(.5, .5, 0), Square(s - .5, .5, 0), Square(.5, s - .5, 0),
          Square(s - .5, s - .5, 0), Square(c, c, math.pi / 4)]
    p = Packing.from_squares(sq, 'five')
    assert validate(p, tolerance=0.).valid
    return p


def test_l_extend_count_side_and_validity():
    p = five()
    q = l_extend(p, 3)
    assert q.n == count_for(5, 2 + math.sqrt(2) / 2, 3) == 26
    v = validate(q, tolerance=0.)
    assert v.valid
    assert abs(v.side - (5 + math.sqrt(2) / 2)) < 1e-7      # beats the 6 grid


def test_best_extensions_only_returns_improvements():
    port = {n: grid(n) for n in range(1, 61)}
    port[5] = five()
    found = best_extensions(port, rounds=2, max_n=60)
    assert 26 in found
    for n, q in found.items():
        assert q.n == n and validate(q, tolerance=0.).valid
        assert validate(q, tolerance=0.).side < math.ceil(math.sqrt(n))
