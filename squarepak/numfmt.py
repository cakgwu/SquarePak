"""Number formats for progress lines: every significant digit, never an exponent (V2.28.9).

Sides print as float64's shortest round-trip form (up to 17 significant digits), so the
printed value is exactly the stored one. Changes print as plain decimals, worked out in
decimal arithmetic from those same strings, so 7.690355943646 -> 7.690355937288 shows
side -0.000000006358, not -6.358000000302587e-09.
"""
from decimal import Decimal, localcontext


def side(x: float) -> str:
    """A side length with all its significant digits.

    Args:
        x (float): the side.

    Returns:
        str: float64's shortest round-trip decimal, e.g. '7.690355937288' or '8.0'.
    """
    return _plain(Decimal(repr(float(x))))


def change(new: float, old: float) -> str:
    """new - old as a signed plain decimal, exact for the two printed values.

    Args:
        new (float): the new side.
        old (float): the old side.

    Returns:
        str: e.g. '-0.000000006358'.
    """
    d = Decimal(repr(float(new))) - Decimal(repr(float(old)))
    return ('+' if d >= 0 else '') + _plain(d)


def gain(g: float) -> str:
    """A score gain (or any small float) as a signed plain decimal with all its digits.

    Args:
        g (float): the gain.

    Returns:
        str: e.g. '+0.00000000089030113'.
    """
    d = Decimal(repr(float(g)))
    return ('+' if d >= 0 else '') + _plain(d)


def score_gain(new: float, old: float, n: int) -> str:
    """(old - new) / sqrt(n), the score gained, from the exact decimal change, 17 digits.

    Args:
        new (float): the new side.
        old (float): the old side.
        n (int): the puzzle.

    Returns:
        str: e.g. '+0.00000000089030113'.
    """
    with localcontext() as ctx:
        ctx.prec = 17
        d = (Decimal(repr(float(old))) - Decimal(repr(float(new)))) / Decimal(n).sqrt()
    return ('+' if d >= 0 else '') + _plain(d)


def _plain(d: Decimal) -> str:
    """A Decimal without an exponent, keeping its digits (no padding, no rounding).

    Args:
        d (Decimal): the value.

    Returns:
        str: the fixed-point form, e.g. '0.000000006358'.
    """
    if not d.is_finite():
        return str(d)
    s = format(d, 'f')
    if '.' in s:
        s = s.rstrip('0')
        if s.endswith('.'):
            s += '0'
    return s if s not in ('-0.0', '-0') else '0.0'

