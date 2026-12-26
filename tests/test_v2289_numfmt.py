"""V2.28.9: importers print sides and gains with every significant digit, no exponents."""
from squarepak import numfmt


def test_side_is_round_trip():
    assert numfmt.side(7.690355943646) == '7.690355943646'
    assert numfmt.side(8.0) == '8.0'
    assert float(numfmt.side(3.877083592609512)) == 3.877083592609512


def test_change_is_exact_decimal():
    assert numfmt.change(7.690355937288, 7.690355943646) == '-0.000000006358'
    assert numfmt.change(2.0, 2.0) == '+0.0'


def test_gains_have_no_exponent():
    g = numfmt.score_gain(7.690355937288, 7.690355943646, 51)
    assert g.startswith('+0.00000000089') and 'e' not in g.lower()
    assert numfmt.gain(2.117e-4) == '+0.0002117'
    assert numfmt.gain(7e-9) == '+0.000000007'
