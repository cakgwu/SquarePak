"""Tests for V2.10 import of Ellsworth catalog SVGs."""
import math

from squarepak.importers.svg_import import (
    _unit_cells_general,
    import_svg,
    parse_transform,
)
from squarepak.validation.checks import validate

SVG5 = '''<?xml version="1.0" encoding="UTF-8"?>
<!-- comment with M9,9 V9 noise -->
<!DOCTYPE svg PUBLIC "-//W3C//DTD SVG 1.1//EN" "x" [
    <!ENTITY s "2.70710678118654752440084436210">
]>
<svg xmlns="http://www.w3.org/2000/svg" xmlns:xlink="http://www.w3.org/1999/xlink" viewBox="0 0 &s; &s;" style="fill:#B2B2B2; stroke:black" id="svg">
    <defs><rect width="&s;" height="&s;" id="outer"/></defs>
    <use xlink:href="#outer" style="fill:white; stroke:none"/>
    <g id="one"><rect style="stroke:none" width="1" height="1"/><path style="fill:none" d="M1,0 V1 H0"/></g>
    <use xlink:href="#one" transform="translate(&s;    ) scale(-1  1)"/>
    <use xlink:href="#one" transform="translate(0   &s;) scale( 1 -1)"/>
    <use xlink:href="#one" transform="translate(&s; &s;) scale(-1 -1)"/>
    <rect width="1" height="1" transform="translate(1 1) rotate(45) translate(0 -.5)"/>
    <use xlink:href="#outer" style="fill:none"/>
</svg>'''


def test_import_square5(tmp_path):
    """square-5.svg imports as the valid n = 5 record.

    Args:
        tmp_path (pathlib.Path): pytest's temporary folder for portfolios and output files.
    """
    f = tmp_path / 'square-5.svg'
    f.write_text(SVG5, encoding='utf-8')
    r = import_svg(f)
    assert r.n == 5 and r.packing is not None and r.packing.n == 5
    v = validate(r.packing, tolerance=0.0)
    assert v.valid
    assert abs(v.side - (2 + math.sqrt(2) / 2)) < 1e-8


def test_general_split_detects_thin_offset():
    """A polygon of two cells offset by 0.0008 splits into two unit cells."""
    v9 = 0.0008
    polys = [[(0, 0), (0, 1), (1, 1), (1, 1 + v9), (2, 1 + v9), (2, v9), (1, v9), (1, 0)]]
    cells = sorted(_unit_cells_general(polys))
    assert len(cells) == 2
    assert cells[0] == (0, 0)
    assert abs(cells[1][0] - 1) < 1e-12 and abs(cells[1][1] - v9) < 1e-12


def test_transform_rotate_and_scale():
    """parse_transform combines translate, rotate and scale."""
    a, b, c, d, e, f = parse_transform('translate(2 3) rotate(90) scale(-1)')
    assert abs(a) < 1e-12 and abs(b + 1) < 1e-12 and abs(c - 1) < 1e-12 and abs(d) < 1e-12
    assert (e, f) == (2, 3)
