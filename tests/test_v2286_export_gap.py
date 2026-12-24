"""Tests for V2.28.6: export adds no safety gap by default (certify --fix dilates only what needs it)."""
import csv

from squarepak.cli import build_parser
from squarepak.geometry.core import enclosing_side
from squarepak.importers.csv_import import parse_csv
from squarepak.packing.grid import grid
from squarepak.submission import export_csv


def test_export_keeps_exact_sides_by_default(tmp_path):
    """A grid exported with the default keeps its exact side (8.0 for n = 56, not 8.0000000008).

    Args:
        tmp_path (pathlib.Path): pytest's temporary folder for portfolios and output files.
    """
    out = tmp_path / 'sub.csv'
    export_csv({56: grid(56), 5: grid(5)}, str(out))
    assert enclosing_side(parse_csv(str(out))[56]) == 8.0
    rows = list(csv.DictReader(out.open()))
    assert rows[0]['x'] in ('0.5', '0.50000000000000000')


def test_safety_gap_still_available(tmp_path):
    """--safety-gap 1e-10 gives the old behavior, and the CLI default is 0.

    Args:
        tmp_path (pathlib.Path): pytest's temporary folder for portfolios and output files.
    """
    out = tmp_path / 'sub.csv'
    export_csv({56: grid(56)}, str(out), safety_gap=1e-10)
    assert abs(enclosing_side(parse_csv(str(out))[56]) - (8.0 + 7e-10)) < 1e-14     # centers spread, squares not
    assert build_parser().parse_args(['export']).safety_gap == 0.0
