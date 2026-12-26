"""V2.28.8: import-yaml reads jlevy's exact-algebraic witnesses (scalar kind algebraic-number-field)."""
import math

from squarepak.importers.txt_import import (
    _field_generator,
    import_yaml,
    parse_yaml_witness,
)
from squarepak.validation.checks import validate

# n = 5 in Q(sqrt 2): four upright corner squares and one at 45 degrees; side 2 + sqrt(2)/2.
WITNESS = """\
witness:
  n: 5
  representation: center-basis
  square_size: '1'
  coordinates: {angle_unit: not-applicable, axes: x-right-y-up, origin: lower-left}
  scalar:
    kind: algebraic-number-field
    minimal_polynomial: ['1', '0', '-2']
    isolating_interval: ['1', '2']
  side: ['2', '1/2']
  squares:
  - {id: 1, center: ['1/2', '1/2'], basis: [['1', '0'], ['0', '0']]}
  - {id: 2, center: [['3/2', '1/2'], '1/2'], basis: ['1', '0']}
  - {id: 3, center: ['1/2', ['3/2', '1/2']], basis: ['1', '0']}
  - {id: 4, center: [['3/2', '1/2'], ['3/2', '1/2']], basis: ['1', '0']}
  - {id: 5, center: [['1', '1/4'], ['1', '1/4']], basis: [['0', '1/2'], ['0', '1/2']]}
"""


def test_generator_is_the_root_in_the_interval():
    a = _field_generator({'minimal_polynomial': ['1', '0', '-2'], 'isolating_interval': ['1', '2']})
    assert abs(float(a) - math.sqrt(2)) < 1e-15
    b = _field_generator({'minimal_polynomial': ['11', '12', '3'], 'isolating_interval': ['-1/2', '-1/4']})
    assert abs(float(b) - (-12 + math.sqrt(12)) / 22) < 1e-15     # 11x^2 + 12x + 3, leading first


def test_parse_algebraic_witness(tmp_path):
    f = tmp_path / 'n-005.yaml'
    f.write_text(WITNESS, encoding='utf-8')
    n, side, rows = parse_yaml_witness(f)
    assert n == 5 and abs(side - (2 + math.sqrt(2) / 2)) < 1e-15
    assert abs(rows[1][0] - (1.5 + math.sqrt(2) / 2)) < 1e-15
    assert abs(rows[4][2] - math.pi / 4) < 1e-15                    # basis (sqrt2/2, sqrt2/2)
    assert all(abs(r[2]) < 1e-15 for r in rows[:4])


def test_import_algebraic_witness_tight_gap(tmp_path):
    f = tmp_path / 'n-005.yaml'
    f.write_text(WITNESS, encoding='utf-8')
    n, packing, status = import_yaml(f, gap=1e-13)
    assert status == 'ok' and n == 5
    v = validate(packing, tolerance=0.0)
    assert v.valid and abs(v.side - (2 + math.sqrt(2) / 2)) < 1e-11
