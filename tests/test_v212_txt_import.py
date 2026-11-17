import math
from squarepak.importers.txt_import import import_txt, parse_txt
from squarepak.validation.checks import validate


def test_import_txt_five(tmp_path):
    s = 2 + math.sqrt(2) / 2
    lines = ['# n = 5', f'# s = {s!r}', '# x y theta(rad)',
             '0.5 0.5 0', f'{s - .5!r} 0.5 1.5707963267948966', f'0.5 {s - .5!r} 0',
             f'{s - .5!r} {s - .5!r} 0', f'{s / 2!r} {s / 2!r} 0.7853981633974483']
    f = tmp_path / 'n5.txt'
    f.write_text('\n'.join(lines) + '\n', encoding='utf-8')
    n, hdr, rows = parse_txt(f)
    assert n == 5 and len(rows) == 5 and abs(hdr - s) < 1e-15
    n, pk, msg = import_txt(f)
    assert msg == 'ok' and pk.n == 5
    v = validate(pk, tolerance=0.)
    assert v.valid and abs(v.side - s) < 1e-7


def test_import_txt_count_mismatch(tmp_path):
    f = tmp_path / 'n3.txt'
    f.write_text('# n = 3\n0.5 0.5 0\n1.5 0.5 0\n', encoding='utf-8')
    n, pk, msg = import_txt(f)
    assert pk is None and 'header says 3' in msg


def test_import_cert_exact_rationals(tmp_path):
    from squarepak.importers.txt_import import import_cert, parse_cert
    # 5 squares: four corners plus a centre square rotated 45 deg (t = tan(pi/8)).
    # Side 2 + sqrt(2)/2 approximated from above by a rational.
    side = '2707106781187/1000000000000'
    s = 2.707106781187
    t = '4142135623730951/10000000000000000'          # tan(22.5 deg), slightly under
    c = '1353553390593/1000000000000'
    hi = '2207106781187/1000000000000'
    rows = ['1/2 1/2 0', f'{hi} 1/2 0', f'1/2 {hi} 0', f'{hi} {hi} 0', f'{c} {c} {t}']
    f = tmp_path / 'n5.cert'
    f.write_text('# Exact rational unit-square witness: x y t=tan(theta/2)\n'
                 f'5 {side}\n' + '\n'.join(rows) + '\n', encoding='utf-8')
    n, hdr, parsed = parse_cert(f)
    assert n == 5 and abs(hdr - s) < 1e-12
    assert abs(parsed[4][2] - math.pi / 4) < 1e-9
    n, pk, msg = import_cert(f)
    v = validate(pk, tolerance=0.)
    assert v.valid and abs(v.side - s) < 1e-7


def test_cert_count_mismatch(tmp_path):
    import pytest
    from squarepak.importers.txt_import import parse_cert
    f = tmp_path / 'n3.cert'
    f.write_text('3 2\n1/2 1/2 0\n3/2 1/2 0\n', encoding='utf-8')
    with pytest.raises(ValueError):
        parse_cert(f)


def test_import_yaml_corners_and_center(tmp_path):
    from squarepak.importers.txt_import import import_yaml
    s = 2 + math.sqrt(2) / 2
    h = math.sqrt(2) / 2
    c = s / 2
    def sq(x, y):
        return {'corners': [[str(x), str(y)], [str(x + 1), str(y)], [str(x + 1), str(y + 1)], [str(x), str(y + 1)]]}
    import yaml
    doc = {'witness': {'n': 5, 'side': repr(s), 'square_size': '1', 'representation': 'mixed',
                       'coordinates': {'angle_unit': 'radians'},
                       'squares': [sq(0, 0), sq(s - 1, 0), sq(0, s - 1), sq(s - 1, s - 1),
                                   {'center': [repr(c), repr(c)], 'angle': repr(math.pi / 4)}]}}
    f = tmp_path / 'n-005.yaml'
    f.write_text(yaml.safe_dump(doc), encoding='utf-8')
    n, pk, msg = import_yaml(f)
    v = validate(pk, tolerance=0.)
    assert n == 5 and msg == 'ok' and v.valid and abs(v.side - s) < 1e-7
