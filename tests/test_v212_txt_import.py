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
