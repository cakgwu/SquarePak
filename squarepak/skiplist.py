"""skip.txt: puzzles that polish-angles and the search-* commands leave out (V2.28.5).

Some puzzles cannot get better, or are very unlikely to: perfect squares, packings proven optimal,
and trivial packings (side = the next integer above sqrt(n), the k x k grid with squares left out)
whose best-known side is that integer. Searching them wastes hours. skip.txt lists them, and
polish-angles and every search-* command skip what it lists, saying how many they skipped.

File format: one puzzle per line, or several separated by commas or spaces; a range such as
72-78; anything after # is a comment. The file is read from the folder the command runs in;
--skip-file names another, --no-skip ignores it for one run, and the environment variable
SQUAREPAK_NO_SKIP=1 ignores it for every run (the tests set it).

make-skip writes skip.txt from the portfolio, grouped and commented by status, so a trivial
packing that an import has beaten (n = 605, 762 and 1000 did in December 2026) drops off the list
when it is made again.

Imports (import-csv, recombine, pub-update and the others) do not read skip.txt: they cost almost
nothing and only ever save strict improvements, which is how those trivial packings were beaten.
"""
from __future__ import annotations

import math
import os
import re
from datetime import date
from pathlib import Path

from squarepak.geometry.core import enclosing_side
from squarepak.portfolio.store import load_portfolio

DEFAULT_FILE = 'skip.txt'
PROVEN_SMALL = range(1, 11)          # every n <= 10 is proven optimal
STATUSES = ('Perfect square (proven)', 'Trivial packing (proven)', 'Trivial packing (best known)',
            'Proven optimal')


def classify(n: int, side: float) -> str | None:
    """The settled status of a puzzle, as in the Squares in Squares spreadsheet, or None.

    Args:
        n (int): puzzle size.
        side (float): its current side.

    Returns:
        str | None: one of STATUSES, or None when the puzzle may still improve.
    """
    k = math.isqrt(n)
    ceil = k if k * k == n else k + 1
    if abs(side - ceil) < 1e-6:
        if k * k == n:
            return 'Perfect square (proven)'
        if n in PROVEN_SMALL or n in (ceil * ceil - 1, ceil * ceil - 2):
            return 'Trivial packing (proven)'
        return 'Trivial packing (best known)'
    if n in PROVEN_SMALL:
        return 'Proven optimal'
    return None


def read_skip(path: str | Path) -> set[int]:
    """Read a skip file.

    Args:
        path (str | Path): the file.

    Returns:
        set[int]: the puzzles it lists (empty if the file does not exist).

    Raises:
        ValueError: on an entry that is not a number or a range; the message gives the line.
    """
    path = Path(path)
    if not path.exists():
        return set()
    out: set[int] = set()
    for lineno, line in enumerate(path.read_text(encoding='utf-8').splitlines(), 1):
        for tok in re.split(r'[,\s]+', line.split('#', 1)[0].strip()):
            if not tok:
                continue
            m = re.fullmatch(r'(\d+)(?:-(\d+))?', tok)
            if not m:
                raise ValueError(f'{path}, line {lineno}: "{tok}" is not a puzzle number or a range such as 72-78')
            lo, hi = int(m.group(1)), int(m.group(2) or m.group(1))
            out.update(range(min(lo, hi), max(lo, hi) + 1))
    return out


def apply_skip(targets: list, args, key=None, log=print) -> list:
    """Leave out the puzzles listed in the skip file, unless --no-skip.

    Args:
        targets (list): the puzzles to process (numbers, or items whose puzzle key() gives).
        args (argparse.Namespace): skip_file and no_skip (both optional).
        key (Callable | None): gives the puzzle number of an item, or None if it has none.
            Defaults to None (the items are the numbers).
        log (Callable[[str], None]): output function. Defaults to print.

    Returns:
        list: the targets that are not skipped, in their order.
    """
    if getattr(args, 'no_skip', False) or os.environ.get('SQUAREPAK_NO_SKIP'):
        return targets
    path = getattr(args, 'skip_file', None) or DEFAULT_FILE
    skip = read_skip(path)
    if not skip:
        return targets
    num = key or (lambda t: t)
    kept = [t for t in targets if num(t) is None or num(t) not in skip]
    dropped = len(targets) - len(kept)
    if dropped:
        log(f'{path}: skipping {dropped} of {len(targets)} puzzle(s) (settled; --no-skip to include them)')
    return kept


def write_skip(port: dict, path: str | Path) -> dict[str, list[int]]:
    """Write skip.txt from the portfolio: every settled puzzle, grouped by status.

    Args:
        port (dict[int, Packing]): the portfolio; missing puzzles count as the grid (trivial).
        path (str | Path): where to write.

    Returns:
        dict[str, list[int]]: the puzzles in each status.
    """
    groups: dict[str, list[int]] = {s: [] for s in STATUSES}
    for n in range(1, 1001):
        side = enclosing_side(port[n]) if n in port else float(math.ceil(math.sqrt(n)))
        st = classify(n, side)
        if st is not None:
            groups[st].append(n)
    lines = [f'# skip.txt: puzzles polish-angles and the search-* commands leave out (made {date.today()} by make-skip)',
             '# One puzzle per line, or comma lists, or ranges such as 72-78. Imports do not read this file.', '']
    for st in STATUSES:
        lines.append(f'# {st}: {len(groups[st])}')
        lines += [str(n) for n in groups[st]]
        lines.append('')
    Path(path).write_text('\n'.join(lines), encoding='utf-8')
    return groups


def run_make_skip(args) -> None:
    """Run make-skip: write skip.txt from the portfolio and say what it holds.

    Args:
        args (argparse.Namespace): portfolio and output.

    Returns:
        None.
    """
    groups = write_skip(load_portfolio(args.portfolio), args.output)
    total = sum(len(v) for v in groups.values())
    print(f'make-skip: {total} settled puzzle(s) written to {args.output}', flush=True)
    for st, ns in groups.items():
        print(f'  {st}: {len(ns)}', flush=True)
