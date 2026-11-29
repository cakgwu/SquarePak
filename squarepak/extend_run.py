"""CLI driver for V2.11 search-extend. Dry run unless --apply."""
from __future__ import annotations

import math

from squarepak.geometry.core import enclosing_side
from squarepak.packing.grid import grid
from squarepak.packing.lextend import best_extensions
from squarepak.optimizers.squeeze import monotone_fill
from squarepak.portfolio.store import load_portfolio, save_best
from squarepak.validation.checks import validate


def run(args) -> None:
    """Run search-extend: L-extension of family cores, then monotone fill, over all puzzles.

    Builds larger packings from smaller ones (adding an L-shaped strip of upright squares,
    see squarepak.packing.lextend), then lets every n take the best packing of any larger n
    with squares removed (monotone_fill). Prints each gain; saves only with --apply.

    Args:
        args (argparse.Namespace): parsed search-extend options: portfolio (folder),
            rounds (int, extension passes), apply (bool, save improvements) and verbose
            (bool, print every change, not only gains above 1e-4).

    Returns:
        None. Results are printed and, with --apply, saved to the portfolio.
    """
    stored = load_portfolio(args.portfolio)
    port = {n: stored.get(n, grid(n)) for n in range(1, 1001)}
    before = {n: enclosing_side(p) for n, p in port.items()}
    total0 = sum(before[n] / math.sqrt(n) - 1 for n in before)
    print(f'Portfolio score {total0:.9f} (local estimate)', flush=True)
    ext = best_extensions(port, rounds=args.rounds, verbose=True)
    port.update(ext)
    mono = monotone_fill(port)
    port.update(mono)
    changed = sorted(set(ext) | set(mono))
    gain = 0.0
    saved = 0
    for n in changed:
        p = port[n]
        if not validate(p, tolerance=0.0).valid:
            continue
        new = enclosing_side(p)
        if new >= before[n] - 1e-12:
            continue
        g = (before[n] - new) / math.sqrt(n)
        gain += g
        if args.apply:
            saved += bool(save_best(p, args.portfolio))
        if args.verbose or g > 1e-4:
            print(f'n={n}: {before[n]:.9f} -> {new:.9f} (+{g:.6f}) via {p.source.split("|")[0]}', flush=True)
    print(f'L-extension: {len(ext)} direct, {len(mono)} via monotone fill; '
          f'gain {gain:.6f}; new score estimate {total0 - gain:.9f}; saved={saved} '
          f'({"applied" if args.apply else "dry run, add --apply to save"})', flush=True)
