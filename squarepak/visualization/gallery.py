"""V2.23 gallery: one picture per puzzle of your saved packings (or of any submission CSV).

Each image shows the packing in its box, upright squares in green and tilted squares
coloured by their angle, with the facts that matter in the title: n, the side s to 16
significant digits, the score term s/sqrt(n) - 1, the wasted area s^2 - n, the number
of tilted squares, the longest line of upright squares, and whether the side is the
plain grid. A table (gallery.csv) and a browsable page (index.html, thumbnails linking
to the full images) go in the same folder.
"""
from __future__ import annotations

import csv
import html
import math
import time
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import numpy as np

QUARTER = math.pi / 2


def _arrays(source: str | None, portfolio: str, ns):
    """Load packings as arrays (x, y, angle in radians) from a submission CSV or the portfolio.

    Args:
        source (str | None): submission CSV, or None to use the portfolio.
        portfolio (str): portfolio folder (missing n fall back to the grid).
        ns (set[int]): puzzles wanted.

    Returns:
        dict[int, numpy.ndarray]: n -> (n, 3) array.
    """
    out = {}
    if source:
        from squarepak.importers.csv_import import read_rows
        for n, rows in read_rows(source).items():
            if n in ns and rows:
                out[n] = np.asarray(rows, float)
    else:
        from squarepak.optimizers.squeeze import to_arrays
        from squarepak.portfolio.store import load_portfolio
        from squarepak.packing.grid import grid
        port = load_portfolio(portfolio)
        for n in ns:
            out[n] = to_arrays(port[n] if n in port else grid(n))
    return out


def facts(n: int, a: np.ndarray) -> dict:
    """Measure one packing for gallery.csv.

    Args:
        n (int): puzzle size.
        a (numpy.ndarray): (n, 3) array of x, y, angle (radians).

    Returns:
        dict: n, side, score_term, sqrt_n, waste (side^2 - n), tilted (squares turned
            > 0.001 degrees), slight (0.001-1 degrees), clear (> 1 degree), upright_line
            (longest line of upright squares) and line_dir (its direction), at_grid (side
            is the plain grid side), karakus (Karakus lower bound), frac (fractional part
            of the side), and the bounding-box origin x0, y0.
    """
    from squarepak.optimizers.insert import karakus_bound, line_block
    c, s_ = np.cos(a[:, 2]), np.sin(a[:, 2])
    e = 0.5 * (np.abs(c) + np.abs(s_))
    x0, x1 = (a[:, 0] - e).min(), (a[:, 0] + e).max()
    y0, y1 = (a[:, 1] - e).min(), (a[:, 1] + e).max()
    side = max(x1 - x0, y1 - y0)
    t = a[:, 2] % QUARTER
    tilt = np.minimum(t, QUARTER - t)
    deg = np.degrees(tilt)
    tilted = int((deg > 1e-3).sum())
    slight = int(((deg > 1e-3) & (deg <= 1.0)).sum())
    d, k, _ = line_block(a)
    m = math.ceil(math.sqrt(n) - 1e-12)
    return dict(n=n, side=side, score_term=side / math.sqrt(n) - 1, sqrt_n=math.sqrt(n), waste=side * side - n,
                tilted=tilted, slight=slight, clear=tilted - slight, upright_line=k, line_dir=d, at_grid=side >= m - 1e-7,
                karakus=karakus_bound(n), frac=side % 1, x0=x0, y0=y0)


def render(job) -> dict:
    """Draw one packing to a PNG (no window): green upright, blue slightly turned, plasma tilted.

    Args:
        job (tuple): (n: int, a: numpy.ndarray (n, 3), png_path: str, dpi: int).

    Returns:
        dict: the packing's facts (see facts) plus image (the PNG file name).
    """
    n, a, png_path, dpi = job
    import matplotlib
    matplotlib.use('Agg')
    from matplotlib.backends.backend_agg import FigureCanvasAgg
    from matplotlib.collections import PolyCollection
    from matplotlib.figure import Figure
    from matplotlib.patches import Rectangle
    from matplotlib import colormaps
    f = facts(n, a)
    b = a.copy()
    b[:, 0] -= f['x0']
    b[:, 1] -= f['y0']
    L = f['side']
    c, s_ = np.cos(b[:, 2]), np.sin(b[:, 2])
    corners = np.array([[-.5, -.5], [.5, -.5], [.5, .5], [-.5, .5]])
    polys = np.stack([b[:, None, :2] + np.stack([corners[:, 0][None] * c[:, None] - corners[:, 1][None] * s_[:, None],
                                                 corners[:, 0][None] * s_[:, None] + corners[:, 1][None] * c[:, None]],
                                                axis=-1)], axis=0)[0]
    t = b[:, 2] % QUARTER
    tilt = np.degrees(np.minimum(t, QUARTER - t))                       # 0 .. 45 degrees
    cmap, blues = colormaps['plasma'], colormaps['Blues']

    def face(g):
        """Fill colour for a square turned g degrees from upright.

        Args:
            g (float): tilt in degrees, 0 ... 45.

        Returns:
            tuple[float, float, float, float]: RGBA colour.
        """
        if g <= 1e-3:
            return (0.29, 0.70, 0.56, 1.0)                               # upright: green
        if g <= 1.0:                                                     # slightly turned: light to mid blue
            return blues(0.25 + 0.45 * (math.log10(g) + 3) / 3)
        return cmap(0.25 + 0.65 * (g - 1) / 44.0)                        # clearly tilted: purple to yellow
    faces = [face(g) for g in tilt]
    fig = Figure(figsize=(6.4, 7.2))
    FigureCanvasAgg(fig)
    ax = fig.add_axes([0.06, 0.03, 0.88, 0.76])
    ax.add_collection(PolyCollection(polys, facecolors=faces, edgecolors='#19324d',
                                     linewidths=0.5 if n < 200 else 0.3))
    ax.add_patch(Rectangle((0, 0), L, L, fill=False, edgecolor='black', linewidth=1.2))
    pad = 0.02 * L
    ax.set_xlim(-pad, L + pad)
    ax.set_ylim(-pad, L + pad)
    ax.set_aspect('equal')
    ax.axis('off')
    line = f'{f["upright_line"]} upright on one {f["line_dir"]} line' if f['upright_line'] else 'no upright line'
    fig.suptitle(f'n = {n}    s = {L:.16g}\n'
                 f'score term s/√n − 1 = {f["score_term"]:.10f}    wasted area s² − n = {f["waste"]:.4f}\n'
                 f'green: upright ({n - f["tilted"]})   blue: turned 0.001°–1° ({f["slight"]})   '
                 f'purple→yellow: tilted 1°–45° ({f["clear"]})\n{line}'
                 + ('    AT THE GRID' if f['at_grid'] else ''), fontsize=9)
    fig.savefig(png_path, dpi=dpi)
    return f


def run(args) -> None:
    """Run gallery: one image per puzzle, gallery.csv with the facts, and index.html.

    Args:
        args (argparse.Namespace): n (puzzle list or ranges), input (submission CSV or None
            for the portfolio), portfolio (folder), output_dir (folder), dpi (int) and
            workers (int, drawing processes).

    Returns:
        None. Writes the images, gallery.csv and index.html to output_dir.
    """
    from squarepak.optimizers.insert import parse_bands
    ns = [n for n in parse_bands(args.n) if 1 <= n <= 1000]
    t0 = time.time()
    arrays = _arrays(args.input, args.portfolio, set(ns))
    out = Path(args.output_dir)
    out.mkdir(parents=True, exist_ok=True)
    jobs = [(n, arrays[n], str(out / f'n{n:04d}.png'), args.dpi) for n in ns if n in arrays]
    missing = [n for n in ns if n not in arrays]
    src = args.input or f'the portfolio {args.portfolio}'
    print(f'gallery: drawing {len(jobs)} packing(s) from {src} into {out} with {args.workers} worker(s)'
          + (f'; {len(missing)} missing: {missing[:10]}' if missing else ''), flush=True)
    rows = []
    if args.workers > 1 and len(jobs) > 1:
        with ProcessPoolExecutor(max_workers=args.workers) as pool:
            for k, f in enumerate(pool.map(render, jobs, chunksize=8), 1):
                rows.append(f)
                if k % 100 == 0:
                    print(f'  {k}/{len(jobs)} drawn', flush=True)
    else:
        rows = [render(j) for j in jobs]
    rows.sort(key=lambda r: r['n'])
    with (out / 'gallery.csv').open('w', newline='', encoding='utf-8') as fh:
        w = csv.writer(fh)
        w.writerow(['n', 'side', 'score_term', 'sqrt_n', 'wasted_area', 'tilted_squares', 'slightly_turned_0.001-1deg',
                    'tilted_over_1deg', 'longest_upright_line',
                    'at_grid', 'karakus_bound', 'side_fraction', 'image'])
        for r in rows:
            w.writerow([r['n'], f'{r["side"]:.16g}', f'{r["score_term"]:.12f}', f'{r["sqrt_n"]:.12f}',
                        f'{r["waste"]:.6f}', r['tilted'], r['slight'], r['clear'], r['upright_line'], 'yes' if r['at_grid'] else 'no',
                        f'{r["karakus"]:.9f}', f'{r["frac"]:.9f}', f'n{r["n"]:04d}.png'])
    total = sum(r['score_term'] for r in rows)
    cards = '\n'.join(
        f'<a class="c{" g" if r["at_grid"] else ""}" href="n{r["n"]:04d}.png" title="n={r["n"]} s={r["side"]:.16g}">'
        f'<img loading="lazy" src="n{r["n"]:04d}.png" alt="n={r["n"]}"><span>n={r["n"]}<br>s={r["side"]:.9f}<br>'
        f'{r["clear"]} tilted, {r["slight"]} turned</span></a>' for r in rows)
    (out / 'index.html').write_text(f'''<!DOCTYPE html><html><head><meta charset="utf-8">
<title>SquarePak gallery</title><style>
body{{font-family:system-ui,sans-serif;margin:16px;background:#fafafa;color:#222}}
.grid{{display:grid;grid-template-columns:repeat(auto-fill,minmax(150px,1fr));gap:8px}}
.c{{display:block;background:#fff;border:1px solid #ddd;border-radius:6px;padding:4px;text-decoration:none;color:#222;font-size:12px}}
.c img{{width:100%;display:block}} .c.g{{border-color:#c9a227}} .c span{{display:block;padding:2px 4px}}
</style></head><body>
<h1>SquarePak gallery</h1>
<p>{len(rows)} packings from {html.escape(str(src))}; total of the score terms over these puzzles: {total:.10f}.
Green: upright squares; blue: turned 0.001° to 1°; purple to yellow: tilted 1° to 45°. A gold frame marks a side at the plain grid.
Data: <a href="gallery.csv">gallery.csv</a>.</p>
<div class="grid">
{cards}
</div></body></html>
''', encoding='utf-8')
    print(f'gallery done: {len(rows)} image(s), gallery.csv and index.html in {out} ({time.time() - t0:.0f}s); '
          f'total score over these puzzles {total:.10f}', flush=True)
