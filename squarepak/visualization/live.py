"""V2.15.1 live view for search-basin --watch (matplotlib window, updated each round).

Left: the current best packing (saved side).  Right: this round's best trial copy
after the GPU relax, squeezed into the smaller target box; squares that still
overlap a neighbor or the wall are shaded by overlap depth.
"""
from __future__ import annotations

import math
from pathlib import Path

import numpy as np
from matplotlib.backends.backend_agg import FigureCanvasAgg
from matplotlib.collections import PolyCollection
from matplotlib.figure import Figure
from matplotlib.patches import Rectangle

from squarepak.optimizers.basin_core import square_violation

H = 0.5


def _corners(a: np.ndarray) -> np.ndarray:
    """Corner points of many unit squares at once.

    Args:
        a (numpy.ndarray): (k, 3) array of x, y, angle (radians).

    Returns:
        numpy.ndarray: (k, 4, 2) corners.
    """
    c, s = np.cos(a[:, 2]), np.sin(a[:, 2])
    d = np.array([(-H, -H), (H, -H), (H, H), (-H, H)])
    xs = a[:, None, 0] + d[None, :, 0] * c[:, None] - d[None, :, 1] * s[:, None]
    ys = a[:, None, 1] + d[None, :, 0] * s[:, None] + d[None, :, 1] * c[:, None]
    return np.stack([xs, ys], axis=-1)


class LiveView:
    """Two-panel picture of a search: best packing so far (left) and the current trial (right).

    Shows a window (show=True) and/or saves numbered PNG frames to save_dir.

    Attributes:
        every (int): draw every this many rounds (improvements are always drawn).
        save_dir (str | None): folder for PNG frames, or None.
        frame (int): number of the next frame file.
        show (bool): whether a window is shown.
    """
    def __init__(self, every: int = 1, save_dir: str | None = None, title: str = 'SquarePak search-basin',
                 show: bool = True):
        """Create the figure.

        With show=False (V2.21.1) no window is opened: frames are drawn off-screen and only
        saved to save_dir, so it works without a display and does not slow the search.

        Args:
            every (int): draw every this many rounds, >= 1. Defaults to 1.
            save_dir (str | None): folder for PNG frames, or None. Defaults to None.
            title (str): window title. Defaults to "SquarePak search-basin".
            show (bool): open a window. Defaults to True.
        """
        self.PC, self.Rect, self.show = PolyCollection, Rectangle, show
        self.every, self.save_dir, self.frame = max(1, every), save_dir, 0
        if show:
            # Lazy import: pyplot picks a GUI backend; only a live window needs it.
            import matplotlib.pyplot as plt
            self.plt = plt
            plt.ion()
            self.fig, self.ax = plt.subplots(1, 2, figsize=(13, 6.8))
            self.fig.canvas.manager.set_window_title(title)
        else:
            self.plt = None
            self.fig = Figure(figsize=(13, 6.8))
            FigureCanvasAgg(self.fig)
            self.ax = self.fig.subplots(1, 2)
        self.history: list[float] = []

    def set_save_dir(self, path) -> None:
        """Save the following frames in this folder, numbered from 0 again.

        Args:
            path (str | Path | None): the folder, or None to stop saving.

        Returns:
            None.
        """
        self.save_dir, self.frame = (str(path) if path else None), 0

    def _panel(self, ax, a, L, title, color_overlap, highlight=None):
        """Draw one packing into one panel, with its enclosing square.

        Args:
            ax (matplotlib.axes.Axes): the panel.
            a (numpy.ndarray): (n, 3) array of x, y, angle.
            L (float): box side to draw (and to measure overlaps against).
            title (str): panel title.
            color_overlap (bool): shade squares by overlap depth (red) and add a count to the title.
            highlight (Iterable[int] | None): square indices to draw in a highlight color.
                Defaults to None.

        Returns:
            None.
        """
        ax.clear()
        a = np.asarray(a, float)
        polys = _corners(a)
        if color_overlap:
            v = square_violation(a, L)
            scale = max(v.max(), 1e-9)
            faces = [(0.89, 0.29, 0.29, 0.25 + 0.75 * min(1.0, vi / scale)) if vi > 1e-7
                     else (0.42, 0.65, 0.85, 0.85) for vi in v]
            bad = int((v > 1e-7).sum())
            title += f'\n{bad} of {len(a)} squares still overlapping (max depth {v.max():.2e})'
        else:
            faces = [(0.11, 0.62, 0.46, 0.8)] * len(a)
        if highlight is not None:
            faces = list(faces)
            for i in np.atleast_1d(highlight):
                faces[int(i)] = (1.0, 0.6, 0.0, 0.95)          # the square being worked in: orange
        ax.add_collection(self.PC(polys, facecolors=faces, edgecolors='#19324d', linewidths=0.4))
        if highlight is not None:
            hp = polys[np.atleast_1d(highlight).astype(int)]
            ax.add_collection(self.PC(hp, facecolors='none', edgecolors='black', linewidths=1.8))
        ax.add_patch(self.Rect((0, 0), L, L, fill=False, edgecolor='black', linewidth=1.4))
        pad = 0.03 * L + 0.3
        ax.set_xlim(-pad, L + pad); ax.set_ylim(-pad, L + pad)
        ax.set_aspect('equal'); ax.axis('off')
        ax.set_title(title, fontsize=10)

    def update(self, n, rnd, best_a, best_L, trial_a, L_try, move, delta, improved=False, note=None,
               highlight=None, left_title=None, heading=None, force=False):
        """Redraw both panels for one search round (skipped unless due, improved or forced).

        Args:
            n (int): puzzle size.
            rnd (int): round or generation number.
            best_a (numpy.ndarray): best packing so far, (n, 3).
            best_L (float): its side.
            trial_a (numpy.ndarray | None): current trial packing, or None to leave the right panel.
            L_try (float): box side of the trial.
            move (str): description of the move being tried.
            delta (str): how far below the best side the trial box is, as text.
            improved (bool): this round improved the best (always drawn). Defaults to False.
            note (str | None): right panel title instead of the default. Defaults to None.
            highlight (Iterable[int] | None): squares to highlight in the trial. Defaults to None.
            left_title (str | None): left panel title instead of the default. Defaults to None.
            heading (str | None): figure heading instead of the default. Defaults to None.
            force (bool): draw even if the round is not due. Defaults to False.

        Returns:
            None. Saves a frame to save_dir if set.
        """
        if rnd % self.every and not improved and not force:
            return
        b = np.asarray(best_a, float).copy()
        ext = H * (np.abs(np.cos(b[:, 2])) + np.abs(np.sin(b[:, 2])))
        b[:, 0] -= (b[:, 0] - ext).min(); b[:, 1] -= (b[:, 1] - ext).min()
        self._panel(self.ax[0], b, best_L,
                    left_title or f'n={n}  best side {best_L:.9f}  (score term {best_L / math.sqrt(n) - 1:.6f})',
                    False)
        if trial_a is not None:
            self._panel(self.ax[1], trial_a, L_try,
                        note or f'round {rnd}: trial at side {L_try:.6f} (best - {delta})\nmoves: {move}', True,
                        highlight=highlight)
        self.fig.suptitle(heading or ('Improved!' if improved else
                                      'Searching...  (left: saved best, right: current trial)'),
                          color='green' if improved else 'black')
        if self.show:
            self.fig.canvas.draw_idle()
            self.plt.pause(0.001)
        if self.save_dir:
            Path(self.save_dir).mkdir(parents=True, exist_ok=True)
            self.fig.savefig(f'{self.save_dir}/n{n}_{self.frame:05d}.png', dpi=90)
            self.frame += 1

    def hold(self):
        """Keep the window open until the user closes it (no-op when show is False).

        Returns:
            None.
        """
        if not self.show:
            return
        self.plt.ioff()
        self.plt.show()
