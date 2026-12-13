"""Tests for V2.27 search-soft: the rounded-square energy, the starts and the soft-to-rigid rounds.

TensorFlow is not needed: FDRelaxer below relaxes with the same NumPy energy and gradients taken
by central differences, which is slow but exact enough for n = 5.
"""
import math
import subprocess
import sys
import types

import numpy as np
import pytest
from scipy.spatial import cKDTree

from squarepak.geometry.core import enclosing_side
from squarepak.optimizers import soft
from squarepak.optimizers.basin_core import (
    NumpyOps,
    batched_energy,
    padded_pairs,
    soft_energy,
)
from squarepak.optimizers.insert import Workers
from squarepak.packing.grid import grid
from squarepak.portfolio.store import load_portfolio, save_best
from squarepak.validation.checks import validate


class FDRelaxer:
    """Relaxer stand-in: Adam on soft_energy with central-difference gradients, all copies at once."""

    def relax(self, Zs, L, h0, steps=300, lr0=0.02, lr_min=1e-6, round_r=0.0, **kw):
        """Relax every copy, as basin_tf.Relaxer.relax does on the GPU.

        Args:
            Zs (numpy.ndarray): (B, n, 3) copies.
            L (float | numpy.ndarray): box side, one or one per copy.
            h0 (float): half width of the shapes.
            steps (int): Adam steps. Defaults to 300.
            lr0 (float): learning rate at the start. Defaults to 0.02.
            lr_min (float): learning rate at the end. Defaults to 1e-6.
            round_r (float): corner radius. Defaults to 0.0.
            **kw: other relaxer settings, ignored.

        Returns:
            tuple[numpy.ndarray, numpy.ndarray]: the relaxed copies and their energies.
        """
        Z = np.array(Zs, float)
        B, n, _ = Z.shape
        Lv = np.broadcast_to(np.asarray(L, float), (B,)).copy()
        m, v = np.zeros_like(Z), np.zeros_like(Z)
        K, h = 3 * n, 1e-7
        idx = np.arange(K)
        for k in range(steps):
            P = np.repeat(Z[:, None], 2 * K, axis=1)
            P[:, idx, idx // 3, idx % 3] += h
            P[:, K + idx, idx // 3, idx % 3] -= h
            e = self.energy(P.reshape(-1, n, 3), np.repeat(Lv, 2 * K), h0, round_r).reshape(B, 2 * K)
            g = ((e[:, :K] - e[:, K:]) / (2 * h)).reshape(B, n, 3)
            lr = lr_min + 0.5 * (lr0 - lr_min) * (1 + math.cos(math.pi * k / steps))
            m = 0.9 * m + 0.1 * g
            v = 0.999 * v + 0.001 * g * g
            Z = Z - lr * (m / (1 - 0.9 ** (k + 1))) / (np.sqrt(v / (1 - 0.999 ** (k + 1))) + 1e-12)
        return Z, self.energy(Z, Lv, h0, round_r)

    @staticmethod
    def energy(Z, L, h0, r):
        """soft_energy of a batch.

        Args:
            Z (numpy.ndarray): (B, n, 3) copies.
            L (numpy.ndarray): (B,) box sides.
            h0 (float): half width of the shapes.
            r (float): corner radius.

        Returns:
            numpy.ndarray: (B,) energies.
        """
        pi, pj, mask, _ = padded_pairs(Z, radius=2.2)
        return soft_energy(NumpyOps, Z, pi, pj, mask, L, h0 - r, r)


def _pair(a, b, hc, r):
    """soft_energy of two shapes in a large box.

    Args:
        a (tuple[float, float, float]): first shape (x, y, angle).
        b (tuple[float, float, float]): second shape (x, y, angle).
        hc (float): half side of the inner squares.
        r (float): corner radius.

    Returns:
        float: the energy.
    """
    Z = np.array([[a, b]], float)
    return float(soft_energy(NumpyOps, Z, np.array([[0]]), np.array([[1]]), np.array([[1.0]]),
                             np.array([20.0]), hc, r)[0])


def _args(**kw):
    """search-soft settings for a small, fast run.

    Args:
        **kw: settings that replace the defaults.

    Returns:
        types.SimpleNamespace: the settings, as argparse would give them.
    """
    a = dict(minutes=0.15, batch=8, stages='0,0.35,0.75,1', steps=200, lr_start=0.02, lr_end=1e-6, hex=0.5,
             start_below=2e-4, finish=4, job_limit=60, log_every=1, frames_every=1, lp_turn_seconds=0,
             workers=2, seed=0, precision=64, frames=None, apply=True)
    a.update(kw)
    return types.SimpleNamespace(**a)


def test_squares_and_disks_are_the_limits():
    """At r = 0 the energy is the square energy; at hc = 0 it is the disk energy."""
    rng = np.random.default_rng(0)
    Z = np.stack([np.column_stack([rng.uniform(.6, 3, 8), rng.uniform(.6, 3, 8), rng.uniform(-1, 1, 8)])
                  for _ in range(4)])
    pi, pj, mask, _ = padded_pairs(Z)
    L = np.full(4, 3.6)
    assert np.allclose(soft_energy(NumpyOps, Z, pi, pj, mask, L, 0.5, 0.0), batched_energy(NumpyOps, Z, pi, pj, mask, L, 0.5))
    disks = []
    for a in Z:
        e = 0.0
        for i in range(8):
            for j in range(i + 1, 8):
                e += max(0.0, 1 - math.hypot(*(a[i, :2] - a[j, :2]))) ** 2
            for w in (0.5 - a[i, 0], a[i, 0] - 3.1, 0.5 - a[i, 1], a[i, 1] - 3.1):
                e += max(0.0, w) ** 2
        disks.append(e)
    assert np.allclose(soft_energy(NumpyOps, Z, pi, pj, mask, L, 0.0, 0.5), disks)


def test_overlap_matches_a_brute_force_distance():
    """Overlap and penetration agree with the distance between densely sampled inner squares."""
    rng = np.random.default_rng(3)

    def outline(x, y, t, hc, k=400):
        """Points on the boundary of an inner square.

        Args:
            x (float): center x.
            y (float): center y.
            t (float): angle.
            hc (float): half side.
            k (int): points per edge. Defaults to 400.

        Returns:
            numpy.ndarray: (4k, 2) points.
        """
        s, e = np.linspace(-hc, hc, k), np.full(k, hc)
        pts = np.concatenate([np.c_[s, e], np.c_[s, -e], np.c_[e, s], np.c_[-e, s]])
        c, sn = math.cos(t), math.sin(t)
        return pts @ np.array([[c, -sn], [sn, c]]).T + [x, y]

    def inside(p, x, y, t, hc):
        """Which points lie strictly inside an inner square.

        Args:
            p (numpy.ndarray): (k, 2) points.
            x (float): center x.
            y (float): center y.
            t (float): angle.
            hc (float): half side.

        Returns:
            numpy.ndarray: (k,) booleans.
        """
        d = p - [x, y]
        c, sn = math.cos(t), math.sin(t)
        return (np.abs(d[:, 0] * c + d[:, 1] * sn) < hc) & (np.abs(d[:, 1] * c - d[:, 0] * sn) < hc)

    for _ in range(400):
        b = float(rng.choice([0.35, 0.75, 0.9, 1.0]))
        hc, r = 0.5 * b, 0.5 * (1 - b)
        a = (5.0, 5.0, rng.uniform(-3, 3))
        q = (5 + rng.uniform(-1.4, 1.4), 5 + rng.uniform(-1.4, 1.4), rng.uniform(-3, 3))
        e = _pair(a, q, hc, r)
        pa, pb = outline(*a, hc), outline(*q, hc)
        if inside(pa, *q, hc).any() or inside(pb, *a, hc).any():
            assert e > 0
            continue
        dist = cKDTree(pa).query(pb)[0].min()
        assert abs(math.sqrt(e) - max(0.0, 2 * r - dist)) < 1e-2


def test_energy_falls_smoothly_as_shapes_part():
    """Sliding two rounded squares apart lowers the energy without jumps, down to zero."""
    for hc, r in ((0.3, 0.2), (0.45, 0.05), (0.0, 0.5)):
        vals = [_pair((1.5, 1.5, 0.3), (2.3 + dx, 1.5, -0.2), hc, r) for dx in np.linspace(0, 0.8, 401)]
        steps = np.diff(vals)
        assert np.all(steps <= 1e-12) and np.max(np.abs(steps)) < 3e-3 and vals[-1] == 0.0


def test_stages_parse_and_radius():
    """parse_stages reads, completes and checks the list; the shapes stay 1 wide."""
    assert soft.parse_stages(None) == [0.0, 0.35, 0.75, 1.0]
    assert soft.parse_stages('0,0.5') == [0.0, 0.5, 1.0]
    for bad in ('0.5,0.2', '-0.1,1', '0,1.5'):
        with pytest.raises(ValueError):
            soft.parse_stages(bad)
    assert soft.radius_at(0) == 0.5 and soft.radius_at(1) == 0.0


def test_starts_lie_in_the_box():
    """Random and hexagonal starts hold n shapes inside the box; hexagonal points are spread out."""
    rng = np.random.default_rng(1)
    for n, L in ((5, 2.7), (30, 5.8), (200, 14.5)):
        Zs, kinds = soft.make_starts(n, L, 8, 0.5, rng)
        assert Zs.shape == (8, n, 3) and set(kinds) <= {'hex', 'random'}
        assert Zs[..., :2].min() >= 0.5 - 1e-12 and Zs[..., :2].max() <= L - 0.5 + 1e-12
        h = soft.hex_start(n, L, rng, jitter=0.0)
        assert cKDTree(h[:, :2]).query(h[:, :2], k=2)[0][:, 1].min() > 0.5


def test_soft_rounds_find_a_tilted_n5():
    """From disks in a box of 2.75, the rounds find a valid n = 5 below 2.75 (the record is 2.7071)."""
    with Workers(2) as pool:
        best, rounds, st = soft.soft_one(5, 2.75, _args(minutes=0.3), pool, FDRelaxer(), np.random.default_rng(0),
                                         log=lambda s: None)
    assert best is not None and rounds >= 1, st
    p, side, how = best
    assert validate(p, 0.0).valid and side < 2.75 and 'soft-to-rigid' in how
    assert np.any(np.abs(((np.array([s.angle for s in p.squares]) + math.pi / 4) % (math.pi / 2)) - math.pi / 4) > 0.1)


def test_run_saves_an_improvement(tmp_path, capsys, monkeypatch):
    """search-soft on the n = 5 grid saves a smaller packing and writes its report.

    Args:
        tmp_path (pathlib.Path): pytest's temporary folder for portfolios and output files.
        capsys (pytest.CaptureFixture): captures the printed log.
        monkeypatch (pytest.MonkeyPatch): patches attributes, environment variables and sys.modules
            for this test only.
    """
    fake = types.ModuleType('squarepak.optimizers.basin_tf')
    fake.relaxer_for = lambda bits: FDRelaxer()
    fake.setup_gpu = lambda: ['GPU:0']
    monkeypatch.setitem(sys.modules, 'squarepak.optimizers.basin_tf', fake)
    save_best(grid(5), str(tmp_path / 'port'))
    out_csv = tmp_path / 'soft.csv'
    soft.run(_args(n='5', portfolio=str(tmp_path / 'port'), output=str(out_csv)))
    out = capsys.readouterr().out
    assert 'search-soft: 1 puzzle(s)' in out and 'n=5: 3.000000000 ->' in out and 'saved' in out, out[-2000:]
    assert enclosing_side(load_portfolio(str(tmp_path / 'port'))[5]) < 3.0
    assert out_csv.read_text(encoding='utf-8').startswith('n,old_side,new_side')


def test_cli_lists_search_soft():
    """search-soft --help lists --stages, --hex and --finish."""
    h = subprocess.run([sys.executable, '-m', 'squarepak', 'search-soft', '--help'], capture_output=True, text=True).stdout
    assert '--stages' in h and '--hex' in h and '--finish' in h
