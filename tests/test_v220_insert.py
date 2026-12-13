"""Tests for V2.20 search-insert and its later options (V2.20.1 ... V2.21.1)."""
import csv
import math
import re
import subprocess
import sys
import time
import types
from pathlib import Path

import matplotlib
import matplotlib.pyplot as plt
import numpy as np
import pytest

from squarepak.geometry.core import enclosing_side
from squarepak.importers import csv_import
from squarepak.optimizers import insert as ins
from squarepak.optimizers.basin_core import NumpyOps, batched_energy, padded_pairs
from squarepak.optimizers.squeeze import from_arrays, to_arrays
from squarepak.packing.grid import grid
from squarepak.portfolio.store import load_portfolio, save_best
from squarepak.validation.checks import validate
from squarepak.visualization import live


def _args(tmp_path, **kw):
    """search-insert settings for a small, fast run.

    Returns:
        types.SimpleNamespace: the settings, as argparse would give them.

    Args:
        tmp_path (pathlib.Path): pytest's temporary folder for portfolios and output files.
        **kw: settings that replace the defaults.
    """
    a = dict(n=None, bands=None, list=False, gap=1e-3, minutes=0.5, max_adds=3, backend='cpu', batch=8,
             polish=8, steps=600, squeeze_seconds=2, workers=2, seed=1, log_every=1, apply=True,
             portfolio=str(tmp_path / 'port'), output=str(tmp_path / 'o.csv'), watch=False,
             watch_steps=50, watch_frames=None, near_dir=str(tmp_path / 'near'))
    a.update(kw)
    return types.SimpleNamespace(**a)


def test_karakus_bound():
    """karakus_bound matches the formula and equals k at n = k^2 - 1."""
    assert ins.karakus_bound(16) == 4.0
    assert abs(ins.karakus_bound(899) - (0.5 + math.sqrt(899 - 29 + 0.25))) < 1e-12
    for k in range(4, 32):                       # s(k^2 - 1) = k: the bound is k there
        assert abs(ins.karakus_bound(k * k - 1) - k) < 1e-12


def test_frontier_and_bands(tmp_path):
    """frontier and band_rows find the next n to try below a side.

    Args:
        tmp_path (pathlib.Path): pytest's temporary folder for portfolios and output files.
    """
    for n in (4, 9):
        save_best(grid(n), str(tmp_path / 'port'))
    port = load_portfolio(str(tmp_path / 'port'))
    assert ins.frontier(port, 4) == 9            # nothing below side 4 yet: frontier is 3^2
    rows = ins.band_rows(port, [4], 0.01)
    assert rows[0]['n'] == 10 and abs(rows[0]['target'] - 3.99) < 1e-12 and rows[0]['room'] > 0


def test_insert_batch_shape():
    """make_insert_batch adds one square to every copy, inside the box."""
    rng = np.random.default_rng(0)
    parent = to_arrays(grid(9))
    Z, names = ins.make_insert_batch(parent, 3.9, 6, rng)
    assert Z.shape == (6, 10, 3) and len(names) == 6
    assert (Z[:, :, :2] >= 0.5 - 1e-12).all() and (Z[:, :, :2] <= 3.4 + 1e-12).all()


def test_cpu_relax_reduces_energy():
    """cpu_relax_worker lowers the energy of an inserted copy."""
    rng = np.random.default_rng(0)
    Z, _ = ins.make_insert_batch(to_arrays(grid(4)), 2.75, 1, rng)
    h0 = 0.5
    pi, pj, m, _ = padded_pairs(Z)
    e0 = float(batched_energy(NumpyOps, Z, pi, pj, m, np.array([2.75]), h0)[0])
    a, e1 = ins.cpu_relax_worker((Z[0], 2.75, h0, 800))
    assert e1 < e0


def test_insert_rediscovers_n5(tmp_path, capsys):
    """From the n = 4 grid, search-insert finds an n = 5 packing below side 2.75.

    Args:
        tmp_path (pathlib.Path): pytest's temporary folder for portfolios and output files.
        capsys (pytest.CaptureFixture): captures the printed log.
    """
    save_best(grid(4), str(tmp_path / 'port'))
    ins.run(_args(tmp_path, n='5', gap=0.25))
    out = capsys.readouterr().out
    assert 'n=5: 3.000000000 ->' in out and 'saved' in out
    p = load_portfolio(str(tmp_path / 'port'))[5]
    assert enclosing_side(p) < 2.75


def test_karakus_stops_band(tmp_path, capsys):
    """A target side below the Karakus bound is not tried.

    Args:
        tmp_path (pathlib.Path): pytest's temporary folder for portfolios and output files.
        capsys (pytest.CaptureFixture): captures the printed log.
    """
    save_best(grid(4), str(tmp_path / 'port'))
    # side 2.0 for n = 5 is below the bound (no packing exists); nothing is tried
    ins.run(_args(tmp_path, n='5', gap=1.0))
    assert 'below the Karakus bound' in capsys.readouterr().out


def test_watch_with_gpu_interface(tmp_path, monkeypatch, capsys):
    """The GPU path and --watch, with a stand-in for the TensorFlow relaxer.

    Args:
        tmp_path (pathlib.Path): pytest's temporary folder for portfolios and output files.
        monkeypatch (pytest.MonkeyPatch): patches attributes, environment variables and sys.modules for this test only.
        capsys (pytest.CaptureFixture): captures the printed log.
    """
    calls = []

    class Relaxer:
        """Stand-in for basin_tf.Relaxer that runs on the CPU."""
        def relax(self, Zs, L, h0, steps=10, callback=None, every=100, **kw):
            """Relax every copy with the CPU worker, as the TensorFlow relaxer would.

            Args:
                Zs (numpy.ndarray): (batch, n, 3) copies to relax.
                L (float | numpy.ndarray): box side.
                h0 (float): overlap energy scale.
                steps (int): Adam steps. Defaults to 10.
                callback (Callable | None): called as callback(step, Zs, E) every `every` steps. Defaults to None.
                every (int): steps between callbacks. Defaults to 100.
                **kw: other relaxer settings, ignored.

            Returns:
                tuple[numpy.ndarray, numpy.ndarray]: the relaxed copies and their energies.
            """
            out = np.stack([ins.cpu_relax_worker((z, L, h0, steps))[0] for z in Zs])
            pi, pj, m, _ = padded_pairs(out)
            E = batched_energy(NumpyOps, out, pi, pj, m, np.full(len(out), L), h0)
            for k in range(0, steps, every):
                if callback:
                    callback(k, out, E)
            return out, E

    fake = types.ModuleType('squarepak.optimizers.basin_tf')
    fake.Relaxer, fake.setup_gpu = Relaxer, (lambda: ['fake'])
    fake.relaxer_for = lambda precision=32: Relaxer()
    monkeypatch.setitem(sys.modules, 'squarepak.optimizers.basin_tf', fake)
    matplotlib.use('Agg')
    monkeypatch.setattr(live.LiveView, 'hold', lambda self: None)
    orig = live.LiveView.update

    def spy(self, *a, **k):
        """Record the highlight argument, then call the real update.

        Args:
            self (LiveView): the view.
            *a: positional arguments of LiveView.update.
            **k: keyword arguments of LiveView.update.

        Returns:
            Any: what LiveView.update returns.
        """
        calls.append(k.get('highlight'))
        return orig(self, *a, **k)
    monkeypatch.setattr(live.LiveView, 'update', spy)
    save_best(grid(4), str(tmp_path / 'port'))
    ins.run(_args(tmp_path, n='5', gap=0.25, backend='gpu', steps=400, watch=True, watch_steps=100,
                  watch_frames=str(tmp_path / 'frames')))
    assert 'n=5: 3.000000000 ->' in capsys.readouterr().out
    assert calls and all(h == [4] for h in calls)          # the new square (index n - 1) is highlighted
    assert list((tmp_path / 'frames').glob('n5_*.png'))


def test_v2201_batch_settings():
    """batch_opts and the learning-rate settings read the options and their defaults."""
    args = types.SimpleNamespace(shake_radius='6,3', shake_strength=0.2, shake_share=0.0, spread_share=1.0,
                                 lr_start=0.05, lr_end=1e-6)
    o = ins.batch_opts(args)
    assert o == dict(shake_radius=(3.0, 6.0), shake_strength=0.2, shake_share=0.0, spread_share=1.0)
    assert ins.lr_start(args) == 0.05 and ins.lr_end(args) == 1e-6
    _, names = ins.make_insert_batch(to_arrays(grid(9)), 3.9, 20, np.random.default_rng(0), **o)
    assert all(nm.startswith('spread') and 'shake' not in nm for nm in names)
    defaults = ins.batch_opts(types.SimpleNamespace())
    assert defaults == dict(shake_radius=(1.5, 3.5), shake_strength=0.08, shake_share=0.5, spread_share=0.6)


def test_v2201_run_with_settings(tmp_path, capsys):
    """A run prints the shake, spread and learning-rate settings it uses.

    Args:
        tmp_path (pathlib.Path): pytest's temporary folder for portfolios and output files.
        capsys (pytest.CaptureFixture): captures the printed log.
    """
    save_best(grid(4), str(tmp_path / 'port'))
    ins.run(_args(tmp_path, n='5', gap=0.25, shake_radius='2,5', shake_strength=0.15, shake_share=0.8,
                  spread_share=0.5, lr_start=0.03, lr_end=1e-6))
    out = capsys.readouterr().out
    assert 'shake radius 2-5, strength 0.15, share 0.8; spread share 0.5' in out
    assert 'learning rate 0.03 -> 1e-06' in out and 'n=5: 3.000000000 ->' in out


def test_v2202_lp_finish_removes_small_overlaps():
    """lp_finish_worker removes small overlaps from the n = 5 record."""
    s = 2 + math.sqrt(2) / 2
    h, c = s - 0.5, s / 2
    a = np.array([[0.5, 0.5, 0], [h, 0.5, 0], [0.5, h, 0], [h, h, 0], [c, c, math.pi / 4]])
    b = a.copy()
    b[:, :2] = c + (b[:, :2] - c) * 0.9999          # squares now overlap slightly
    assert not validate(from_arrays(b, 't'), 0.0).valid
    arr, side, _ = ins.lp_finish_worker((b, 3.0))
    assert arr is not None and side < 2.7072
    assert validate(from_arrays(arr, 't'), 0.0).valid
    arr, side, full = ins.lp_finish_worker((b, 2.7))           # not below the cap: rejected, side still reported
    assert arr is None and 2.7071 < side < 2.7072 and full is not None and full.shape == (5, 3)


def test_v2202_run_with_lp_finish(tmp_path, capsys):
    """A run with --lp-finish prints its setting and still finds n = 5.

    Args:
        tmp_path (pathlib.Path): pytest's temporary folder for portfolios and output files.
        capsys (pytest.CaptureFixture): captures the printed log.
    """
    save_best(grid(4), str(tmp_path / 'port'))
    ins.run(_args(tmp_path, n='5', gap=0.25, lp_finish=4))
    out = capsys.readouterr().out
    assert 'LP finish on the best 4 copies per round' in out and 'n=5: 3.000000000 ->' in out


def test_v2203_log_shows_lp_side(tmp_path, capsys):
    """When n = 6 cannot fit, the log reports a best LP side of 3 or more.

    Args:
        tmp_path (pathlib.Path): pytest's temporary folder for portfolios and output files.
        capsys (pytest.CaptureFixture): captures the printed log.
    """
    save_best(grid(4), str(tmp_path / 'port'))
    ins.run(_args(tmp_path, n='5', gap=0.25))                 # saves an n = 5 packing below side 3
    capsys.readouterr()
    # s(6) = 3 is proven, so n = 6 cannot fit below 3: the LP side must be reported, at 3 or more
    ins.run(_args(tmp_path, n='6', gap=0.001, minutes=0.1, lp_finish=4, log_every=1))
    out = capsys.readouterr().out
    assert 'no fit in' in out and 'best LP side' in out
    sides = [float(x) for x in re.findall(r'best LP side ([0-9.]+)', out)]
    assert sides and min(sides) >= 3.0 - 1e-9


def test_v2204_angle_turns_close_gap_translation_lp_cannot():
    """Angle turns fit a packing that the translation LP alone cannot."""
    s = 2 + math.sqrt(2) / 2
    h, c = s - 0.5, s / 2
    a = np.array([[0.5, 0.5, 0], [h, 0.5, 0], [0.5, h, 0], [h, h, 0], [c, c, math.pi / 4 + 3e-3]])
    cap = s + 1e-6
    arr, side, _ = ins.lp_finish_worker((a, cap))
    assert arr is None and side > cap                       # positions alone: just too big
    arr, side, _ = ins.lp_turn_worker((a, cap, 5, 0))
    assert arr is not None and side < cap
    assert validate(from_arrays(arr, 't'), 0.0).valid


def test_v2204_settings_line(tmp_path, capsys):
    """A run prints its angle-turn settings.

    Args:
        tmp_path (pathlib.Path): pytest's temporary folder for portfolios and output files.
        capsys (pytest.CaptureFixture): captures the printed log.
    """
    save_best(grid(4), str(tmp_path / 'port'))
    ins.run(_args(tmp_path, n='5', gap=0.25, lp_finish=4, lp_turn=2, lp_turn_seconds=5, lp_turn_within=1e-3))
    out = capsys.readouterr().out
    assert 'angle turns on up to 2 copies within 0.001 (5 s each)' in out and 'n=5: 3.000000000 ->' in out


def test_v2205_line_block_proves_grid_floor():
    """line_block finds the longest line of upright squares."""
    d, k, _ = ins.line_block(to_arrays(grid(20)))          # 5 x 4 grid: rows of 5
    assert k == 5
    s = 2 + math.sqrt(2) / 2
    h, c = s - 0.5, s / 2
    rec5 = np.array([[0.5, 0.5, 0], [h, 0.5, 0], [0.5, h, 0], [h, h, 0], [c, c, math.pi / 4]])
    assert ins.line_block(rec5)[1] == 2                       # no line of 3: side can be below 3


def test_v2205_near_miss_saved_and_reused(tmp_path, capsys):
    """The closest arrangement is saved to the near-miss table and reused.

    Args:
        tmp_path (pathlib.Path): pytest's temporary folder for portfolios and output files.
        capsys (pytest.CaptureFixture): captures the printed log.
    """
    save_best(grid(4), str(tmp_path / 'port'))
    ins.run(_args(tmp_path, n='5', gap=0.25))                 # n = 5 below side 3
    capsys.readouterr()
    # n = 6 cannot fit below 3 (proven): the closest arrangement must be saved, with its line check
    ins.run(_args(tmp_path, n='6', gap=0.001, minutes=0.1, lp_finish=4, lp_turn=1, lp_turn_seconds=2))
    out = capsys.readouterr().out
    near = ins.load_near(str(tmp_path / 'near'), 6)
    assert near is not None and near[0].shape == (6, 3) and near[1] >= 3.0 - 1e-9
    rows = list(csv.DictReader((tmp_path / 'near' / 'near_miss.csv').open()))
    assert rows and rows[0]['n'] == '6'
    assert 'saved near-miss side' in out
    # the next run starts from it
    ins.run(_args(tmp_path, n='6', gap=0.001, minutes=0.05, lp_finish=4))
    assert 'starting from the saved near-miss' in capsys.readouterr().out


def test_v2205_near_batch():
    """near_batch makes copies of a near-miss."""
    Z, names = ins.near_batch(to_arrays(grid(9)), 2.99, 4, np.random.default_rng(0), 1e-3)
    assert Z.shape == (4, 9, 3) and all(nm.startswith('near') for nm in names)


def test_v2206_locked_table_does_not_stop_the_run(tmp_path, monkeypatch, capsys):
    """A locked near_miss.csv is reported and the run carries on.

    Args:
        tmp_path (pathlib.Path): pytest's temporary folder for portfolios and output files.
        monkeypatch (pytest.MonkeyPatch): patches attributes, environment variables and sys.modules for this test only.
        capsys (pytest.CaptureFixture): captures the printed log.
    """
    save_best(grid(4), str(tmp_path / 'port'))
    ins.run(_args(tmp_path, n='5', gap=0.25))
    capsys.readouterr()
    real_replace = Path.replace

    def locked(self, target):
        """Path.replace that fails for near_miss.csv, as if the file were open elsewhere.

        Args:
            self (pathlib.Path): the file being moved.
            target (str | pathlib.Path): where it is moved to.

        Returns:
            pathlib.Path: what Path.replace returns.

        Raises:
            PermissionError: when target is near_miss.csv.
        """
        if Path(target).name == 'near_miss.csv':
            raise PermissionError(13, 'Permission denied', str(target))
        return real_replace(self, target)
    monkeypatch.setattr(Path, 'replace', locked)
    ins.run(_args(tmp_path, n='6', gap=0.001, minutes=0.1, lp_finish=4, lp_turn=1, lp_turn_seconds=2))
    out = capsys.readouterr().out
    assert 'WARNING: could not write' in out and 'no fit in' in out          # warned, kept going
    assert ins.load_near(str(tmp_path / 'near'), 6) is not None                # near-miss kept
    monkeypatch.setattr(Path, 'replace', real_replace)
    with pytest.raises(SystemExit):
        ins.run(_args(tmp_path, near_table=True))
    rows = list(csv.DictReader((tmp_path / 'near' / 'near_miss.csv').open()))
    assert [r['n'] for r in rows] == ['6'] and rows[0]['upright_line'].startswith('3 upright')


def test_v2207_precision_reaches_the_gpu_relaxer(tmp_path, monkeypatch, capsys):
    """--precision is passed on to relaxer_for.

    Args:
        tmp_path (pathlib.Path): pytest's temporary folder for portfolios and output files.
        monkeypatch (pytest.MonkeyPatch): patches attributes, environment variables and sys.modules for this test only.
        capsys (pytest.CaptureFixture): captures the printed log.
    """
    asked = []

    class Relaxer:
        """Stand-in for basin_tf.Relaxer that runs on the CPU."""
        def relax(self, Zs, L, h0, steps=10, callback=None, every=100, **kw):
            """Relax every copy with the CPU worker, as the TensorFlow relaxer would.

            Args:
                Zs (numpy.ndarray): (batch, n, 3) copies to relax.
                L (float | numpy.ndarray): box side.
                h0 (float): overlap energy scale.
                steps (int): Adam steps. Defaults to 10.
                callback (Callable | None): called as callback(step, Zs, E) every `every` steps. Defaults to None.
                every (int): steps between callbacks. Defaults to 100.
                **kw: other relaxer settings, ignored.

            Returns:
                tuple[numpy.ndarray, numpy.ndarray]: the relaxed copies and their energies.
            """
            out = np.stack([ins.cpu_relax_worker((z, L, h0, steps))[0] for z in Zs])
            pi, pj, m, _ = padded_pairs(out)
            return out, batched_energy(NumpyOps, out, pi, pj, m, np.full(len(out), L), h0)

    fake = types.ModuleType('squarepak.optimizers.basin_tf')
    fake.setup_gpu = lambda: ['fake']
    fake.relaxer_for = lambda precision=32: (asked.append(precision), Relaxer())[1]
    monkeypatch.setitem(sys.modules, 'squarepak.optimizers.basin_tf', fake)
    save_best(grid(4), str(tmp_path / 'port'))
    ins.run(_args(tmp_path, n='5', gap=0.25, backend='gpu', steps=300, precision=64))
    out = capsys.readouterr().out
    assert asked == [64] and 'backend gpu (64-bit)' in out and 'n=5: 3.000000000 ->' in out


def test_v2207_cli_accepts_precision():
    """search-insert, search-basin and search-band accept --precision."""
    for cmd in ('search-insert', 'search-basin', 'search-band'):
        h = subprocess.run([sys.executable, '-m', 'squarepak', cmd, '--help'], capture_output=True, text=True).stdout
        assert '--precision {32,64}' in h, cmd


def test_v2208_hung_lp_job_is_stopped_and_run_finishes(tmp_path, monkeypatch, capsys):
    """A hung LP job is stopped after --job-limit and the run finishes.

    Args:
        tmp_path (pathlib.Path): pytest's temporary folder for portfolios and output files.
        monkeypatch (pytest.MonkeyPatch): patches attributes, environment variables and sys.modules for this test only.
        capsys (pytest.CaptureFixture): captures the printed log.
    """
    save_best(grid(4), str(tmp_path / 'port'))
    ins.run(_args(tmp_path, n='5', gap=0.25))                 # n = 5 below 3, so n = 6 has a parent
    capsys.readouterr()
    monkeypatch.setenv('SQUAREPAK_TEST_INSERT_HANG', '1')     # every LP finish job now hangs
    t0 = time.time()
    ins.run(_args(tmp_path, n='6', gap=0.001, minutes=0.1, lp_finish=2, lp_turn=0, job_limit=3,
                  log_every=1))
    out = capsys.readouterr().out
    assert 'ran past 3 s' in out and 'stopped the workers' in out
    assert 'search-insert done' in out and 'job limit 3 s' in out
    assert time.time() - t0 < 120


def test_v2208_gather_marks_timeouts():
    """gather returns None for a job past its limit and resets the workers."""
    w = ins.Workers(2)
    try:
        fast = w.submit(abs, -3)
        res, stopped = ins.gather(w, [fast], 10, lambda s: None, 't')
        assert res == [3] and not stopped
        slow = w.submit(time.sleep, 30)
        res, stopped = ins.gather(w, [slow], 0.5, lambda s: None, 't')
        assert res == [None] and stopped and w.resets == 1
        res, stopped = ins.gather(w, [w.submit(abs, -4)], 10, lambda s: None, 't')   # fresh workers work
        assert res == [4]
    finally:
        w.close()


def test_v22010_near_table_refreshes_current_sides(tmp_path, capsys):
    """--near-table updates the current sides from a submission file.

    Args:
        tmp_path (pathlib.Path): pytest's temporary folder for portfolios and output files.
        capsys (pytest.CaptureFixture): captures the printed log.
    """
    folder = str(tmp_path / 'near')
    a = to_arrays(grid(6))
    ins.save_near(folder, 6, a, 3.0001, 3.0, 'test')          # found when n = 6 was at 3.0
    # a submission file where n = 6 is now (pretend) 2.99
    rows = [['id', 'x', 'y', 'deg']]
    b = a.copy()
    b[:, :2] *= 0.0                                             # content irrelevant: fake the side below
    sub = tmp_path / 'sub.csv'
    real = ins.enclosing_side
    try:
        orig = csv_import.parse_csv
        csv_import.parse_csv = lambda f: {6: grid(6)}
        ins.enclosing_side = lambda p: 2.99
        with pytest.raises(SystemExit):
            ins.run(_args(tmp_path, near_table=True, near_dir=folder, near_against=str(sub)))
    finally:
        csv_import.parse_csv = orig
        ins.enclosing_side = real
    out = capsys.readouterr().out
    assert '1 puzzle(s) have a different side' in out
    r = list(csv.DictReader((tmp_path / 'near' / 'near_miss.csv').open()))[0]
    assert abs(float(r['current_side']) - 2.99) < 1e-12 and abs(float(r['side_when_found']) - 3.0) < 1e-12
    assert abs(float(r['above_current']) - (3.0001 - 2.99)) < 1e-9


def test_v2211_frames_saved_per_run_and_per_puzzle_without_a_window(tmp_path, monkeypatch, capsys):
    """--frames saves PNGs per run and per puzzle without opening a window.

    Args:
        tmp_path (pathlib.Path): pytest's temporary folder for portfolios and output files.
        monkeypatch (pytest.MonkeyPatch): patches attributes, environment variables and sys.modules for this test only.
        capsys (pytest.CaptureFixture): captures the printed log.
    """
    class Relaxer:
        """Stand-in for basin_tf.Relaxer that runs on the CPU."""
        def relax(self, Zs, L, h0, steps=10, callback=None, every=100, **kw):
            """Relax every copy with the CPU worker, as the TensorFlow relaxer would.

            Args:
                Zs (numpy.ndarray): (batch, n, 3) copies to relax.
                L (float | numpy.ndarray): box side.
                h0 (float): overlap energy scale.
                steps (int): Adam steps. Defaults to 10.
                callback (Callable | None): called as callback(step, Zs, E) every `every` steps. Defaults to None.
                every (int): steps between callbacks. Defaults to 100.
                **kw: other relaxer settings, ignored.

            Returns:
                tuple[numpy.ndarray, numpy.ndarray]: the relaxed copies and their energies.
            """
            out = np.stack([ins.cpu_relax_worker((z, L, h0, steps))[0] for z in Zs])
            pi, pj, m, _ = padded_pairs(out)
            E = batched_energy(NumpyOps, out, pi, pj, m, np.full(len(out), L), h0)
            for k in range(0, steps, every):
                if callback:
                    callback(k, out, E)
            return out, E

    fake = types.ModuleType('squarepak.optimizers.basin_tf')
    fake.setup_gpu = lambda: ['fake']
    fake.relaxer_for = lambda precision=32: Relaxer()
    monkeypatch.setitem(sys.modules, 'squarepak.optimizers.basin_tf', fake)
    monkeypatch.setattr(plt, 'subplots', lambda *a, **k: (_ for _ in ()).throw(AssertionError('window opened')))
    save_best(grid(4), str(tmp_path / 'port'))
    save_best(grid(9), str(tmp_path / 'port'))
    ins.run(_args(tmp_path, n='5,10', gap=0.25, backend='gpu', steps=400, frames=str(tmp_path / 'frames'),
                  frames_steps=100, output=str(tmp_path / 'ins_run7.csv')))
    out = capsys.readouterr().out
    assert 'saving the trial images under' in out
    for n in (5, 10):
        files = list((tmp_path / 'frames' / 'ins_run7' / f'n{n}').glob('n*.png'))
        assert files, n
    # the CPU backend saves too (once per round)
    ins.run(_args(tmp_path, n='5', gap=0.30, frames=str(tmp_path / 'frames'), output=str(tmp_path / 'cpu_run.csv')))
    assert list((tmp_path / 'frames' / 'cpu_run' / 'n5').glob('n5_*.png'))
