"""V2.15 GPU engine for search-basin (TensorFlow 2.10, float32 by default).

Relaxes a batch of B perturbed copies at once: Adam on the batched SAT
penalty from basin_core (the same code as the tested NumPy path, run through
TFOps). The lowest-energy copies then go to the CPU for float64 polish and
exact validation, so float32 precision never decides feasibility.

Imported only when --backend gpu is used.
"""
from __future__ import annotations

import math
import time

import numpy as np
import tensorflow as tf

from squarepak.optimizers.basin_core import (
    NumpyOps,
    batched_energy,
    padded_pairs,
    soft_energy,
)
from squarepak.optimizers.squeeze import _fit_into, energy_grad, solve_at, to_arrays
from squarepak.packing.grid import grid
from squarepak.spinner import detail as spin_detail


def setup_gpu() -> list:
    """Let TensorFlow grow GPU memory as needed instead of taking all of it at once.

    Returns:
        list: the visible GPU devices (empty if none).
    """
    gpus = tf.config.list_physical_devices('GPU')
    for g in gpus:
        try:
            tf.config.experimental.set_memory_growth(g, True)
        except Exception:
            pass                            # already initialized; harmless
    return gpus


class TFOps:
    """TensorFlow versions of the array operations used by batched_energy (see NumpyOps).

    Attributes:
        cos, sin, abs: element-wise TensorFlow functions.
    """
    cos = staticmethod(tf.cos)
    sin = staticmethod(tf.sin)
    abs = staticmethod(tf.abs)

    @staticmethod
    def gather(x, idx):
        """Per-copy gather: element idx[b, k] of row b.

        Args:
            x (tf.Tensor): (B, n).
            idx (tf.Tensor): (B, P) int32.

        Returns:
            tf.Tensor: (B, P).
        """
        return tf.gather(x, idx, batch_dims=1)

    @staticmethod
    def min_of(terms):
        """Element-wise minimum of a list of equally shaped tensors.

        Args:
            terms (list[tf.Tensor]): tensors of shape (B, P).

        Returns:
            tf.Tensor: (B, P) minimum.
        """
        return tf.reduce_min(tf.stack(terms, axis=0), axis=0)

    @staticmethod
    def relu(x):
        """max(x, 0) element-wise.

        Args:
            x (tf.Tensor): any shape.

        Returns:
            tf.Tensor: same shape.
        """
        return tf.nn.relu(x)

    @staticmethod
    def sum_last(x):
        """Sum over the last axis.

        Args:
            x (tf.Tensor): (B, k).

        Returns:
            tf.Tensor: (B,).
        """
        return tf.reduce_sum(x, axis=-1)

    @staticmethod
    def sqrt(x):
        """Square root element-wise.

        Args:
            x (tf.Tensor): any shape, non-negative.

        Returns:
            tf.Tensor: same shape.
        """
        return tf.sqrt(x)

    @staticmethod
    def where(cond, a, b):
        """Element-wise choice: a where cond is true, else b.

        Args:
            cond (tf.Tensor): boolean tensor.
            a (tf.Tensor): values where cond is true.
            b (tf.Tensor): values where cond is false.

        Returns:
            tf.Tensor: the chosen values.
        """
        return tf.where(cond, a, b)


_STEP_CACHE: dict = {}


def _energy(Z, pi, pj, mask, L, h0: float, round_r: float):
    """The energy the relaxer minimizes: squares (round_r = 0) or rounded squares (V2.27).

    Args:
        Z (tf.Tensor): (B, n, 3) positions and angles.
        pi (tf.Tensor): (B, P) pair first indices.
        pj (tf.Tensor): (B, P) pair second indices.
        mask (tf.Tensor): (B, P) 1/0 pair mask.
        L (tf.Tensor): (B,) box sides.
        h0 (float): half width of the shapes (0.5 for unit squares).
        round_r (float): corner radius; 0 for plain squares.

    Returns:
        tf.Tensor: (B,) energy per copy.
    """
    if round_r > 0:
        return soft_energy(TFOps, Z, pi, pj, mask, L, h0 - round_r, round_r)
    return batched_energy(TFOps, Z, pi, pj, mask, L, h0)


def _step_fn(h0: float, dtype, round_r: float = 0.0):
    """One compiled Adam step for the batched energy, traced once per (h0, dtype, round_r) and cached.

    Args:
        h0 (float): half side of the squares.
        dtype (tf.DType): tf.float32 or tf.float64.
        round_r (float): corner radius of the shapes (V2.27, search-soft); 0 for plain
            squares. Defaults to 0.0.

    Returns:
        Callable: step(Z, m, v, pi, pj, mask, L, lr, t) -> (Z, m, v, E), where m and v are
            Adam's moment estimates, t the 1-based step number and E the per-copy energy
            before the step.
    """
    key = (round(h0, 15), dtype, round(round_r, 15))
    if key in _STEP_CACHE:
        return _STEP_CACHE[key]
    spec = [tf.TensorSpec([None, None, 3], dtype),      # Z
            tf.TensorSpec([None, None, 3], dtype),      # m
            tf.TensorSpec([None, None, 3], dtype),      # v
            tf.TensorSpec([None, None], tf.int32),      # pi
            tf.TensorSpec([None, None], tf.int32),      # pj
            tf.TensorSpec([None, None], dtype),         # mask
            tf.TensorSpec([None], dtype),               # L
            tf.TensorSpec([], dtype),                   # lr
            tf.TensorSpec([], dtype)]                   # t (1-based step)
    b1, b2, eps = 0.9, 0.999, 1e-12

    @tf.function(input_signature=spec)
    def step(Z, m, v, pi, pj, mask, L, lr, t):
        """Adam update of all copies at once.

        Args:
            Z (tf.Tensor): (B, n, 3) positions and angles.
            m (tf.Tensor): first moment, same shape.
            v (tf.Tensor): second moment, same shape.
            pi (tf.Tensor): (B, P) pair first indices.
            pj (tf.Tensor): (B, P) pair second indices.
            mask (tf.Tensor): (B, P) 1/0 pair mask.
            L (tf.Tensor): (B,) box sides.
            lr (tf.Tensor): learning rate (scalar).
            t (tf.Tensor): 1-based step number (scalar).

        Returns:
            tuple[tf.Tensor, tf.Tensor, tf.Tensor, tf.Tensor]: (new Z, new m, new v, energy before the step).
        """
        with tf.GradientTape() as tape:
            tape.watch(Z)
            E = _energy(Z, pi, pj, mask, L, h0, round_r)
            loss = tf.reduce_sum(E)
        g = tape.gradient(loss, Z)
        m = b1 * m + (1.0 - b1) * g
        v = b2 * v + (1.0 - b2) * g * g
        mhat = m / (1.0 - tf.pow(tf.constant(b1, dtype), t))
        vhat = v / (1.0 - tf.pow(tf.constant(b2, dtype), t))
        Z = Z - lr * mhat / (tf.sqrt(vhat) + eps)
        return Z, m, v, E

    _STEP_CACHE[key] = step
    return step


def energy_tf(Zs: np.ndarray, L: float, h0: float, dtype=tf.float64, round_r: float = 0.0):
    """Batched energy and its gradient with TensorFlow (used by the self-test).

    Args:
        Zs (numpy.ndarray): (B, n, 3) packings.
        L (float): box side.
        h0 (float): half side of the squares.
        dtype (tf.DType): precision. Defaults to tf.float64.
        round_r (float): corner radius (V2.27); 0 for plain squares. Defaults to 0.0.

    Returns:
        tuple: (energies (B,), gradient (B, n, 3), (pi, pj, mask) pairs used).
    """
    pi, pj, mask, _ = padded_pairs(Zs)
    Z = tf.constant(Zs, dtype)
    with tf.GradientTape() as tape:
        tape.watch(Z)
        E = _energy(Z, tf.constant(pi), tf.constant(pj), tf.constant(mask, dtype),
                    tf.constant(np.full(len(Zs), L), dtype), h0, round_r)
        loss = tf.reduce_sum(E)
    g = tape.gradient(loss, Z)
    return E.numpy(), g.numpy(), (pi, pj, mask)


def relaxer_for(precision: int = 32) -> 'Relaxer':
    """The GPU relaxer in 32-bit (fastest) or 64-bit floats (V2.20.7, --precision 64).

    64-bit keeps about 16 significant digits instead of about 7, so Adam steps far below
    1e-6 still move squares; an RTX 3090 does 64-bit arithmetic at 1/64 of its 32-bit rate,
    but this relax is mostly element-by-element memory work, so the real slowdown is much
    smaller (see --self-test).

    Args:
        precision (int): 32 or 64. Defaults to 32.

    Returns:
        Relaxer: a relaxer using tf.float32 or tf.float64.

    Raises:
        ValueError: for any other precision.
    """
    if int(precision) not in (32, 64):
        raise ValueError(f'precision must be 32 or 64, not {precision}')
    return Relaxer(tf.float64 if int(precision) == 64 else tf.float32)


class Relaxer:
    """Relax B packings at once on the GPU: Adam on the overlap energy inside a box.

    Attributes:
        dtype (tf.DType): tf.float32 or tf.float64.
        np_dtype (type): the matching NumPy dtype.
    """

    def __init__(self, dtype=tf.float32):
        """Create a relaxer.

        Args:
            dtype (tf.DType): tf.float32 (default) or tf.float64.
        """
        self.dtype = dtype
        self.np_dtype = np.float32 if dtype == tf.float32 else np.float64

    def relax(self, Zs: np.ndarray, L: float, h0: float, steps: int = 1500,
              lr0: float = 0.02, lr_min: float = 2e-5, refresh: int = 250,
              callback=None, every: int = 100, round_r: float = 0.0):
        """Run Adam on B packings with a cosine learning-rate schedule; candidate pairs are refreshed regularly.

        Args:
            Zs (numpy.ndarray): (B, n, 3) starting packings.
            L (float | numpy.ndarray): box side, one for all copies or one per copy (V2.25).
            h0 (float): half side of the squares (0.5 = exact unit squares).
            steps (int): Adam steps. Defaults to 1500.
            lr0 (float): learning rate at the start. Defaults to 0.02.
            lr_min (float): learning rate at the end. Defaults to 2e-5.
            refresh (int): steps between candidate-pair updates. Defaults to 250.
            callback (Callable | None): callback(step, Z, E) with NumPy copies of the positions
                and per-copy energies, called every `every` steps (search-insert --watch).
                Defaults to None.
            every (int): steps between callbacks. Defaults to 100.
            round_r (float): corner radius of the shapes (V2.27, search-soft): with h0 = 0.5
                they stay 1 wide, a disk at 0.5 and the unit square at 0. Defaults to 0.0.

        Returns:
            tuple[numpy.ndarray, numpy.ndarray]: (final packings (B, n, 3) in float64, final
                energy per copy (B,)).
        """
        step = _step_fn(h0, self.dtype, round_r)
        B = len(Zs)
        Z = tf.constant(Zs, self.dtype)
        m = tf.zeros_like(Z)
        v = tf.zeros_like(Z)
        Lt = tf.constant(np.broadcast_to(np.asarray(L, float), (B,)).copy(), self.dtype)   # one side, or one per copy (V2.25)
        pi, pj, mask, width = padded_pairs(Zs)
        pit, pjt, mt = tf.constant(pi), tf.constant(pj), tf.constant(mask, self.dtype)
        E = None
        for k in range(steps):
            if k and k % refresh == 0:
                pi, pj, mask, width = padded_pairs(Z.numpy().astype(float), size=width)
                pit, pjt, mt = tf.constant(pi), tf.constant(pj), tf.constant(mask, self.dtype)
            lr = lr_min + 0.5 * (lr0 - lr_min) * (1 + math.cos(math.pi * k / steps))
            Z, m, v, E = step(Z, m, v, pit, pjt, mt, Lt,
                              tf.constant(lr, self.dtype), tf.constant(k + 1, self.dtype))
            if k % 50 == 0:
                spin_detail(f'GPU relax: step {k}/{steps}, {len(Zs)} copies' + (f', corner radius {round_r:.3g}' if round_r else ''))
            if callback is not None and k % max(1, every) == 0:
                callback(k, Z.numpy().astype(np.float64), E.numpy().astype(np.float64))
        # Final energies on the final positions (E above is from before the last move).
        pi, pj, mask, _ = padded_pairs(Z.numpy().astype(float), size=width)
        Ef = _energy(Z, tf.constant(pi), tf.constant(pj), tf.constant(mask, self.dtype), Lt, h0, round_r)
        return Z.numpy().astype(np.float64), Ef.numpy().astype(np.float64)


def self_test(precision: int = 32) -> bool:
    """Check this machine: GPU visible, TensorFlow energy and gradient equal the NumPy code, relax works and its speed.

    Prints each check with PASS or FAIL.

    Args:
        precision (int): 32 or 64, the relaxer precision to time. Defaults to 32.

    Returns:
        bool: True if every check passed.
    """
    ok = True
    print(f'TensorFlow {tf.__version__}')
    gpus = setup_gpu()
    print(f'GPUs visible: {[g.name for g in gpus] or "NONE (TensorFlow will run on the CPU)"}')
    if not gpus:
        ok = False

    # 1. Energy and gradient, float64, against the tested NumPy code.
    rng = np.random.default_rng(1)
    B, n, L, h0 = 3, 15, 3.6, 0.5
    Zs = np.stack([np.column_stack([rng.uniform(.3, 3.3, n), rng.uniform(.3, 3.3, n),
                                    rng.uniform(-1, 1, n)]) for _ in range(B)])
    E, G, (pi, pj, mask) = energy_tf(Zs, L, h0)
    E_np = batched_energy(NumpyOps, Zs, pi, pj, mask, np.full(B, L), h0)
    rel = float(np.max(np.abs(E - E_np) / np.maximum(np.abs(E_np), 1e-12)))
    gerr = 0.0
    for b in range(B):
        sel = mask[b] > 0
        pairs = np.column_stack([pi[b][sel], pj[b][sel]]).astype(np.int64)
        _, g = energy_grad(Zs[b].T.ravel(), n, L, pairs, h0)
        gerr = max(gerr, float(np.max(np.abs(G[b] - g.reshape(3, n).T))))
    e_ok, g_ok = rel < 1e-9, gerr < 1e-7
    print(f'1. energy vs NumPy: max rel error {rel:.2e}  {"PASS" if e_ok else "FAIL"}')
    print(f'   gradient vs analytic: max abs error {gerr:.2e}  {"PASS" if g_ok else "FAIL"}')
    ok &= e_ok and g_ok

    # 2. Relax 16 jittered, compressed copies of the 4x4 grid back to feasibility at L = 4.
    base = to_arrays(grid(16))
    Ls = 4.0 + 1e-4
    Zs = np.stack([_fit_into(base + np.column_stack([rng.normal(0, .08, (16, 2)), rng.normal(0, .08, 16)]), 3.7)
                   for _ in range(16)])
    t0 = time.time()
    Zr, Er = relaxer_for(precision).relax(Zs, Ls, 0.5 * (1 + 2e-7), steps=1200)
    best = int(np.argmin(Er))
    sol = solve_at(Zr[best], Ls)
    r_ok = sol is not None
    print(f'2. relax 16 copies (n=16, {precision}-bit): min energy {Er.min():.2e} in {time.time() - t0:.1f}s; '
          f'CPU polish feasible: {"PASS" if r_ok else "FAIL"}')
    ok &= r_ok

    # 3. Throughput at a realistic size.
    n, B = 335, 256
    Zs = np.stack([np.column_stack([rng.uniform(.5, 18, n), rng.uniform(.5, 18, n), rng.uniform(-.8, .8, n)])
                   for _ in range(B)])
    rate = {}
    for bits in (32, 64):
        rl = relaxer_for(bits)
        rl.relax(Zs[:4], 18.8, 0.5, steps=5)           # compile
        t0 = time.time()
        rl.relax(Zs, 18.8, 0.5, steps=200, refresh=10**9)
        dt = time.time() - t0
        rate[bits] = 200 / dt
        print(f'3. throughput n=335, batch 256, {bits}-bit: {200 / dt:.0f} Adam steps/s '
              f'({200 * B / dt:.0f} copy-steps/s)')
    print(f'   64-bit is {rate[32] / rate[64]:.1f}x slower than 32-bit on this GPU')

    # 4. V2.27 search-soft: rounded-square energy and gradient, float64, against the NumPy code
    #    (energy) and central differences of it (gradient), for disks, rounded squares and squares.
    B, n, L = 3, 12, 3.4
    Zs = np.stack([np.column_stack([rng.uniform(.4, 3, n), rng.uniform(.4, 3, n), rng.uniform(-1, 1, n)])
                   for _ in range(B)])
    worst_e = worst_g = 0.0
    for r in (0.5, 0.325, 0.125, 0.0):
        E, G, (pi, pj, mask) = energy_tf(Zs, L, 0.5, round_r=r)
        E_np = soft_energy(NumpyOps, Zs, pi, pj, mask, np.full(B, L), 0.5 - r, r)
        worst_e = max(worst_e, float(np.max(np.abs(E - E_np) / np.maximum(np.abs(E_np), 1e-12))))
        for _ in range(12):
            b, i, c = int(rng.integers(B)), int(rng.integers(n)), int(rng.integers(3))
            h = 1e-6
            Zp, Zm = Zs.copy(), Zs.copy()
            Zp[b, i, c] += h
            Zm[b, i, c] -= h
            fd = (soft_energy(NumpyOps, Zp, pi, pj, mask, np.full(B, L), 0.5 - r, r)[b]
                  - soft_energy(NumpyOps, Zm, pi, pj, mask, np.full(B, L), 0.5 - r, r)[b]) / (2 * h)
            worst_g = max(worst_g, abs(float(G[b, i, c]) - fd) / max(1.0, abs(fd)))
    s_ok = worst_e < 1e-9 and worst_g < 1e-4
    print(f'4. search-soft rounded-square energy vs NumPy: max rel error {worst_e:.2e}; gradient vs '
          f'finite differences: max error {worst_g:.2e}  {"PASS" if s_ok else "FAIL"}')
    ok &= s_ok
    print('SELF-TEST ' + ('PASSED' if ok else 'FAILED'))
    return ok
