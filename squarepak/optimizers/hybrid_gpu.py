"""V1.7 GPU hybrid: vectorized differentiable SAT, Adam, evolutionary restarts.

Only CPU float64 SAT-validated candidates may enter the portfolio. No external
packing datasets are used. Compatible with TensorFlow 2.10 / Python 3.10.
"""
from dataclasses import dataclass
import math
import time
import numpy as np
from squarepak.models import Packing, Square
from squarepak.validation.checks import validate
from squarepak.geometry.core import normalize
from squarepak.optimizers.repair import repair_candidate, max_penetration
from squarepak.optimizers.compact_repair import select_repair_candidates, repair_with_restarts


@dataclass(frozen=True)
class HybridResult:
    packing: Packing
    device: str
    evaluations: int
    checked: int
    feasible: int
    best_side: float
    best_candidate_side: float
    min_overlap_penalty: float
    elapsed_seconds: float
    generations: int
    repair_attempts: int = 0
    repaired_feasible: int = 0
    best_repaired_side: float = math.inf
    min_max_penetration: float = math.inf
    repair_restarts: int = 0


def packing_from_state(state, source):
    return Packing.from_squares((Square(float(x), float(y), float(a)) for x, y, a in state), source)


def search_hybrid(start, batch=128, steps=3000, seed=2026, lr=0.012,
                  penalty=30.0, check_every=100, evolve_every=200,
                  elite_fraction=0.20, mutation=0.08, require_gpu=True,
                  repair_top=8, repair_passes=3, repair_maxiter=180,
                  compact_repair=False, repair_restarts=3, repair_jitter=0.012):
    """GPU Adam plus elite-selection/recombination/mutation in TensorFlow.

    Uses a vectorized separating-axis theorem (SAT) overlap surrogate. The
    optimizer searches over square centers and angles, with the enclosing
    side inferred from their bounds. Infeasible states never replace incumbent.
    """
    if not validate(start, tolerance=0.0).valid:
        raise ValueError('Initial packing must be valid')
    if not (batch >= 2 and steps >= 1 and lr > 0 and penalty > 0 and
            check_every >= 1 and evolve_every >= 1 and 0 < elite_fraction < 1 and mutation >= 0):
        raise ValueError('Invalid hybrid settings')
    import tensorflow as tf
    devices = tf.config.list_physical_devices('GPU')
    if require_gpu and not devices:
        raise RuntimeError('No TensorFlow GPU detected; use --allow-cpu for a CPU smoke test')
    device = '/GPU:0' if devices else '/CPU:0'
    n = start.n
    if batch * n * n > 2_000_000:
        raise ValueError('Batch*n*n too large for safe dense SAT; reduce --batch')
    initial = np.asarray([(s.x, s.y, s.angle) for s in start.squares], dtype=np.float32)
    initial = np.broadcast_to(initial, (batch, n, 3)).copy()
    best = start
    best_side = validate(start, tolerance=0.0).side
    feasible = checked = generations = 0
    repair_attempts = repaired_feasible = 0
    restart_total = 0
    best_repaired_side = min_max_penetration = math.inf
    min_penalty = math.inf
    best_candidate_side = math.inf
    t0 = time.perf_counter()
    with tf.device(device):
        tf.random.set_seed(seed)
        z = tf.Variable(initial, trainable=True)
        # The first chain is a protected, unperturbed baseline; other chains
        # explore progressively larger positional and angular perturbations.
        spread = tf.reshape(tf.linspace(0.0, 0.32, batch), (batch, 1, 1))
        jitter = tf.random.normal((batch, n, 3), dtype=tf.float32)
        z.assign_add(jitter * spread)
        opt = tf.keras.optimizers.Adam(learning_rate=lr)
        mask = tf.constant(np.triu(np.ones((n, n), dtype=np.float32), 1))

        @tf.function
        def objective(states):
            xy = states[:, :, :2]
            theta = states[:, :, 2]
            c, s = tf.cos(theta), tf.sin(theta)
            radius = .5 * (tf.abs(c) + tf.abs(s))
            lo = tf.reduce_min(xy - radius[:, :, None], axis=1)
            hi = tf.reduce_max(xy + radius[:, :, None], axis=1)
            side = tf.reduce_max(hi - lo, axis=1)
            delta = xy[:, :, None, :] - xy[:, None, :, :]
            ax0 = tf.stack((c, s), axis=-1)
            ax1 = tf.stack((-s, c), axis=-1)
            d0 = tf.abs(tf.reduce_sum(delta * ax0[:, :, None, :], axis=-1))
            d1 = tf.abs(tf.reduce_sum(delta * ax1[:, :, None, :], axis=-1))
            dt = theta[:, :, None] - theta[:, None, :]
            r = .5 + .5 * (tf.abs(tf.cos(dt)) + tf.abs(tf.sin(dt)))
            # SAT penetration is the minimum of the four separating axes.
            gap = tf.minimum(r - d0, r - d1)
            penetration = tf.minimum(gap, tf.transpose(gap, (0, 2, 1)))
            overlap = tf.nn.relu(penetration) * mask[None, :, :]
            overlaps = tf.reduce_sum(tf.square(overlap), axis=(1, 2))
            return side + penalty * overlaps, side, overlaps

        @tf.function
        def gradient_step():
            with tf.GradientTape() as tape:
                energies, _, _ = objective(z)
                loss = tf.reduce_sum(energies)
            grads = tape.gradient(loss, z)
            grads = tf.clip_by_value(grads, -5.0, 5.0)
            opt.apply_gradients(((grads, z),))

        @tf.function
        def evolve():
            energies, _, _ = objective(z)
            elite_count = tf.maximum(1, tf.cast(tf.math.ceil(batch * elite_fraction), tf.int32))
            elite_ids = tf.argsort(energies)[:elite_count]
            elites = tf.gather(z, elite_ids)
            # Keep elites; remaining chains inherit full parent layouts,
            # not per-square crossovers that destroy valid spatial structure.
            child_count = batch - elite_count
            parents = tf.random.uniform((child_count,), maxval=elite_count, dtype=tf.int32)
            offspring = tf.gather(elites, parents)
            noise = tf.random.normal(tf.shape(offspring), stddev=mutation)
            # Randomly perturb whole blocks to explore new contact graphs.
            block_mask = tf.cast(tf.random.uniform((child_count, n, 1)) < .35, tf.float32)
            block_shift = tf.random.normal((child_count, 1, 3), stddev=mutation * 1.5)
            offspring = offspring + noise + block_mask * block_shift
            z.assign(tf.concat((elites, offspring), axis=0))

        for step in range(1, steps + 1):
            gradient_step()
            if step % evolve_every == 0:
                evolve()
                # Adam's momentum is retained; evolutionary jumps deliberately
                # perturb the search while avoiding a Python-side tensor loop.
                generations += 1
            if step % check_every == 0 or step == steps:
                energy, sides, overlaps = objective(z)
                sides_np = sides.numpy()
                overlaps_np = overlaps.numpy()
                min_penalty = min(min_penalty, float(np.min(overlaps_np)))
                best_candidate_side = min(best_candidate_side, float(np.min(sides_np)))
                # Check low-overlap states first, but include all candidates
                # so that the CPU validator is the authoritative judge.
                states = z.numpy()
                order = np.argsort(overlaps_np)
                for idx in order:
                    checked += 1
                    p = packing_from_state(states[idx], 'v17-hybrid-seed-%d-step-%d-chain-%d' % (seed, step, idx))
                    check = validate(p, tolerance=0.0)
                    if check.valid:
                        feasible += 1
                        if check.side < best_side - 1e-8:
                            best = normalize(p)
                            best_side = check.side
                # CPU repair only the most promising low-overlap GPU states.
                # Always validate independently before updating the portfolio.
                if compact_repair:
                    candidate_ids=select_repair_candidates(states,sides_np,overlaps_np,best_side,repair_top)
                else:
                    candidate_ids=np.lexsort((sides_np,overlaps_np))[:repair_top]
                for idx in candidate_ids:
                    if compact_repair:
                        r,valid_count,attempt_count=repair_with_restarts(
                            states[idx],incumbent_side=best_side,
                            attempts=repair_restarts,perturbation=repair_jitter,
                            passes=repair_passes,maxiter=repair_maxiter,
                            seed=seed*1000003+step*131+int(idx))
                        repair_attempts+=attempt_count
                        restart_total+=attempt_count
                        repaired_feasible+=valid_count
                        min_max_penetration=min(min_max_penetration,max_penetration(states[idx]))
                        if r is None:
                            continue
                    else:
                        repair_attempts+=1
                        r=repair_candidate(states[idx],incumbent_side=best_side,
                                           passes=repair_passes,maxiter=repair_maxiter)
                        min_max_penetration=min(min_max_penetration,r.initial_max_penetration)
                        if r.valid:
                            repaired_feasible+=1
                        else:
                            continue
                    best_repaired_side=min(best_repaired_side,r.final_side)
                    if r.final_side < best_side - 1e-8:
                        best=r.packing
                        best_side=r.final_side
    return HybridResult(best, device, batch * steps, checked, feasible, best_side,
                        best_candidate_side, min_penalty, time.perf_counter() - t0, generations,
                        repair_attempts,repaired_feasible,best_repaired_side,min_max_penetration,restart_total)
