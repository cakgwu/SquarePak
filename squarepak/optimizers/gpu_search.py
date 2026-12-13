"""TensorFlow batched differentiable rotated-square packing search.

Candidate creation, SAT penalty, compression, gradient updates, perturbation and
ranking run as TensorFlow GPU ops. CPU float64 SAT validation is authoritative.
"""
import time
from dataclasses import dataclass

import numpy as np

from squarepak.geometry.core import enclosing_side, normalize
from squarepak.models import Packing, Square
from squarepak.validation.checks import validate


@dataclass(frozen=True)
class GPUResult:
    """Outcome of search_gpu.

    Attributes:
        packing (Packing): best validated packing (the start if none was better).
        device (str): TensorFlow device used, "/GPU:0" or "/CPU:0".
        evaluations (int): batch x steps.
        certified (int): checkpoint states that passed the exact float64 check.
        best_side (float): side of packing.
        elapsed_seconds (float): wall time.
    """
    packing: Packing
    device: str
    evaluations: int
    certified: int
    best_side: float
    elapsed_seconds: float


def gpu_available():
    """Whether TensorFlow is installed and sees a GPU.

    Returns:
        bool: True if at least one GPU is visible.
    """
    try:
        # Lazy import: TensorFlow is optional and slow to load, and CPU worker processes must not load it.
        import tensorflow as tf
        return bool(tf.config.list_physical_devices('GPU'))
    except ImportError:
        return False


def search_gpu(start: Packing, batch=128, steps=2000, seed=2026,
               learning_rate=0.015, penalty=25.0, check_every=100,
               noise=0.025, require_gpu=True):
    """Batched gradient search on the GPU (float32); only exactly validated states are kept.

    Pairwise overlap tensors use O(batch x n x n) memory; reduce batch for large n.

    Args:
        start (Packing): a valid starting packing.
        batch (int): copies optimized together, >= 1 (<= 64 for n > 200). Defaults to 128.
        steps (int): Adam steps, >= 1. Defaults to 2000.
        seed (int): random seed. Defaults to 2026.
        learning_rate (float): Adam learning rate, > 0. Defaults to 0.015.
        penalty (float): weight of the overlap penalty, > 0. Defaults to 25.0.
        check_every (int): steps between exact checks of all copies, >= 1. Defaults to 100.
        noise (float): perturbation amplitude, decaying to 0. Defaults to 0.025.
        require_gpu (bool): refuse to run without a GPU. Defaults to True.

    Returns:
        GPUResult: the best validated packing and counters.

    Raises:
        ValueError: for an invalid start or settings, or a batch too large for n.
        RuntimeError: if require_gpu is True and no GPU is found.
    """
    if not validate(start, tolerance=0).valid:
        raise ValueError('Initial packing must be valid')
    if batch < 1 or steps < 1 or check_every < 1 or penalty <= 0 or learning_rate <= 0:
        raise ValueError('Invalid GPU search settings')
    # Lazy import: TensorFlow is optional and slow to load, and CPU worker processes must not load it.
    import tensorflow as tf
    devices = tf.config.list_physical_devices('GPU')
    if require_gpu and not devices:
        raise RuntimeError('No TensorFlow GPU found; refusing silent CPU fallback')
    device = '/GPU:0' if devices else '/CPU:0'
    n = start.n
    if n > 200 and batch > 64:
        raise ValueError('For n>200 use --batch <=64 to limit O(batch*n^2) memory')
    baseline = np.array([(s.x,s.y,s.angle) for s in start.squares], np.float32)
    rng = np.random.RandomState(seed)
    seeds = np.broadcast_to(baseline, (batch,n,3)).copy()
    if batch > 1:
        seeds[1:,:,:2] += rng.normal(0, .12, (batch-1,n,2)).astype(np.float32)
        seeds[1:,:,2] += rng.normal(0, .08, (batch-1,n)).astype(np.float32)
    best = start
    best_side = enclosing_side(start)
    certified = 0
    start_time = time.perf_counter()
    with tf.device(device):
        tf.random.set_seed(seed)
        z = tf.Variable(tf.constant(seeds), trainable=True)
        optimizer = tf.keras.optimizers.Adam(learning_rate=learning_rate)
        upper = tf.constant(np.triu(np.ones((n,n),np.float32),1),tf.float32)

        @tf.function
        def objective():
            """Energy of every copy: side + penalty x sum of squared pair penetrations.

            Returns:
                tuple[tf.Tensor, tf.Tensor, tf.Tensor]: (energy, side, pair penalty), each of shape (batch,).
            """
            xy=z[:,:,:2]
            theta=z[:,:,2]
            c=tf.cos(theta); s=tf.sin(theta)
            radius=.5*(tf.abs(c)+tf.abs(s))
            lo=tf.reduce_min(xy-radius[:,:,None],axis=1)
            hi=tf.reduce_max(xy+radius[:,:,None],axis=1)
            side=tf.reduce_max(hi-lo,axis=1)
            # Local axes of square i; the other square's axes follow by transpose.
            delta=xy[:,:,None,:]-xy[:,None,:,:]
            axis0=tf.stack([c,s],axis=-1)
            axis1=tf.stack([-s,c],axis=-1)
            proj0=tf.abs(tf.reduce_sum(delta*axis0[:,:,None,:],axis=-1))
            proj1=tf.abs(tf.reduce_sum(delta*axis1[:,:,None,:],axis=-1))
            angle_delta=theta[:,:,None]-theta[:,None,:]
            depth=.5+.5*(tf.abs(tf.cos(angle_delta))+tf.abs(tf.sin(angle_delta)))
            gap_i=tf.minimum(depth-proj0,depth-proj1)
            penetration=tf.minimum(gap_i,tf.transpose(gap_i,[0,2,1]))
            violation=tf.nn.relu(penetration)*upper[None,:,:]
            pair_penalty=tf.reduce_sum(tf.square(violation),axis=[1,2])
            # Favor small bounds, with strong pressure to eliminate overlap.
            energy=side+penalty*pair_penalty
            return energy,side,pair_penalty

        @tf.function
        def train_step():
            """One Adam step on the summed energy (gradients clipped to [-10, 10]).

            Returns:
                tuple[tf.Tensor, tf.Tensor]: (side, pair penalty) per copy before the step.
            """
            with tf.GradientTape() as tape:
                energy,side,pairs=objective()
                loss=tf.reduce_sum(energy)
            grad=tape.gradient(loss,z)
            grad=tf.clip_by_value(grad,-10.,10.)
            optimizer.apply_gradients([(grad,z)])
            return side,pairs

        for step in range(steps):
            train_step()
            if noise and (step+1)%max(10,check_every//2)==0:
                amplitude=noise*(1.0-(step/steps))
                # Perturbation stays on device; do not transfer full states to CPU.
                z.assign_add(tf.random.normal(tf.shape(z),stddev=amplitude))
            if (step+1)%check_every == 0 or step == steps-1:
                # Only checkpoints cross the PCIe boundary; CPU SAT is authoritative.
                states=z.numpy()
                for i in range(batch):
                    p=Packing.from_squares((Square(float(x),float(y),float(a)) for x,y,a in states[i]),
                                           'v16-gpu-seed-%d-step-%d-chain-%d'%(seed,step+1,i))
                    result=validate(p,tolerance=0.0)
                    if result.valid:
                        certified+=1
                        if result.side < best_side-1e-8:
                            best=normalize(p)
                            best_side=result.side
    return GPUResult(best,device,batch*steps,certified,best_side,time.perf_counter()-start_time)
