import time, numpy as np
from squarepak.optimizers.basin_tf import Relaxer, setup_gpu

'''
For search-basin, yes: 256 by default, set with --batch. Each round makes 256 perturbed copies of your best packing for one puzzle, and the GPU relaxes them all at once.

search-band is different. Its GPU batch is however many layouts held all n squares that round, which is at most --candidates (default 30). Often it’s fewer, since some blueprints come up short. Building layouts on the CPU is the slow part there, so a bigger GPU batch wouldn’t help much.

Unlike a CNN batch, these copies are independent attempts at the same puzzle, not different training examples. Each has its own loss and its own result, and the losses are never averaged into one gradient step. The GPU computes them in parallel because the math for each copy is identical.

For tuning search-basin:

Bigger --batch (e.g. 512) gives more attempts per round. VRAM isn’t an issue: even n=1000 × 512 copies is well under 1 GB on your 24 GB card. But each round takes longer, and only the best --polish (default 15) still go to the CPU.
Smaller --batch gives more rounds, so the target side and perturbations change more often.

The self-test’s throughput line, in copy-steps per second, shows how well the 3090 is being used. If doubling the batch doesn’t double the time per round, the bigger batch is nearly free.

Memory would allow a few thousand copies even at n=1000, but memory isn’t what limits you. Speed is.

Memory estimate. Each copy needs its positions plus, for every nearby pair of squares, the intermediate values TensorFlow keeps for the gradient. That’s roughly 50–60 numbers per pair, with about 8 pairs per square:

n	per copy	copies in ~20 GB usable
335	about 0.8 MB	about 20,000
1000	about 2.5 MB	about 8,000

These are rough figures, since TensorFlow adds its own overhead. Even so, you’d run out of patience long before VRAM.

What actually limits it:

The GPU’s compute fills up. Up to a point, doubling the batch costs little extra time. Past that, time per round grows in step with the batch, so you get no more copy-steps per second, just longer rounds.
The CPU neighbour lists. Every 250 steps, the CPU rebuilds the list of nearby pairs for every copy. At thousands of copies times hundreds of squares, that takes seconds, and the GPU waits.
Only the best 15 get polished. A batch of 4,096 still sends just --polish copies to the CPU, so a huge batch mostly buys a slightly better top 15.
'''

setup_gpu()
n, L = 335, 18.8
rng = np.random.default_rng(0)
r = Relaxer()
for B in (256, 512, 1024, 2048, 4096):
    Z = np.stack([np.column_stack([rng.uniform(.5, 18, n), rng.uniform(.5, 18, n),
                                   rng.uniform(-.8, .8, n)]) for _ in range(B)])
    r.relax(Z[:4], L, 0.5, steps=5)                  # warm-up / compile
    t = time.time(); r.relax(Z, L, 0.5, steps=200)
    dt = time.time() - t
    print(f"batch {B:5d}: {dt:6.1f}s for 200 steps, {200 * B / dt:9.0f} copy-steps/s")