"""Width-independent synthetic task with held-out triples of local transforms."""
from itertools import product

import numpy as np

INPUT_DIM = 32
OUTPUT_DIM = 4
PROGRAMS = np.array(list(product(range(4), repeat=3)))
HELD_OUT = PROGRAMS.sum(axis=1) % 4 == 0


def apply_op(z, op):
    """Operate independently on each four-channel site, using simultaneous updates."""
    if op == 0:
        return 0.65 * z + 0.85 * np.tanh(np.roll(z, 1, axis=-1))
    if op == 1:
        return 0.65 * z - 0.85 * np.tanh(z[..., [1, 0, 3, 2]])
    if op == 2:
        return np.tanh(z) + 0.55 * z[..., [2, 1, 3, 0]]
    if op == 3:
        return z * (1 + 0.6 * np.tanh(np.roll(z, -1, axis=-1)))
    raise ValueError(op)


def scores(sites, programs):
    z = sites.astype(np.float64, copy=True)
    for ops in programs.T:
        for op in range(4):
            mask = ops == op
            z[mask] = apply_op(z[mask], op)
    return (z.sum(axis=1) / np.sqrt(5)).astype(np.float32)


def _sample(rng, n, pool):
    if n <= 0:
        raise ValueError("Each split needs a positive sample count")
    # Rotating through a shuffled pool keeps counts within one for any size.
    programs = pool[rng.permutation(len(pool))[np.arange(n) % len(pool)]]
    rng.shuffle(programs)
    sites = rng.standard_normal((n, 5, 4), dtype=np.float32)
    tags = np.eye(4, dtype=np.float32)[programs]
    x = np.concatenate((sites.reshape(n, 20), tags.reshape(n, 12)), axis=1)
    return x, scores(sites, programs)


def make_arrays(seed=0, n_train=32768, n_eval=4096):
    streams = np.random.SeedSequence(seed).spawn(4)
    return {
        name: _sample(np.random.default_rng(stream), n_train if name == "train" else n_eval,
                      PROGRAMS[HELD_OUT if name == "ood" else ~HELD_OUT])
        for stream, name in zip(streams, ("train", "val", "test", "ood"))
    }


def make_data(seed=0, n_train=32768, n_eval=4096):
    import torch
    return {name: (torch.from_numpy(x), torch.from_numpy(y))
            for name, (x, y) in make_arrays(seed, n_train, n_eval).items()}
