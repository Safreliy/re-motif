"""Independent three-step finite-difference programs for Neural Mosaic.

All arrays returned by data() use [program, example, position].
No code here depends on PyTorch or on the model under test.
"""
from itertools import combinations

import numpy as np

# Left, centre, right. Finite differences, averaging and directional transport.
STENCILS = np.array([
    [0.42, 0.75, 0.42],
    [-0.45, 0.85, -0.45],
    [-0.75, 0.20, 0.75],
    [0.87, 0.38, -0.14],
    [-0.14, 0.38, 0.87],
    [0.67, -0.76, 0.12],
    [0.12, -0.76, 0.67],
    [0.35, 0.92, -0.35],
], dtype=np.float64)


def _programs():
    rng = np.random.Generator(np.random.PCG64(93174))
    groups = list(combinations(range(len(STENCILS)), 3))
    rng.shuffle(groups)
    seq = tuple(tuple(map(int, rng.permutation(g))) for g in groups[:40])
    return dict(source=seq[:16], val=seq[16:24], test=seq[24:],
                irregular=tuple(range(16)))


PROGRAMS = _programs()


def coefficients(split, width):
    """Per program, round and column, a 3-tap local operator."""
    if split == "irregular":
        rng = np.random.Generator(np.random.PCG64([71482, width]))
        a = rng.standard_normal((16, 3, width, 3))
        return a / np.linalg.norm(a, axis=-1, keepdims=True)
    a = STENCILS[np.asarray(PROGRAMS[split])]
    return np.broadcast_to(a[:, :, None], (len(a), 3, width, 3))


def teacher(x, split):
    """Smooth saturating flux u / sqrt(1 + u²), zero exterior values."""
    z = np.asarray(x, dtype=np.float64)
    for c in coefficients(split, z.shape[-1]).transpose(1, 0, 2, 3):
        u = z * c[:, None, :, 1]
        u[:, :, 1:] += z[:, :, :-1] * c[:, None, 1:, 0]
        u[:, :, :-1] += z[:, :, 1:] * c[:, None, :-1, 2]
        z = u / np.sqrt(1.0 + u*u)
    return z.astype(np.float32)


def inputs(split, width=16, seed=0, n=32):
    if width < 2 or not 1 <= n <= 4096:
        raise ValueError("Need width >= 2 and 1 <= n <= 4096")
    p = len(PROGRAMS[split])

    def draw(stream, count):
        rng = np.random.Generator(np.random.PCG64(
            [415133, list(PROGRAMS).index(split), width, seed, stream]))
        # Example-major generation makes smaller sets exact prefixes.
        return rng.uniform(-1, 1, (count, p, width)).transpose(1, 0, 2).astype(
            np.float32, order="C")

    return draw(0, n), draw(1, 512)


def data(split, width=16, seed=0, n=32):
    x, xe = inputs(split, width, seed, n)
    return x, teacher(x, split), xe, teacher(xe, split)
