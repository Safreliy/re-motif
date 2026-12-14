"""Neural Mosaic II. Pure NumPy. Rows indexed by program, example, position."""
import hashlib
import json
from itertools import combinations, product

import numpy as np

STENCILS = np.array([
    [0.42, 0.75, 0.42], [-0.45, 0.85, -0.45], [-0.75, 0.20, 0.75],
    [0.87, 0.38, -0.14], [-0.14, 0.38, 0.87], [0.67, -0.76, 0.12],
    [0.12, -0.76, 0.67], [0.35, 0.92, -0.35],
    [-0.28, 0.93, 0.32], [0.58, 0.66, -0.52],
    [-0.52, 0.66, 0.58], [0.24, -0.55, 0.81],
], dtype=np.float64)
MIX = np.array([[0.84, 0.44, 0.57], [-0.84, 0.44, 0.57],
                [0.57, 0.44, -0.84], [-0.57, 0.44, -0.84]])
SIZES = dict(source=16, val=8, test=16)
SHOTS = dict(source=256, val=32, test=32)


def _programs():
    rng = np.random.Generator(np.random.PCG64(884106))
    local = [c for c in combinations(range(12), 3) if max(c) >= 8]
    rng.shuffle(local)
    local = [tuple(map(int, rng.permutation(c))) for c in local[:40]]
    remote = list(product(range(12), [5, 6, 7], range(4)))
    rng.shuffle(remote)
    return {f: dict(source=p[:16], val=p[16:24], test=p[24:40])
            for f, p in [('local', local), ('remote', remote)]}


PROGRAMS = _programs()


def program_ids(split, family):
    return [f'{family}-{split}-{i:02d}' for i in range(len(PROGRAMS[family][split]))]


def inputs(split, width=16, seed=0, n=32, family='local'):
    if width not in (16, 32) or not 1 <= n <= 4096:
        raise ValueError((width, n))
    p = len(PROGRAMS[family][split])

    def draw(stream, count):
        rng = np.random.Generator(np.random.PCG64(
            [1795002, list(PROGRAMS).index(family), list(SIZES).index(split),
             width, seed, stream]))
        return rng.uniform(-1, 1, (count, p, width)).transpose(1, 0, 2).astype(
            np.float32, order="C")
    return draw(0, n), draw(1, 512)


def _flux(z, taps, d=1):
    u = z * taps[1]
    u[:, d:] += z[:, :-d] * taps[0]
    u[:, :-d] += z[:, d:] * taps[2]
    return u / np.sqrt(1 + u*u)


def teacher(x, split, family='local'):
    z = np.asarray(x, dtype=np.float64).copy()
    assert len(z) == SIZES[split]
    for i, program in enumerate(PROGRAMS[family][split]):
        if family == 'local':
            for tap in program:
                z[i] = _flux(z[i], STENCILS[tap])
        else:
            tap, lag, mix = program
            z[i] = _flux(_flux(z[i], STENCILS[tap]), MIX[mix], lag*z.shape[-1]//16)
    return z.astype(np.float32)


def data(split, width=16, seed=0, n=32, family='local'):
    x, q = inputs(split, width, seed, n, family)
    return x, teacher(x, split, family), q, teacher(q, split, family)


def digest(x):
    return hashlib.sha256(x.astype('<f4', order='C').tobytes()).hexdigest()


def manifest(split, width, family):
    x, q = inputs(split, width, 0, SHOTS[split], family)
    return dict(family=family, split=split, W=width, shots=SHOTS[split], queries=512,
                programs=dict(zip(program_ids(split, family), PROGRAMS[family][split])),
                x=digest(x), q=digest(q), taps=digest(STENCILS), mix=digest(MIX))


def split_hash(split, width, family):
    return hashlib.sha256(json.dumps(manifest(split, width, family),
                                     sort_keys=True).encode()).hexdigest()
