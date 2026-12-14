"""Fixed one-dimensional filters, independent of the compositional teacher."""
import numpy as np

NAMES = ('median3', 'median5', 'box3', 'gaussian5', 'derivative3', 'laplace3')


def transform(x):
    """Sample axis last. Extend with zeros, return in the original scale."""
    z = np.pad(np.asarray(x, dtype=np.float64), ((0, 0), (0, 0), (2, 2)))
    w = np.lib.stride_tricks.sliding_window_view(z, 5, axis=-1)
    kernel = np.exp(-np.arange(-2, 3, dtype=float)**2 / 2)
    return np.array([
        np.median(w[0, ..., 1:4], axis=-1),
        np.median(w[1], axis=-1),
        w[2, ..., 1:4].mean(axis=-1),
        (w[3] * (kernel/kernel.sum())).sum(axis=-1),
        (w[4, ..., 3] - w[4, ..., 1]) / 2,
        (w[5, ..., 1] - 2*w[5, ..., 2] + w[5, ..., 3]) / 4,
    ], dtype=np.float32)


def data(split='filters', width=16, seed=0, n=32):
    if split != 'filters' or width != 16 or n != 32:
        raise ValueError('Fixed exploratory slice: filters, W16, n32')

    def draw(stream, count):
        rng = np.random.Generator(np.random.PCG64([988761, width, seed, stream]))
        return rng.uniform(-1, 1, (len(NAMES), count, width)).astype(np.float32)

    x, xe = draw(0, n), draw(1, 512)
    return x, transform(x), xe, transform(xe)
