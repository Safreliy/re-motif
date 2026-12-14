"""Paired, crossed bank × program bootstrap. Inputs sorted by seed and ID."""
from functools import lru_cache

import numpy as np


@lru_cache(maxsize=8)
def _weights(banks, programs):
    rng = np.random.Generator(np.random.PCG64(91273))

    def counts(n):
        idx = rng.integers(n, size=(20000, n))
        return np.stack([(idx == i).sum(axis=1) for i in range(n)], axis=1)

    return counts(banks), counts(programs)


def paired(control, transfer):
    x, y = (np.asarray(v, dtype=np.float64) for v in (control, transfer))
    if x.ndim != 2 or x.shape != y.shape or min(x.shape) < 2:
        raise ValueError("Expected two complete aligned [bank, program] matrices")
    if not np.isfinite([x, y]).all() or x.min() <= 0 or y.min() < 0:
        raise ValueError("Nonfinite or invalid NMSE")
    banks, programs = _weights(*x.shape)

    def boot(array):
        return np.einsum('bi,ij,bj->b', banks, array, programs) / array.size

    def ci(array):
        return np.quantile(array, [.025, .975], method='linear').tolist()

    delta = float((x-y).mean())
    relative = delta / float(x.mean())
    d = boot(x-y)
    bounds = ci(d)
    return dict(control=float(x.mean()), transfer=float(y.mean()),
                delta=delta, relative=relative, ci_delta=bounds,
                ci_relative=ci(d/boot(x)), passes=relative >= .10 and bounds[0] > 0)


def self_check():
    # Independent literal indexing, including nonuniform variation along both axes.
    rng = np.random.Generator(np.random.PCG64(91273))
    b = rng.integers(5, size=(20000, 5))
    p = rng.integers(16, size=(20000, 16))
    x = np.arange(1., 81.).reshape(5, 16)/61
    y = np.sqrt(x)*.75
    result = paired(x, y)
    a, c = (z[b[:, :, None], p[:, None, :]].mean(axis=(1, 2)) for z in (x, y))
    np.testing.assert_allclose(result['ci_delta'], np.percentile(a-c, [2.5, 97.5]))
    np.testing.assert_allclose(result['ci_relative'], np.percentile(1-c/a, [2.5, 97.5]))
    assert not paired(x, x)['passes'] and paired(x, x*.8)['passes']
    assert not paired(x, x*.95)['passes']


if __name__ == '__main__':
    self_check()
    print('Crossed bootstrap agrees with literal resampling')
