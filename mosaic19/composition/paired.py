"""Paired document bootstrap, exhaustive for pilot-sized groups."""
from itertools import product
import random
import numpy as np


def samples(n):
    if n==4:
        return np.asarray(list(product(range(n),repeat=n)))
    # Protocol technical dev, ordered by ID 300000..300016. network_full176
    # reports docs on the first six even indices, Python on the rest.
    if n!=17:
        raise ValueError('Expected four pilot or 17 technical dev documents')
    docs=list(range(0,12,2))
    strata=[docs,[j for j in range(n) if j not in docs]]
    rng=random.Random(1919)
    return np.asarray([[rng.choice(g) for g in strata for _ in g] for _ in range(5000)])


def bounds(delta):
    if len(delta)==256:
        return np.sort(delta)[[6,249]]
    return np.sort(delta)[[125,4874]]
