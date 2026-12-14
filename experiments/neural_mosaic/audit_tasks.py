"""Run with python -m experiments.neural_mosaic.audit_tasks [--after-lock]."""
import argparse
import hashlib
import json

import numpy as np

from .tasks import PROGRAMS, STENCILS, inputs, teacher


def reach(width, geometry, depth=4):
    """Rows are destinations. No use of the network implementation."""
    r = np.eye(width, dtype=bool)
    i = np.arange(width)
    for t in range(depth):
        if geometry == "A":
            partner = (i + np.where((i+t) % 2, -1, 1)) % width
            r = r | r[partner]
        elif geometry == "B":
            old = r.copy()
            r[:-1] |= old[1:]
            r[1:] |= old[:-1]
        elif geometry == "C":
            r[:] = True
        else:
            raise ValueError(geometry)
    return r


def witness(x, program):
    """An explicit L=4 B approximation with at most 12 types per function.

    Compensate for sqrt(port count) at each destination, split main
    diagonal evenly across the adjacent tiles. Only for regular programs.
    """
    w = x.shape[-1]
    count = np.full(w, 2.)
    count[[0, -1]] = 1
    scale = count**0.5
    types = []
    # Mild near-linear pass, two tanh approximations in scaled coordinates,
    # then output at unit scale. Chosen analytically before inspecting errors.
    prev = 1.
    for coeff, gain in zip([[0., 1., 0.], *STENCILS[list(program)]],
                           [.10, 1.15, 1.15, 1.]):
        left, centre, right = np.asarray(coeff) * (gain / prev)
        tiles = np.empty((w-1, 2, 2))
        tiles[:, 0, 0] = centre / scale[:-1]
        tiles[:, 0, 1] = right * scale[:-1]
        tiles[:, 1, 0] = left * scale[1:]
        tiles[:, 1, 1] = centre / scale[1:]
        types.append(tiles)
        prev = gain
    bank, ids = np.unique(np.stack(types).reshape(-1, 4), axis=0, return_inverse=True)
    z = x.astype(np.float64)
    for row in ids.reshape(4, -1):
        a, b, c, d = bank[row].T
        s = np.zeros_like(z)
        s[:, :-1] += a*z[:, :-1] + b*z[:, 1:]
        s[:, 1:] += c*z[:, :-1] + d*z[:, 1:]
        z = np.tanh(s / scale)
    return z, len(bank)


def audit(after_lock=False):
    groups = [tuple(sorted(p)) for s in ('source', 'val', 'test') for p in PROGRAMS[s]]
    assert len(groups) == len(set(groups)) == 40
    assert set(np.ravel(PROGRAMS['source'])) == set(range(len(STENCILS)))
    result = dict(programs=PROGRAMS, widths={})
    for w in (16, 32):
        radius = np.abs(np.subtract.outer(np.arange(w), np.arange(w))) <= 3
        out = result['widths'][w] = {}
        for geo in 'ABC':
            assert np.all(reach(w, geo)[radius])
        common = np.random.Generator(np.random.PCG64(719)).uniform(-1, 1, (1, 64, w))
        seen = set()
        total = 0
        signature = []
        for split, progs in PROGRAMS.items():
            n = {'source': 256, 'val': 1024}.get(split, 128)
            x, xe = inputs(split, w, 0, n)
            for a in (x, xe):
                total += a.shape[0]*a.shape[1]
                seen.update(row.tobytes() for row in a.reshape(-1, w))
            entry = out[split] = dict(
                train_sha256=hashlib.sha256(x.tobytes()).hexdigest(),
                eval_sha256=hashlib.sha256(xe.tobytes()).hexdigest())
            # Before lock only public synthetic probes, no held-out labels.
            probe = teacher(common, split)
            np.testing.assert_array_equal(-probe, teacher(-common, split))
            signature.extend(probe)
            if split in ('source', 'val') or (after_lock and split == 'test'):
                y = teacher(xe, split).astype(float)
                err = []
                for i, p in enumerate(progs):
                    pred, k = witness(xe[i], p)
                    assert k <= 12
                    err.append(float(np.sum((pred-y[i])**2) / np.sum(y[i]**2)))
                entry['witness_nmse'] = err
        assert total == len(seen)
        out['distinct_rows'] = total
        out['minimum_probe_rms'] = min(float(np.mean((a-b)**2)**.5)
                                       for i, a in enumerate(signature) for b in signature[:i])
        assert out['minimum_probe_rms'] > 1e-4
    return result


if __name__ == '__main__':
    ap = argparse.ArgumentParser()
    ap.add_argument('--after-lock', action='store_true')
    print(json.dumps(audit(ap.parse_args().after_lock), indent=2))
