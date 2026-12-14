"""From repository root: python -m experiments.mosaic2.audit_tasks [--write]."""
import hashlib
import json
import sys
from pathlib import Path

import numpy as np

from experiments.neural_mosaic import filters, tasks as old
from . import tasks as t


def dependency(width, family, program):
    """Boolean [dest, source] required by the teacher, respecting both boundaries."""
    d = np.abs(np.subtract.outer(np.arange(width), np.arange(width)))
    if family == "local":
        return d <= 3
    lag = program[1] * width // 16
    return ((d == lag) | (d == 0)) @ (d <= 1)


def audit():
    assert np.array_equal(old.STENCILS, t.STENCILS[:8])
    local = [tuple(sorted(p)) for bank in [old.PROGRAMS, t.PROGRAMS['local']]
             for s in t.SIZES for p in bank[s]]
    assert len(set(local)) == len(local) == 80
    remote = [p for ps in t.PROGRAMS['remote'].values() for p in ps]
    assert len(set(remote)) == len(remote) == 40
    out = dict(generator_sha256=hashlib.sha256(Path(t.__file__).read_bytes()).hexdigest())
    for w in (16, 32):
        rows, sig = set(), []
        probe = np.random.Generator(np.random.PCG64(13816)).uniform(-1, 1, (1, 64, w))

        def register(x, q):
            for a in (x, q):
                size = len(rows) + a.size // w
                rows.update(v.tobytes() for v in a.reshape(-1, w))
                assert len(rows) == size

        for s in old.PROGRAMS:
            register(*old.inputs(s, w, 0, dict(source=256, val=1024).get(s, 128)))
            sig.extend(old.teacher(probe, s))
        if w == 16:
            register(*filters.data()[::2])
            sig.extend(filters.transform(np.repeat(probe, 6, axis=0)))
        result = out[str(w)] = dict(old_rows=len(rows), splits={})
        for f in t.PROGRAMS:
            for s, n in t.SIZES.items():
                register(*t.inputs(s, w, 0, t.SHOTS[s], f))
                common = np.repeat(probe, n, axis=0)
                y = t.teacher(common, s, f)
                np.testing.assert_array_equal(y, -t.teacher(-common, s, f))
                sig.extend(y)
                impulse = t.teacher(np.repeat(np.eye(w)[None], n, axis=0), s, f)
                missing = []
                d = np.abs(np.subtract.outer(np.arange(w), np.arange(w)))
                for response, prog in zip(impulse, t.PROGRAMS[f][s]):
                    required = dependency(w, f, prog)
                    assert not (response.T[~required] != 0).any()
                    assert (response.T[required] != 0).all()
                    missing.append(int((required & (d > 4)).sum()))
                    assert (missing[-1] > 0) == (f == 'remote')
                result['splits'][f + '-' + s] = dict(
                    **t.manifest(s, w, f), split_hash=t.split_hash(s, w, f),
                    missing_pairs_B4=missing)
        result.update(unique_rows=len(rows), unique_functions=len(sig),
                      min_probe_rms=min(float(np.mean((a-b)**2)**.5)
                                        for i, a in enumerate(sig) for b in sig[:i]))
        assert result['min_probe_rms'] > 1e-4
    return out


if __name__ == '__main__':
    path = Path('docs/mosaic2/splits.json')
    data = audit()
    if '--write' in sys.argv:
        path.write_text(json.dumps(data, indent=2) + '\n')
    else:
        assert json.loads(path.read_text()) == json.loads(json.dumps(data))
    for w in ('16', '32'):
        print(w, {k: v for k, v in data[w].items() if k != 'splits'})
