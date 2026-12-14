"""Audit structural reach against functional dependencies, without fitting."""
import json
from pathlib import Path

import numpy as np

from .audit_tasks import dependency
from .graph import Graph
from .tasks import PROGRAMS, program_ids


def reach(g):
    """Boolean propagation through actual edges; compare to shortest-path report."""
    states = [np.eye(g.width, dtype=bool)]
    for layer in g.layers:
        edges = np.zeros((layer['width_out'], layer['width_in']), dtype=bool)
        for src, dst, *_ in layer['edges']:
            edges[dst,src] = True
        assert edges.any(0).all() and edges.any(1).all()
        r = edges @ states[-1]
        if layer['skip']:
            r |= states[-2]
        states.append(r)
    paths = g.metrics()['shortest']
    assert np.array_equal(states[-1], [[d is not None for d in row] for row in paths])
    return states[-1]


def coverage(name, w, depth, seed):
    r = reach(Graph(name, w, depth, layout_seed=seed))
    missing = {}
    required = {}
    for family, programs in PROGRAMS.items():
        for split in ('val', 'test'):
            for pid, prog in zip(program_ids(split, family), programs[split]):
                mask = dependency(w, family, prog)
                required[pid] = int(mask.sum())
                missing[pid] = int((mask & ~r).sum())
                if name == 'dilate':
                    assert not missing[pid], (pid, w, depth)
    return dict(geometry=name, W=w, L=depth, layout_seed=seed, reach=int(r.sum()),
                required=required, missing=missing)


def main():
    path = Path('docs/mosaic2/audit.json')
    groups = json.loads(path.read_text())['groups']
    keys = {(g['geometry'],g['W'],g['L'],
             1000+int(b) if g['geometry'] in ('bridge','perm') else 0)
            for g in groups if g['method']=='transfer' for b in g['by_seed']}
    result = [coverage(*key) for key in sorted(keys)]
    Path('docs/mosaic2/audit_paths.json').write_text(json.dumps(result,indent=2)+'\n')


if __name__ == '__main__':
    main()
