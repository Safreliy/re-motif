"""Independent scalar replay of an exported hard map, no PyTorch required."""
import argparse
import json
import math
from pathlib import Path


ROOT = Path(__file__).resolve().parents[2]
MODELS = ROOT / 'docs/mosaic2/models'


def require(condition, msg):
    if not condition:
        raise ValueError(msg)


def vector(values, n):
    require(len(values) == n and all(type(v) in (float, int) and math.isfinite(v)
                                     for v in values), 'Invalid vector')
    return values


def index(i, n):
    require(type(i) is int and 0 <= i < n, f'Index {i} outside [0,{n})')
    return i


def decode(m):
    """Decode each scalar separately, including parallel edges and fixed skips."""
    graph, bank, ids = m['graph'], m['bank'], m['indices']
    w = graph['width']
    require(w == m['config']['width'] and w > 0, 'Input width')
    slots, coord = graph['slots'], graph['coefficients']
    require(len(coord) == len(slots) > 0, 'Edge arrays')
    if bank is not None:
        require(len(bank) == m['config']['k'], 'Bank size')
        for row in bank:
            vector(row, len(bank[0]))
        if m['config']['address']=='patch':
            n = len(slots)//8
            require(n>0 and len(ids)==4*n, 'Patch address count')
            expected = [i//4 for i in range(8*n)]
            for pos, route in enumerate(ids[-n:]):
                expected[pos*8+index(route,8)] = 2*n+pos
            require(expected==slots, 'Patch route mismatch')
            ids = ids[:-n]
        for k in ids:
            index(k, len(bank))
    explicit = m.get('weights')
    if explicit is not None:
        vector(explicit, len(slots))
    seen, layers = set(), []
    for layer in graph['layers']:
        require(layer['width_in'] == w, 'Layer interface')
        n = layer['width_out']
        scale = vector(layer['scale'], n)
        edges = []
        fan = [set() for _ in range(n)]
        for src, dst, e, pid in layer['edges']:
            index(src, w)
            index(dst, n)
            index(e, len(slots))
            require(e not in seen, 'Duplicate edge ID')
            seen.add(e)
            fan[dst].add(pid)
            if bank is None:
                slot, c, weight = -1, -1, explicit[e]
            else:
                slot = index(slots[e], len(ids))
                c = index(coord[e], len(bank[0]))
                weight = bank[ids[slot]][c]
                if explicit is not None:
                    require(weight == explicit[e], f'Decoded weight mismatch {e}')
            edges.append([src, dst, slot, c, weight, 1])
        if layer['skip']:
            require(layers and layers[-1]['width_in'] == n, 'Skip interface')
            edges.extend([i, i, -1, -1, 1, 2] for i in range(n))
        for i, p in enumerate(fan):
            require(p and math.isclose(scale[i], 1/math.sqrt(len(p)+int(layer['skip'])),
                                       rel_tol=1e-6), f'Incoming normalization, column {i}')
        layers.append(dict(edges=edges, scale=scale, width_in=w))
        w = n
    require(len(seen) == len(slots) and w == graph['width'], 'Incomplete graph')
    return layers


def replay(layers, x):
    states = [vector(x, layers[0]['width_in'])]
    for layer in layers:
        terms = [[] for _ in layer['scale']]
        for src, dst, _, _, weight, lag in layer['edges']:
            terms[dst].append(states[-lag][src]*weight)
        states.append([math.tanh(math.fsum(row)*scale)
                       for row, scale in zip(terms, layer['scale'], strict=True)])
    return states[-1]


def verify(m, full=False):
    layers = decode(m)
    w = m['graph']['width']
    max_error = 0.
    require(m['x'], 'No examples')
    for x, target, pred in zip(m['x'], m['y'], m['pred'], strict=True):
        vector(target, w)
        vector(pred, w)
        max_error = max(max_error, *(abs(y-z) for y,z in zip(replay(layers, x), pred, strict=True)))
    require(max_error < 1e-4, f'Output mismatch {max_error}')
    if full:
        import numpy as np
        from experiments.mosaic2 import tasks
        r = m['meta']
        family = r['family']
        split = r['program_id'].split('-')[1]
        require(tasks.split_hash(split, w, family) == r['split_hash'], 'Split hash')
        p = tasks.program_ids(split, family).index(r['program_id'])
        _, _, q, targets = tasks.data(split, w, 0, r['shots'], family)
        n = len(m['x'])
        require(q[p,:n].tolist() == m['x'] and targets[p,:n].tolist() == m['y'], 'Query data')
        y = targets[p].astype(float)
        pred = np.array([replay(layers, x) for x in q[p].tolist()])
        error = ((pred-y)**2).sum()/(y*y).sum()
        require(math.isclose(error, r['nmse'], rel_tol=2e-5, abs_tol=1e-6),
                f'NMSE mismatch {error}')
    return max_error


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('files', type=Path, nargs='*')
    parser.add_argument('--full', action='store_true', help='Regenerate queries and NMSE with NumPy')
    args = parser.parse_args()
    files = args.files or sorted(MODELS.rglob('*.nm2'))
    require(files, 'No exports')
    errors = []
    for path in files:
        try:
            if path.suffix=='.nm2':
                from experiments.mosaic2.export import unpack
                model = unpack(path.read_bytes())
            else:
                model = json.loads(path.read_text(encoding='utf-8'))
            errors.append(verify(model, args.full))
        except Exception as e:
            raise ValueError(f'{path}: {e}') from e
    print(f'{len(errors)} models, max |Δ| = {max(errors):.6g}')


if __name__ == '__main__':
    main()
