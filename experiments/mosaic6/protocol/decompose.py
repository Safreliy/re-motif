"""Post-freeze paired K20 probe decomposition, including all no-op substitutions."""
import argparse
import gzip
import json
from pathlib import Path

import numpy as np

from . import orders
from .panel import read_rows, match
from .raw import check
from .stats import REPEATS, _summarize


def decompose(scores, replay, seeds, order_ids, repeats=REPEATS):
    sequences = [orders()[o] for o in order_ids]
    task_id = np.array([[int(t[1:])-12 for t in seq] for seq in sequences])
    mask = np.ones_like(task_id, dtype=bool)
    mask[:, 0] = False
    eligible = [r for r in scores if r['seed'] in seeds and r['task'] != 'c10all'
                and r['k'] == 20 and r['method'] == 'growth' and r['order'] in [-1]+order_ids]
    check(all(r['phase'] == 'test' for r in eligible), 'expected official rows')
    inners = sorted({r['inner'] for r in eligible}-{'identity'})
    check(len(inners) == 1, 'expected exactly one nonlinear arm')
    table = {(r['inner'], r['seed'], r['order'], r['task']): r for r in eligible}
    labeled = {r['name']: r for r in replay}
    size = 2*len(seeds)*len(order_ids)*7
    check(len(labeled) == len(replay) == size, 'replay coverage')
    check(len(table) == len(eligible) == 2*len(seeds)*(len(order_ids)+1)*8,
          'incomplete or duplicate main rows')
    raw = {}
    counts = {}
    for code, inner in zip(('L', 'N'), ('identity', inners[0])):
        shape = (len(seeds), len(order_ids), 8)
        full, fixed, refit, reset, inherited = [np.zeros(shape) for _ in range(5)]
        for h, seed in enumerate(seeds):
            for k, order in enumerate(order_ids):
                for j, task in enumerate(sequences[k]):
                    if j == 0:
                        continue
                    r = table[inner, seed, order, task]
                    old = table[inner, seed, -1, task]
                    d = labeled[r['name']]
                    match(r, d, ('seed', 'order', 'pos', 'task', 'inner', 'parent_sha', 'npz_sha', 'k'))
                    match(r, old, ('head_sha', 'support_sha', 'probe'))
                    check(r['pos'] == j+1, 'task position')
                    pred = np.frombuffer(bytes.fromhex(d['predictions']), np.uint8).reshape(3, 5, 100)
                    check((pred < 5).all(), 'label range')
                    hit = (pred == np.arange(5)[None, :, None]).sum(axis=(1, 2))
                    check(np.array_equal(hit/5, [d['original'], d['fixed'], d['refit']]),
                          'replay accuracy')
                    check(r['accuracy'][0] == d['original'], 'original accuracy')
                    if not d['inherited_sites']:
                        check((pred == pred[0]).all(), 'unexpected no-op change')
                    full[h, k, j] = d['original']
                    fixed[h, k, j] = d['fixed']
                    refit[h, k, j] = d['refit']
                    reset[h, k, j] = old['accuracy'][0]
                    inherited[h, k, j] = d['inherited_sites']
        raw[code] = {'transfer': full-reset, 'routes': full-refit,
                     'shared': refit-reset, 'fixed': full-fixed, 'head': refit-fixed}
        check(np.allclose(raw[code]['routes']+raw[code]['shared'], raw[code]['transfer'],
                          atol=1e-12, rtol=0), 'decomposition')
        counts[code] = dict(cells=inherited[:, mask].size,
                            active=int(np.count_nonzero(inherited)), sites=int(inherited.sum()))
    contrasts = {}
    for name in raw['L']:
        lval, nval = (raw[arm][name] for arm in ('L', 'N'))
        contrasts.update({name+'_L': lval, name+'_N': nval, name+'_mean': (lval+nval)/2,
                          name+'_interaction': nval-lval})
    results = _summarize(contrasts, task_id, mask, False, repeats)
    return dict(counts=counts, effects=results, seeds=seeds, orders=order_ids,
                resamples=repeats, comparisons=size)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--scores', nargs='+', type=Path, required=True)
    parser.add_argument('--replay', nargs='+', type=Path, required=True)
    parser.add_argument('--seeds', type=int, required=True)
    parser.add_argument('--orders', type=int, default=3)
    args = parser.parse_args()
    evidence = []
    for path in args.replay:
        with (gzip.open if path.suffix == '.gz' else open)(path, 'rb') as f:
            evidence.extend(json.load(f))
    result = decompose(list(read_rows(args.scores)), evidence, list(range(args.seeds)),
                       list(range(args.orders)))
    print(json.dumps(result, allow_nan=False, indent=2))


if __name__ == '__main__':
    main()
