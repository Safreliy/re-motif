"""Verify CUDA graph rollout and separate non-compositional controls on development."""
from argparse import ArgumentParser
import json
from pathlib import Path

import numpy as np

from . import load_tasks
from .development import clean
from .panel import match, read_rows, validation
from .raw import check


def paired(rows):
    validation(rows)
    result = {}
    for inner in ('identity', 'silu'):
        eager, graph = [[r for r in rows if r['inner'] == inner and r['recipe'] == code]
                        for code in (0, 1)]
        for a, b in zip(eager, graph, strict=True):
            match(a, b, ('seed', 'order', 'task', 'pt_sha', 'npz_sha', 'head_sha',
                         'batch_sha', 'aug_sha', 'steps', 'choice', 'matrix', 'accuracy'))
        baseline, optimized = [np.asarray([r['times'][-1] for r in panel]) for panel in (eager, graph)]
        result[inner] = dict(pairs=len(eager), median_eager=np.median(baseline),
                             median_graph=np.median(optimized),
                             speedup_median_ratio=np.median(baseline)/np.median(optimized),
                             speedup_mean_ratio=baseline.mean()/optimized.mean())
    return result


def controls(rows):
    check(all(r['method'] == 'plain' and r['n_candidates'] == 0 for r in rows), 'not controls')
    check({r['inner'] for r in rows} == {'plain', 'deep'}, 'unexpected architecture')
    # Relabel solely to apply the common panel integrity and trajectory code.
    stats = validation([{**r, 'inner': 'identity' if r['inner'] == 'plain' else 'deep'}
                        for r in rows])[0]
    return {key: dict(reset=stats['methods'][mode+'R'], cum=stats['methods'][mode+'C'],
                      transfer=stats['effects']['transfer_'+mode],
                      probe_transfer=stats['effects']['transfer_probe_'+mode])
            for key, mode in [('plain', 'L'), ('deep', 'N')]}


def cnn(rows, reference):
    check(len(rows) == 12 and all(r['method'] == 'cnn' and r['probe'] == 0
                                 and r['mode'] == 'reset' for r in rows), 'not CNN')
    result = {}
    for k in (20, 100):
        block = [r for r in rows if r['k'] == k]
        keys = {(r['seed'], r['task']) for r in block}
        check(keys == set(reference) and len(keys) == len(block), 'incomplete grid')
        for row in block:
            other = reference[row['seed'], row['task']]
            check(row['aug120_sha'] == other['aug_sha'], 'augmentation mismatch')
            if k == 20:
                check(row['batch120_sha'] == other['batch_sha'] and
                      row['support_sha'] == other['support_sha'], 'K20 batch mismatch')
        result[k] = dict(steps=block[0]['steps'], jobs=len(block),
                         curve=np.mean([r['accuracy'] for r in block], axis=0).tolist(),
                         seconds=np.mean([r['times'] for r in block], axis=0).tolist())
    return result


def main():
    parser = ArgumentParser()
    parser.add_argument('root', type=Path)
    root = parser.parse_args().root
    tasks = load_tasks('docs/mosaic5/splits.json')
    output = {}
    for plan, apply in [('p05', paired), ('e02', controls)]:
        rows = list(read_rows([root/(plan+'scores.jsonl.gz')]))
        output[plan] = dict(ids=clean(tasks, rows), result=apply(rows))
    reference = {(r['seed'], r['task']): r for r in read_rows([root/'a05scores.jsonl.gz'])
                 if r['mode'] == 'reset' and r['inner'] == 'identity' and r['recipe'] == 0}
    rows = list(read_rows([root/'e03scores.jsonl.gz']))
    output['e03'] = dict(ids=clean(tasks, rows), result=cnn(rows, reference))
    print(json.dumps(output, allow_nan=False, indent=2))


if __name__ == '__main__':
    main()
