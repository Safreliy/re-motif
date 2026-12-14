"""Match additional source-only updates to the number of previous target tasks."""
import argparse
import json
from pathlib import Path

import numpy as np

from . import orders
from .panel import match, read_rows
from .raw import check
from .stats import _summarize, REPEATS


def comparisons(rows, seeds, order_ids, *, external=False, repeats=REPEATS):
    selected = [r for r in rows if (r['task'] == 'c10all') == external]
    main, extended = {}, {}
    for r in selected:
        check(r['phase'] == 'test' and r['seed'] in seeds and r['k'] == 20, 'wrong condition')
        if r['method'] == 'growth':
            table, order = main, r['order']
        else:
            check(r['method'] == 'longer' and r['mode'] == 'reset', 'expected source-only')
            table, order = extended, r['counter_order']
        key = r['seed'], order, r['inner'], r['task']
        check(key not in table, 'duplicate assignment')
        table[key] = r
    cells = len(seeds)*len(order_ids)*2
    length = 1 if external else 8
    check(len(extended) == cells*(1 if external else 7) and
          len(main) == 2*length*len(seeds)*(len(order_ids)+1), 'missing matched counter')
    task_id = (np.zeros((len(order_ids), 1), dtype=int) if external else
               np.array([[int(t[1:])-12 for t in orders()[i]] for i in order_ids]))
    active = np.ones_like(task_id, dtype=bool)
    if not external:
        active[:, 0] = False
    contrasts = {}
    means = {}
    for inner, short in [('identity', 'L'), ('silu', 'N')]:
        data = np.zeros((len(seeds), len(order_ids), length, 3, 2))
        for s, seed in enumerate(seeds):
            for o, idx in enumerate(order_ids):
                seq = ['c10all'] if external else orders()[idx]
                for j, task in enumerate(seq):
                    if not active[o, j]:
                        continue
                    pos = 9 if external else j+1
                    key = seed, idx, inner, task
                    reset, longer, cum = main[seed, -1, inner, task], extended[key], main[key]
                    check(longer['counter_pos'] == cum['pos'] == pos and
                          longer['parent'] == f'ws{seed:02}/{inner}{seed}_{pos-1}', 'step count')
                    for i, r in enumerate((reset, longer, cum)):
                        match(cum, r, ('head_sha', 'batch_sha', 'aug_sha', 'support_sha', 'steps',
                                       'n_candidates', 'probe', 'batch'))
                        data[s, o, j, i] = r['accuracy'][0], r['accuracy'][-1]
        for i, phase in enumerate(('probe', 'adapt')):
            reset, longer, cum = np.moveaxis(data[..., i], -1, 0)
            contrasts[f'{short}_{phase}_longer_minus_reset'] = longer-reset
            contrasts[f'{short}_{phase}_cum_minus_longer'] = cum-longer
            means[f'{short}_{phase}'] = [float(arr[:, active].mean())
                                         for arr in (reset, longer, cum)]
    for phase in ('probe', 'adapt'):
        for effect in ('longer_minus_reset', 'cum_minus_longer'):
            tail = f'_{phase}_{effect}'
            contrasts['mean'+tail] = (contrasts['L'+tail]+contrasts['N'+tail])/2
    return dict(n=len(extended), means_reset_longer_cum=means,
                effects=_summarize(contrasts, task_id, active, external, repeats))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('paths', nargs='+', type=Path)
    args = parser.parse_args()
    rows = list(read_rows(args.paths))
    result = {domain: comparisons(rows, [0, 1, 2], [0, 1, 2], external=domain == 'c10all')
              for domain in ('c100', 'c10all')}
    print(json.dumps(result, indent=2, allow_nan=False))


if __name__ == '__main__':
    main()
