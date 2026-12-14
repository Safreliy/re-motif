"""Paired secondary controls, matched schedules and checkpoint-time coverage."""
import argparse
import json
from pathlib import Path

import numpy as np

from . import orders
from .panel import read_rows, curves_summary, match, tensor
from .raw import check
from .stats import _summarize, method_summary, REPEATS


def methods(depth=False):
    if depth:
        return {f'{i}_{mode}': ('fixed', i, mode) for i in ('silu', 'untied', 'deep')
                for mode in ('R', 'C')}
    out = {}
    for code, inner in [('L', 'identity'), ('N', 'silu')]:
        for mode in ('R', 'C'):
            out[code+mode] = ('growth', inner, mode)
            out['nogrowth_'+code+mode] = ('nogrowth', inner, mode)
        out['frozen_'+code] = ('frozen', inner, 'R')
    out.update(plain_R=('plain', 'plain', 'R'), plain_C=('plain', 'plain', 'C'),
               cnn=('cnn', 'cnn', 'R'))
    return out


def verify(rows, seqs, seeds, *, depth=False):
    """Return a keyed view with nonduplicated reset models."""
    specs = methods(depth)
    keys = {spec: name for name, spec in specs.items()}
    index = {}
    for r in rows:
        key = (r['method'], r['inner'], {'reset':'R', 'cum':'C'}[r['mode']])
        name = keys[key]
        idx = name, r['seed'], r['order'], r['task']
        check(r['phase'] == 'test' and idx not in index, 'wrong phase or duplicate')
        index[idx] = r
    visited = set()
    origins = {}
    anchor = 'silu_R' if depth else 'LR'
    for s in seeds:
        for o, seq in enumerate(seqs):
            previous = {}
            for j, task in enumerate(seq+['c10all']):
                base = index[anchor, s, -1, task]
                for name, (method, inner, mode) in specs.items():
                    key = name, s, o if mode == 'C' else -1, task
                    r = index[key]
                    visited.add(key)
                    match(base, r, ('support_sha', 'batch', 'k'))
                    if method == 'cnn':
                        check(r['batch120_sha'] == base['batch_sha'] and
                              r['aug120_sha'] == base['aug_sha'], 'CNN prefix changed')
                        check(r['probe'] == 0 and r['steps'][-1] == 400, 'CNN budget changed')
                    else:
                        match(base, r, ('batch_sha', 'aug_sha', 'probe', 'steps'))
                        if method in ('growth', 'nogrowth', 'frozen'):
                            match(base, r, ('head_sha',))
                    count = base['n_candidates'] if method in ('growth', 'nogrowth') else 0
                    check(r['n_candidates'] == count, 'candidate budget')
                    check(r['pos'] == (j+1 if mode == 'C' else 1), 'position')
                    if mode == 'R' or j == 0:
                        initial = origins.setdefault((inner, s), r)
                        match(initial, r, ('parent_sha', 'parent'))
                        if mode == 'C':
                            reset = index[keys[method, inner, 'R'], s, -1, task]
                            match(reset, r, ('accuracy', 'predictions', 'choice', 'proposals_sha'))
                    else:
                        parent = previous[name]
                        check(parent['name'] == r['parent'] and parent['pt_sha'] == r['parent_sha'],
                              'broken control chain')
                    previous[name] = r
    check(visited == index.keys(), 'extra control jobs')
    return index


def build(index, seeds, seqs, *, external=False, depth=False, repeats=REPEATS):
    """Reported times exclude pretraining. Unreached checkpoints stay missing."""
    scores, steps = {}, {}
    order_ids = list(range(len(seqs)))
    for name, (_, _, mode) in methods(depth).items():
        keyed = {('_'+mode, s, o, t): r for (label, s, o, t), r in index.items()
                 if label == name}
        steps[name] = next(iter(keyed.values()))['steps']
        scores[name] = tensor(keyed, seqs, seeds, order_ids, '_'+mode, external)
    # One common time cap per task, order and seed, across the entire group.
    budget = np.minimum.reduce([s['times'][..., -1] for s in scores.values()])
    for s in scores.values():
        budget[s['times'][..., 0] > budget] = -1
    entries = {}
    for name, score in scores.items():
        entry = method_summary(score, external)
        entry.update(curves_summary(score, steps[name], budget))
        entries[name] = entry
    if depth:
        transfers = {label: (label+'_C', label+'_R') for label in ('silu', 'untied', 'deep')}
        comparisons = {'tied_minus_untied': ('silu_C', 'untied_C'),
                       'tied_minus_deep': ('silu_C', 'deep_C')}
    else:
        transfers = {'plain': ('plain_C', 'plain_R'), 'nogrowth_L': ('nogrowth_LC', 'nogrowth_LR'),
                     'nogrowth_N': ('nogrowth_NC', 'nogrowth_NR'),
                     'main_L': ('LC', 'LR'), 'main_N': ('NC', 'NR')}
        comparisons = {f'{a}_minus_{b}': (a, b) for a in ('NC', 'LC') for b in
                       ('nogrowth_'+a, 'frozen_'+a[0], 'cnn', 'plain_C')}
    task_id = np.zeros((len(seqs), 1), dtype=int) if external else np.array(
        [[int(t[1:])-12 for t in seq] for seq in seqs])
    mask = np.ones_like(task_id, dtype=bool)
    if not external:
        mask[:, 0] = False
    delta = {name+'_'+key: scores[a][key]-scores[b][key]
             for name, (a, b) in transfers.items() for key in ('probe', 'adapt')}
    if not depth:
        for code in ('L', 'N'):
            for key in ('probe', 'adapt'):
                delta['growth_effect_'+code+'_'+key] = (
                    delta['main_'+code+'_'+key]-delta['nogrowth_'+code+'_'+key])
    differences = {name: scores[a]['adapt']-scores[b]['adapt']
                   for name, (a, b) in comparisons.items()}
    return dict(seeds=seeds, orders=order_ids, methods=entries,
                transfers=_summarize(delta, task_id, mask, external, repeats),
                all_tasks=_summarize(differences, task_id, np.ones_like(mask), external, repeats))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('files', nargs='+', type=Path)
    parser.add_argument('--seeds', type=int, default=3)
    parser.add_argument('--depth', action='store_true')
    args = parser.parse_args()
    scores = list(read_rows(args.files))
    output = {'c100': {}, 'c10all': {}}
    for k in (20, 100):
        seqs = orders()[:3]
        seeds = list(range(args.seeds))
        subset = [r for r in scores if r['k'] == k]
        index = verify(subset, seqs, seeds, depth=args.depth)
        for key in output:
            output[key][str(k)] = build(index, seeds, seqs, external=key == 'c10all', depth=args.depth)
    print(json.dumps(output, indent=2, allow_nan=False))


if __name__ == '__main__':
    main()
