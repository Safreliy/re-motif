"""Verify hold-only pilots and perturbations against the independent score streams."""
import argparse
from collections import Counter, defaultdict
import json
from pathlib import Path

import numpy as np

from . import ids, load_tasks
from .panel import read_rows, match
from .raw import check, compact, sha, query


def clean(tasks, rows):
    used = set()
    hold, confirm = [set().union(*(set(query(tasks, t, phase, None)[0].tolist())
                                  for t in ('c10', 'c11'))) for phase in ('hold', 'confirm')]
    for r in rows:
        t = r['task']
        check(t in ('c10', 'c11') and r['phase'] == 'hold', 'unexpected phase')
        support = ids(tasks, t, r['k'], r['seed'])
        check(r['support_sha'] == sha(compact(support).encode()), 'support digest')
        used.update(sum(support, []))
    check(len(hold) == 1500 and len(confirm) == 1000 and not hold & confirm and
          not used & (hold | confirm), 'query overlap')
    return dict(phase='hold', jobs_by_task=dict(Counter(r['task'] for r in rows)),
                support_union=len(used), tune=len(hold), confirm=len(confirm),
                pairwise_overlaps=[len(used & hold), len(used & confirm), len(hold & confirm)])


def diag(records, rows, retention):
    jobs = {r['name']: r for r in rows}
    names = {r['name'] for r in rows if r['pos'] == 2 and r['mode'] == 'cum'}
    check(len(names) == len(records) and names == {r['name'] for r in records}, 'jobs')
    grouped = defaultdict(list)
    for d in records:
        r = jobs[d['name']]
        parent = jobs[r['parent']]
        match(r, d, ('parent', 'seed', 'order', 'inner', 'recipe', 'k'))
        if retention:
            check(parent['task'] == d['task'] and d['original'] == parent['accuracy'][-1]
                  and d['current'] == r['matrix'][d['task']], 'retention provenance')
        else:
            check(d['task'] == r['task'] and d['original'] == r['accuracy'][0], 'probe provenance')
            check((parent['choice'] >= 0) == (d['inherited_sites'] > 0), 'inheritance mismatch')
        grouped[(r['name'].split('/')[0], r['recipe'], r['inner'])].append(d)
    metrics = ('current', 'bn', 'norm', 'bank', 'filters') if retention else ('fixed', 'refit')
    summary = {}
    for key, ds in sorted(grouped.items()):
        out = dict(n=len(ds))
        for m in metrics:
            out[m] = float(np.mean([d['original'] - d[m] for d in ds]))
        if not retention:
            out['inherited'] = sum(d['inherited_sites'] > 0 for d in ds)
            out['sites'] = sum(d['inherited_sites'] for d in ds)
        summary['/'.join(map(str, key))] = out
    return summary


def compare_starts(base, trial):
    originals = {(r['mode'], r['order'], r['seed'], r['inner'], r['task']): r
                 for r in base if r['pos'] == 1 and r['recipe'] == 2}
    n = 0
    for r in trial:
        if r['pos'] != 1:
            continue
        orig = originals[r['mode'], r['order'], r['seed'], r['inner'], r['task']]
        match(orig, r, ('proposals_sha', 'parent_sha', 'head_sha', 'batch_sha', 'aug_sha'))
        check(orig['accuracy'][0] == r['accuracy'][0], 'probe mismatch')
        n += 1
    return n


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('root', type=Path)
    parser.add_argument('--d01', type=Path)
    args = parser.parse_args()
    root = args.root
    rows = {n: list(read_rows([root/(n+'scores.jsonl.gz')])) for n in ('a01', 'a03', 'a04')}
    tasks = load_tasks('docs/mosaic5/splits.json')
    out = {n: clean(tasks, rs) for n, rs in rows.items()}
    out['paired_a03_a01'] = compare_starts(rows['a01'], rows['a03'])
    out['d01'] = []
    source = {r['name']: r for r in rows['a01']}
    for job in json.loads((args.d01 or root/'d01.json').read_bytes())['jobs']:
        parent = source[job['path'].removesuffix('.pt')]
        match(dict(job, name=job['path']), parent, ('task', 'seed'))
        check(parent['pt_sha'] == job['sha256'], 'diagnostic parent')
        check(job['task'] == 'c11' and parent['phase'] == 'hold', 'd01 phase')
        expected = [row[i] for i in range(10) for row in tasks['c11']['hold']]
        check(job['ids'] == expected and job['labels'] == list(range(5))*10, 'd01 ID')
        out['d01'].append(dict(parent=parent['name'], phase=parent['phase'],
                               ids=sha(compact(expected).encode()), n=len(expected)))
    check(len(out['d01']) == 2, 'missing diagnostic')
    out['d02'] = diag(json.loads((root/'d02.json').read_bytes()), rows['a01'], True)
    out['d03'] = diag(json.loads((root/'d03.json').read_bytes()), sum(rows.values(), []), False)
    print(json.dumps(out, sort_keys=True, indent=2))


if __name__ == '__main__':
    main()
