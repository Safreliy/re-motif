"""Reconcile completed row streams against the locked trainer plans, including controls."""
import argparse
from collections import Counter
import json
from pathlib import Path
from zipfile import ZipFile

import numpy as np

from . import ids, load_tasks
from .admission import LOCK
from .panel import read_rows
from .raw import check, compact, file_sha, sha


def expected(lockfile, archive):
    check(file_sha(lockfile) == LOCK, 'lock digest')
    lock = json.loads(lockfile.read_bytes())
    plans = {}
    with ZipFile(archive) as z:
        for stage in lock['stages']:
            for key in stage:
                raw = z.read(key)
                check(sha(raw) == lock['plans'][key], 'plan differs')
                spec = json.loads(raw)
                if spec['entry'] == 'trainer.py':
                    plans[key.removesuffix('.plan')] = {j['name']: j for j in spec['jobs']}
    return plans


def verify(jobs, rows, support):
    assigned = {r['name']: r for r in rows}
    check(len(assigned) == len(rows) and assigned.keys() == jobs.keys(), 'job coverage')
    counts = Counter()
    for name, job in jobs.items():
        r = assigned[name]
        for key, value in job.items():
            if key in ('history', 'count'):
                continue
            check(r.get(key) == value, name+' changed '+key)
        check(r['n_candidates'] == job.get('count', 0), name+' proposal count')
        check(r['support_sha'] == support(r['task'], r['k'], r['seed']), name+' support')
        check(r['bytes'] <= 2**21, name+' storage')
        check(len(r['accuracy']) == len(job['steps']) == len(r['times']), name+' curve size')
        task = r['task']
        external = task == 'c10all'
        previous = [] if external else job['history']
        check(set(r['matrix']) == set(r['predictions']) == set(previous+[task]), name+' coverage')
        check(r['matrix'][task] == r['accuracy'][-1], name+' diagonal')
        if job['history']:
            before = assigned[job['parent']]
            check(before['pt_sha'] == r['parent_sha'], name+' parent')
        q = 10000 if external else 500
        scores = np.array(r['accuracy']+list(r['matrix'].values()))
        hits = scores*q/100
        check((scores >= 0).all() and (scores <= 100).all() and
              (abs(hits-np.rint(hits)) < 1e-8).all(), name+' impossible accuracy')
        counts['models'] += 1
        counts['current_logits'] += q*len(job['steps'])
        counts['retention_logits'] += 500*len(previous)
        counts['candidates'] += r['n_candidates']
        counts['selected'] += int(r['choice'] >= 0)
        counts['births'] += int(r.get('edit_kind') == 'birth')
    return counts


def reconcile(plans, paths):
    from functools import lru_cache
    tasks = load_tasks('docs/mosaic5/splits.json')

    @lru_cache(None)
    def support(task, k, seed):
        return sha(compact(ids(tasks, task, k, seed)).encode())

    complete = {}
    total = Counter()
    for path in paths:
        rows = list(read_rows([path]))
        check(rows, 'empty result stream')
        code = rows[0]['name'].split('/')[0]
        check(code in plans and code not in complete, 'unexpected or repeated plan '+code)
        details = verify(plans[code], rows, support)
        complete[code] = dict(details)
        total.update(details)
    return dict(completed=complete, pending=[p for p in plans if p not in complete], total=dict(total))


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('lock', type=Path)
    p.add_argument('schedule', type=Path)
    p.add_argument('scores', type=Path, nargs='+')
    args = p.parse_args()
    result = reconcile(expected(args.lock, args.schedule), args.scores)
    print(json.dumps(result, indent=2, sort_keys=True, allow_nan=False))


if __name__ == '__main__':
    main()
