"""Official analysis of *fixed* panels. Explicitly enumerate seeds and orders."""
from argparse import ArgumentParser
from collections import defaultdict
import json
from pathlib import Path

import numpy as np

from . import ids, load_tasks
from .panel import read_rows, summarize
from .raw import check, compact, sha
from .stats import REPEATS


def decisions(effects, eligible):
    limits = {k: effects[k]['adjusted'][1] <= 2 for k in ('forget_LC', 'forget_NC')}
    outcome = {}
    for name in ('inner', 'transfer_probe', 'transfer', 'interaction'):
        row = effects[name]
        lo, hi = row['adjusted']
        point = row['mean']
        passed = bool(point >= 2 and lo > 0)
        if name == 'interaction':
            passed |= bool(point <= -2 and hi < 0)
        outcome[name] = dict(effect=passed)
        if name.startswith('transfer'):
            outcome[name]['usable'] = bool(passed and all(limits.values()))
    return dict(complete_grid=eligible, forgetting=limits, contrasts=outcome)


def enrich(table, external):
    """Descriptive task and final-position views keep exposure differences visible."""
    sequences = table['sequences']
    for method in table['methods'].values():
        for t in method['thresholds'].values():
            avg = t['mean_step_hit']
            t['adaptation_draws_hit'] = None if avg is None else avg*table['batch']
            t['miss'] = 1-t['fraction']
        if not external:
            method['last_two'] = float(np.mean(method['adapt_position'][-2:]))
    if external:
        return
    for row in table['effects'].values():
        task_rows = defaultdict(list)
        for seq, values in zip(sequences, row['by_order_position'], strict=True):
            for t, value in zip(seq, values, strict=True):
                if value is not None:
                    task_rows[t].append(value)
        row['by_task'] = {t: dict(n_orders=len(v), mean=float(np.mean(v)))
                          for t, v in sorted(task_rows.items())}
        row['seed_sd'] = float(np.std(row['by_seed'], ddof=1)) if len(row['by_seed']) > 1 else None
        if row['by_position'][-1] is not None:
            row['last_two'] = float(np.mean(row['by_position'][-2:]))


def report(rows, task_dict, n20, n100, norders, repeats=REPEATS):
    check(len({r['name'] for r in rows}) == len(rows), 'duplicate official names')
    output = {'c100': {}, 'c10all': {}}
    starts = {}
    supports = {}
    allowed = {k: n for k, n in [(20, n20), (100, n100)] if n}
    check(allowed and 1 <= norders <= 4 and all(1 <= n <= 32 for n in allowed.values()),
          'requested panel size')
    check(len({(r['inner'], r['method']) for r in rows}) == 2, 'mixed methods or variants')
    for r in rows:
        check(r['phase'] == 'test' and r['method'] == 'growth', 'not a main test run')
        check(r['k'] in allowed, 'unexpected budget')
        cell = r['task'], r['k'], r['seed']
        if cell not in supports:
            supports[cell] = sha(compact(ids(task_dict, *cell)).encode())
        check(r['support_sha'] == supports[cell], 'support mismatch')
        if r['pos'] == 1:
            key = r['seed'], r['inner']
            check(starts.setdefault(key, r['parent_sha']) == r['parent_sha'], 'different start')
    for k, count in allowed.items():
        sub = [r for r in rows if r['k'] == k]
        check(sub, 'missing K')
        result = summarize(sub, list(range(count)), list(range(norders)),
                           external=True, repeats=repeats)
        for domain, table in result.items():
            enrich(table, domain == 'c10all')
            output[domain][str(k)] = table
    if n20:
        output['decisions'] = decisions(output['c100']['20']['effects'], n20 >= 3 and norders >= 3)
    output['jobs'] = len(rows)
    output['resamples'] = repeats
    return output


def main():
    parser = ArgumentParser(description=__doc__)
    parser.add_argument('scores', nargs='+', type=Path)
    parser.add_argument('--n20', type=int, required=True)
    parser.add_argument('--n100', type=int, required=True)
    parser.add_argument('--orders', type=int, default=3)
    parser.add_argument('--split', default='docs/mosaic5/splits.json')
    args = parser.parse_args()
    out = report(list(read_rows(args.scores)), load_tasks(args.split),
                 args.n20, args.n100, args.orders)
    print(json.dumps(out, ensure_ascii=False, indent=2, allow_nan=False))


if __name__ == '__main__':
    main()
